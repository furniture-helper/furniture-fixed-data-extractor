import json
import signal
import shutil
import tarfile
import tempfile
import threading
import unittest
from pathlib import Path
from email.message import Message
from types import ModuleType
from typing import cast
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError

from inference import (
    ADAPTER_CACHE_NAME,
    BASE_MODEL_CACHE_NAME,
    BASE_MODEL_NAME,
    ChatTokenizer,
    Completion,
    InferenceClient,
    InferenceServerError,
    MAX_PROMPT_TOKENS,
    ModelS3Client,
    ProductExtractor,
    ProductResult,
    RequestRejectedError,
    VllmServeClient,
    _ensure_adapter,
    _ensure_base_model,
    _load_tokenizer,
    parse_product_response,
)
from logger import page_id
from s3_storage import PageContent
from train_product_extraction_unsloth_qlora import OUTPUT_SCHEMA, build_messages


class FakeTokenizer:
    """One token per character, so prompt lengths are easy to reason about."""

    chat_template = "fake"
    eos_token_id = 0

    def __call__(
        self, text: str, *, add_special_tokens: bool
    ) -> dict[str, list[int]]:
        return {"input_ids": [ord(character) for character in text]}

    def apply_chat_template(
        self,
        conversation: list[dict[str, str]],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
    ) -> list[int]:
        return [ord(c) for message in conversation[1:] for c in message["content"]]

    def decode(self, token_ids: list[int], *, skip_special_tokens: bool) -> str:
        return "".join(chr(token_id) for token_id in token_ids)


def model_output(name: str, **overrides: object) -> str:
    output: dict[str, object] = {
        "product_name": name,
        "product_category": "Furniture & Bedding",
        "product_subcategory": "Sofas & Chairs",
        "image_url": "",
        "brand": "Example",
        "attributes": {},
    }
    output.update(overrides)
    return json.dumps(output)


def make_extractor(model: object, *, batch_size: int = 1) -> ProductExtractor:
    return ProductExtractor(
        cast(InferenceClient, model),
        tokenizer=cast(ChatTokenizer, FakeTokenizer()),
        batch_size=batch_size,
    )


def extract_all(
    extractor: ProductExtractor, pages: list[PageContent]
) -> list[ProductResult]:
    """Run extraction and return results in input order."""
    results = {page["url"]: result for page, result in extractor.extract(pages)}
    return [results[page["url"]] for page in pages]


class FakeModel:
    def __init__(
        self,
        responses: dict[str, str],
        *,
        failed_urls: set[str] | None = None,
    ) -> None:
        self.responses = responses
        self.failed_urls = failed_urls or set()
        self.prompts: list[list[int]] = []

    def generate(
        self,
        prompt_ids: list[int],
        *,
        eos_token_id: int,
        repetition_penalty: float = 1.0,
    ) -> Completion:
        self.prompts.append(prompt_ids)
        prompt = "".join(chr(token_id) for token_id in prompt_ids)
        page_url = prompt.splitlines()[0].removeprefix("Page URL: ")
        if page_url in self.failed_urls:
            raise RequestRejectedError("rejected")
        return {
            "text": self.responses[page_url],
            "finish_reason": "stop",
            "completion_tokens": 4,
        }

    def close(self) -> None:
        pass


class ModelLoadingTests(unittest.TestCase):
    def test_from_s3_starts_vllm_serve_for_schematron_3b_and_lora(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            cache_dir = Path(temp_dir) / ".model"
            adapter_path = cache_dir / ADAPTER_CACHE_NAME
            base_model_path = cache_dir / BASE_MODEL_CACHE_NAME

            with (
                patch("inference.MODEL_CACHE_DIR", cache_dir),
                patch("inference._adapter_is_present", return_value=True),
                patch("inference._base_model_is_present", return_value=True),
                patch("inference._ensure_adapter", return_value=adapter_path),
                patch("inference._load_tokenizer", return_value=FakeTokenizer()),
                patch("inference.VllmServeClient") as server_factory,
            ):
                extractor = ProductExtractor.from_s3(
                    "s3://model-bucket/adapter-3b.tar.gz",
                    s3_client=cast(ModelS3Client, MagicMock()),
                    batch_size=2,
                )

            server_factory.assert_called_once_with(
                base_model_path, adapter_path, batch_size=2
            )
            server_factory.return_value.start.assert_called_once_with()
            self.assertIs(extractor.model, server_factory.return_value)

    def test_vllm_serve_enables_bitsandbytes_and_prefix_caching(self) -> None:
        client = VllmServeClient(
            Path(".model/base-schematron-3b"),
            Path(".model/adapter-schematron-3b"),
            batch_size=3,
        )

        command = client.command()

        base_model_path = Path(".model") / BASE_MODEL_CACHE_NAME
        adapter_path = Path(".model") / ADAPTER_CACHE_NAME
        self.assertEqual(command[:3], ["vllm", "serve", str(base_model_path)])
        self.assertIn("--quantization", command)
        self.assertEqual(command[command.index("--quantization") + 1], "bitsandbytes")
        self.assertIn("--enable-prefix-caching", command)
        self.assertEqual(
            command[command.index("--generation-config") + 1], "vllm"
        )
        self.assertIn("--disable-log-requests", command)
        self.assertIn(f"product-extractor={adapter_path}", command)
        self.assertEqual(command[command.index("--max-num-seqs") + 1], "3")


class VllmServeClientTests(unittest.TestCase):
    def test_posts_token_ids_to_the_lora_model(self) -> None:
        client = VllmServeClient(Path("base"), Path("adapter"), batch_size=1)
        response = MagicMock()
        response.__enter__.return_value.read.return_value = json.dumps(
            {
                "choices": [{"text": ' {"a":1}\n', "finish_reason": "length"}],
                "usage": {"completion_tokens": 2},
            }
        ).encode("utf-8")

        with patch("inference.urlopen", return_value=response) as mock_urlopen:
            result = client.generate([128000, 5], eos_token_id=128009)

        request = mock_urlopen.call_args.args[0]
        payload = json.loads(request.data)
        self.assertEqual(
            result,
            {
                "text": '{"a":1}',
                "finish_reason": "length",
                "completion_tokens": 2,
            },
        )
        self.assertEqual(request.full_url, "http://127.0.0.1:8000/v1/completions")
        self.assertEqual(payload["model"], "product-extractor")
        self.assertEqual(payload["prompt"], [128000, 5])
        self.assertEqual(payload["stop_token_ids"], [128009])
        self.assertEqual(payload["max_tokens"], 512)
        self.assertEqual(payload["temperature"], 0.0)
        branches = payload["guided_json"]["anyOf"]
        furniture = next(
            branch["properties"]
            for branch in branches
            if branch["properties"]["product_category"]["enum"]
            == ["Furniture & Bedding"]
        )
        self.assertNotIn("Laptops", furniture["product_subcategory"]["enum"])
        self.assertEqual(list(furniture), list(OUTPUT_SCHEMA["properties"]))

    def test_close_requests_graceful_shutdown_before_forcing_process_exit(self) -> None:
        client = VllmServeClient(Path("base"), Path("adapter"), batch_size=1)
        client.process = MagicMock()
        client.process.poll.return_value = None

        with patch("inference.os.name", "posix"):
            client.close()

        client.process.send_signal.assert_called_once_with(signal.SIGINT)
        client.process.wait.assert_called_once_with(timeout=30)

    def test_separates_rejected_requests_from_server_failures(self) -> None:
        client = VllmServeClient(Path("base"), Path("adapter"), batch_size=1)
        failures: list[tuple[Exception, type[Exception]]] = [
            (HTTPError("url", 400, "bad", Message(), None), RequestRejectedError),
            (HTTPError("url", 500, "died", Message(), None), InferenceServerError),
            (ConnectionResetError(), InferenceServerError),
        ]
        for raised, expected in failures:
            with patch("inference.urlopen", side_effect=raised):
                with self.assertRaises(expected):
                    client.generate([], eos_token_id=0)


class ProductResponseTests(unittest.TestCase):
    def test_retries_rejected_output_until_one_attempt_is_valid(self) -> None:
        url = "https://shop.example/item"
        invalid: Completion = {
            "text": '{"a":1,"a":2}',
            "finish_reason": "stop",
            "completion_tokens": 4,
        }
        valid: Completion = {**invalid, "text": model_output("Chair")}
        model = MagicMock()
        model.generate.side_effect = [invalid, valid]
        extractor = ProductExtractor(model, tokenizer=FakeTokenizer(), batch_size=1)

        with self.assertLogs("product_data_extractor") as logs:
            result = extract_all(
                extractor,
                [{"url": url, "s3_key": "item.html", "html": "<h1><b>Ch</b>air</h1>"}],
            )

        self.assertEqual(result[0]["name"], "Chair")
        penalties = [
            call.kwargs["repetition_penalty"]
            for call in model.generate.call_args_list
        ]
        self.assertEqual(penalties[0], 1.0)
        self.assertGreater(penalties[1], 1.0)
        self.assertEqual(
            logs.records[0].__dict__["context"]["detail"], "Duplicate JSON key: a"
        )
        self.assertEqual(logs.records[-1].__dict__["context"]["attempt"], "penalized")

    def test_rejects_penalized_output_with_values_not_on_the_page(self) -> None:
        invalid: Completion = {
            "text": "{",
            "finish_reason": "stop",
            "completion_tokens": 1,
        }
        altered: list[Completion] = [
            {**invalid, "text": model_output("Chairs")},
            {**invalid, "text": model_output("Chair", image_url="/other.jpg")},
        ]
        for completion in altered:
            model = MagicMock()
            model.generate.side_effect = [invalid, completion]
            extractor = ProductExtractor(
                model, tokenizer=FakeTokenizer(), batch_size=1
            )

            result = extract_all(
                extractor,
                [
                    {
                        "url": "https://shop.example/item",
                        "s3_key": "item.html",
                        "html": '<h1>Chair</h1><img src="/chair.jpg">',
                    }
                ],
            )

            self.assertIsNone(result[0]["name"])

    def test_accepts_penalized_image_url_that_is_percent_encoded_on_the_page(
        self,
    ) -> None:
        invalid: Completion = {
            "text": "{",
            "finish_reason": "stop",
            "completion_tokens": 1,
        }
        image_url = "https://cdn.example/chair--primary.png"
        model = MagicMock()
        model.generate.side_effect = [
            invalid,
            {**invalid, "text": model_output("Chair", image_url=image_url)},
        ]
        html = (
            '<h1>Chair</h1><img src="/_next/image/'
            '?url=https%3A%2F%2Fcdn.example%2Fchair--primary.png&amp;w=64">'
        )

        with patch("inference.logger.warning"):
            result = extract_all(
                make_extractor(model),
                [{"url": "https://shop.example/item", "html": html}],
            )

        self.assertEqual(result[0]["image_url"], image_url)

    def test_slow_page_does_not_hold_back_the_others(self) -> None:
        release = threading.Event()
        pages: list[PageContent] = [
            {"url": f"https://shop.example/{index}", "html": "<p>Chair</p>"}
            for index in range(6)
        ]
        model = FakeModel({page["url"]: model_output("Chair") for page in pages})
        generate = model.generate

        def slow_first(prompt_ids: list[int], **kwargs: object) -> Completion:
            if "shop.example/0" in "".join(map(chr, prompt_ids)):
                release.wait(timeout=5)
            return generate(prompt_ids, **kwargs)

        model.generate = slow_first
        stream = make_extractor(model, batch_size=2).extract(pages)

        finished = [next(stream)[0]["url"] for _ in range(5)]
        release.set()
        finished.append(next(stream)[0]["url"])

        self.assertEqual(finished[-1], "https://shop.example/0")

    def test_maps_training_schema_and_converts_empty_values_to_null(self) -> None:
        self.assertEqual(
            parse_product_response(model_output("Chair"), "https://shop.example/item"),
            {
                "name": "Chair",
                "image_url": None,
                "category": "Furniture & Bedding",
                "subcategory": "Sofas & Chairs",
                "brand": "Example",
                "attributes": None,
            },
        )

    def test_rejects_output_that_is_not_schema_valid(self) -> None:
        rejected = [
            "not json",
            json.dumps({"product_name": "Chair"}),
            model_output("Chair", product_subcategory="Laptops"),
            model_output("Chair", price="10"),
            model_output("Chair").replace("{}", '{"size": 1e999}'),
        ]
        for response in rejected:
            with self.subTest(response=response), patch("inference.logger.warning"):
                result = parse_product_response(response, "https://shop.example/item")

                self.assertEqual(set(result.values()), {None})

    def test_extracts_pages_with_the_training_prompt_in_order(self) -> None:
        model = FakeModel(
            {
                "https://shop.example/first": model_output("First"),
                "https://shop.example/second": model_output("Second"),
            }
        )
        pages: list[PageContent] = [
            {"url": "https://shop.example/first", "html": "<p>First</p>"},
            {"url": "https://shop.example/second", "html": "<p>Second</p>"},
        ]

        results = extract_all(make_extractor(model, batch_size=2), pages)

        self.assertEqual([result["name"] for result in results], ["First", "Second"])
        expected = build_messages("https://shop.example/first", "<p>First</p>")
        self.assertIn([ord(c) for c in expected[1]["content"]], model.prompts)

    def test_logs_page_outcome_and_token_counts_without_logging_the_url(self) -> None:
        url = "https://shop.example/private?token=not-for-logs"
        model = FakeModel({url: model_output("Chair")})

        with patch("inference.logger.info") as log_info:
            extract_all(make_extractor(model), [{"url": url, "html": "<p>Chair</p>"}])

        log_info.assert_called_once()
        args, kwargs = log_info.call_args
        self.assertEqual(args, ("Inference page completed",))
        self.assertEqual(kwargs["extra"]["event"], "inference.page_completed")
        context = kwargs["extra"]["context"]
        self.assertEqual(context["page_id"], page_id(url))
        self.assertEqual(context["outcome"], "accepted")
        self.assertEqual(context["completion_tokens"], 4)
        self.assertNotIn(url, json.dumps(kwargs))

    def test_rejected_page_is_null_without_rerunning_the_others(self) -> None:
        model = FakeModel(
            {"https://shop.example/second": model_output("Second")},
            failed_urls={"https://shop.example/first"},
        )
        pages: list[PageContent] = [
            {"url": "https://shop.example/first", "html": "<p>First</p>"},
            {"url": "https://shop.example/second", "html": "<p>Second</p>"},
        ]

        with patch("inference.logger.warning"):
            results = extract_all(make_extractor(model, batch_size=2), pages)

        self.assertEqual([result["name"] for result in results], [None, "Second"])
        self.assertEqual(len(model.prompts), 2)

    def test_server_error_aborts_extraction(self) -> None:
        model = MagicMock()
        model.generate.side_effect = InferenceServerError("server died")

        with self.assertRaises(InferenceServerError):
            extract_all(
                make_extractor(model),
                [{"url": "https://shop.example/a", "html": "<p>A</p>"}],
            )

    def test_truncates_oversized_html_to_fit_the_context(self) -> None:
        url = "https://shop.example/long"
        model = FakeModel({url: model_output("Long")})

        with patch("inference.logger.warning") as log_warning:
            results = extract_all(
                make_extractor(model),
                [{"url": url, "html": "x" * (MAX_PROMPT_TOKENS * 3)}],
            )

        self.assertEqual(results[0]["name"], "Long")
        self.assertEqual(len(model.prompts[0]), MAX_PROMPT_TOKENS)
        self.assertEqual(MAX_PROMPT_TOKENS, 7680)
        args, kwargs = log_warning.call_args
        self.assertEqual(args, ("Input HTML was truncated to fit the context window",))
        self.assertEqual(kwargs["extra"]["event"], "inference.prompt_truncated")
        self.assertEqual(kwargs["extra"]["context"]["page_id"], page_id(url))

    def test_uses_cached_adapter_without_downloading_archive(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            cache_dir = Path(temp_dir)
            adapter_dir = cache_dir / ADAPTER_CACHE_NAME
            adapter_dir.mkdir()
            (adapter_dir / "adapter_config.json").write_text(
                json.dumps({"base_model_name_or_path": BASE_MODEL_NAME}),
                encoding="utf-8",
            )
            (adapter_dir / "adapter_model.safetensors").write_bytes(b"weights")
            s3_client = MagicMock()

            adapter_path = _ensure_adapter(
                None,
                s3_client=cast(ModelS3Client, s3_client),
                cache_dir=cache_dir,
            )

        self.assertEqual(adapter_path, cache_dir / ADAPTER_CACHE_NAME)
        s3_client.download_file.assert_not_called()

    def test_rejects_adapter_for_a_different_base_model(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            cache_dir = Path(temp_dir)
            adapter_dir = cache_dir / ADAPTER_CACHE_NAME
            adapter_dir.mkdir()
            (adapter_dir / "adapter_config.json").write_text(
                json.dumps({"base_model_name_or_path": "inference-net/Schematron-8B"}),
                encoding="utf-8",
            )
            (adapter_dir / "adapter_model.safetensors").write_bytes(b"weights")

            with self.assertRaisesRegex(ValueError, "must target inference-net/Schematron-3B"):
                _ensure_adapter(
                    None,
                    s3_client=cast(ModelS3Client, MagicMock()),
                    cache_dir=cache_dir,
                )

    def test_downloads_and_extracts_adapter_when_cache_is_missing(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source_dir = root / "source"
            source_dir.mkdir()
            (source_dir / "adapter_config.json").write_text(
                json.dumps({"base_model_name_or_path": BASE_MODEL_NAME}),
                encoding="utf-8",
            )
            (source_dir / "adapter_model.safetensors").write_bytes(b"weights")
            archive_path = root / "source.tar.gz"
            with tarfile.open(archive_path, mode="w:gz") as archive:
                archive.add(source_dir / "adapter_config.json", arcname="adapter_config.json")
                archive.add(
                    source_dir / "adapter_model.safetensors",
                    arcname="adapter_model.safetensors",
                )
            cache_dir = root / ".model"
            cache_dir.mkdir()
            s3_client = MagicMock()

            def download_archive(*, Bucket: str, Key: str, Filename: str) -> None:
                shutil.copyfile(archive_path, Filename)

            s3_client.download_file.side_effect = download_archive

            adapter_path = _ensure_adapter(
                "s3://model-bucket/adapter.tar.gz",
                s3_client=cast(ModelS3Client, s3_client),
                cache_dir=cache_dir,
            )
            has_adapter_config = (adapter_path / "adapter_config.json").is_file()
            has_adapter_weights = (adapter_path / "adapter_model.safetensors").is_file()

        self.assertTrue(has_adapter_config)
        self.assertTrue(has_adapter_weights)
        s3_client.download_file.assert_called_once_with(
            Bucket="model-bucket",
            Key="adapter.tar.gz",
            Filename=str(cache_dir / "adapter.tar.gz"),
        )

    def test_strips_tokenizer_flag_that_transformers_4_cannot_load(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "tokenizer_config.json"
            config_path.write_text(
                json.dumps({"from_slow": True, "eos_token": "<|eot_id|>"}),
                encoding="utf-8",
            )
            transformers = ModuleType("transformers")
            setattr(transformers, "AutoTokenizer", MagicMock())

            with patch.dict("sys.modules", {"transformers": transformers}):
                _load_tokenizer(Path(temp_dir))

            self.assertEqual(
                json.loads(config_path.read_text(encoding="utf-8")),
                {"eos_token": "<|eot_id|>"},
            )

    def test_uses_cached_base_model_without_downloading(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            cache_dir = Path(temp_dir)
            base_dir = cache_dir / BASE_MODEL_CACHE_NAME
            base_dir.mkdir()
            (base_dir / "config.json").write_text("{}", encoding="utf-8")
            (base_dir / "model.safetensors").write_bytes(b"weights")
            (base_dir / "tokenizer.json").write_text("{}", encoding="utf-8")

            self.assertEqual(_ensure_base_model(cache_dir), base_dir)

    def test_downloads_base_model_when_cache_is_incomplete(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            cache_dir = Path(temp_dir)
            calls: list[tuple[str, str]] = []

            def download_snapshot(*, repo_id: str, local_dir: str) -> str:
                calls.append((repo_id, local_dir))
                destination = Path(local_dir)
                destination.mkdir(parents=True, exist_ok=True)
                (destination / "config.json").write_text("{}", encoding="utf-8")
                (destination / "model.safetensors").write_bytes(b"weights")
                (destination / "tokenizer.json").write_text("{}", encoding="utf-8")
                return local_dir

            hub_module = ModuleType("huggingface_hub")
            setattr(hub_module, "snapshot_download", download_snapshot)
            with patch.dict("sys.modules", {"huggingface_hub": hub_module}):
                base_path = _ensure_base_model(cache_dir)

        self.assertEqual(
            calls,
            [
                (
                    "inference-net/Schematron-3B",
                    str(cache_dir / BASE_MODEL_CACHE_NAME),
                )
            ],
        )
        self.assertEqual(base_path, cache_dir / BASE_MODEL_CACHE_NAME)


if __name__ == "__main__":
    unittest.main()
