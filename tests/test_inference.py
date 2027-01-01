import json
import shutil
import tarfile
import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from typing import cast
from unittest.mock import MagicMock, patch

from inference import (
    CATEGORY_TAXONOMY,
    CausalModel,
    ModelS3Client,
    OUTPUT_SCHEMA_JSON,
    ProductExtractor,
    Tokenizer,
    SYSTEM_PROMPT,
    _ensure_adapter,
    _ensure_base_model,
    parse_product_response,
)
from s3_storage import PageContent


class FakeTensor:
    def __init__(self, shape: tuple[int, ...], responses: list[str] | None = None) -> None:
        self.shape = shape
        self.responses = responses or []

    def __getitem__(self, _key: object) -> "FakeTensor":
        return self


class FakeBatch(dict[str, FakeTensor]):
    def to(self, _device: object) -> "FakeBatch":
        return self


class FakeTokenizer:
    eos_token = "</s>"
    eos_token_id = 2
    pad_token = None
    pad_token_id = None
    padding_side = "right"
    chat_template = None

    def __init__(self) -> None:
        self.template_calls: list[
            tuple[list[dict[str, str]], bool, bool]
        ] = []

    def __call__(
        self, text: list[str], *, return_tensors: str, padding: bool
    ) -> FakeBatch:
        return FakeBatch(input_ids=FakeTensor((len(text), 1)))

    def apply_chat_template(
        self,
        _conversation: list[dict[str, str]],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
    ) -> str:
        self.template_calls.append(
            (_conversation, tokenize, add_generation_prompt)
        )
        return ""

    def batch_decode(
        self, sequences: FakeTensor, *, skip_special_tokens: bool
    ) -> list[str]:
        return sequences.responses


class FakeModel:
    device = "cpu"

    def __init__(self, responses: list[str], *, fail_multi_page_batches: bool = False) -> None:
        self.responses = responses
        self.fail_multi_page_batches = fail_multi_page_batches
        self.next_response = 0
        self.batch_sizes: list[int] = []
        self.generation_kwargs: list[dict[str, object]] = []

    def eval(self) -> None:
        pass

    def generate(self, **kwargs: object) -> FakeTensor:
        self.generation_kwargs.append(kwargs)
        input_ids = cast(FakeTensor, kwargs["input_ids"])
        count = input_ids.shape[0]
        self.batch_sizes.append(count)
        if count > 1 and self.fail_multi_page_batches:
            raise RuntimeError("batch failure")
        responses = self.responses[self.next_response : self.next_response + count]
        self.next_response += count
        return FakeTensor((count, 1), responses)


class ModelLoadingTests(unittest.TestCase):
    def test_from_s3_provides_offload_folder_to_model_and_adapter_loaders(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            cache_dir = Path(temp_dir) / ".model"
            adapter_path = cache_dir / "adapter"
            base_model_path = cache_dir / "base"

            base_loader = MagicMock(return_value=FakeModel([]))
            adapter_loader = MagicMock(return_value=FakeModel([]))
            tokenizer_loader = MagicMock(return_value=FakeTokenizer())

            peft_module = ModuleType("peft")
            peft_class = MagicMock()
            peft_class.from_pretrained = adapter_loader
            setattr(peft_module, "PeftModel", peft_class)

            transformers_module = ModuleType("transformers")
            model_class = MagicMock()
            model_class.from_pretrained = base_loader
            tokenizer_class = MagicMock()
            tokenizer_class.from_pretrained = tokenizer_loader
            setattr(transformers_module, "AutoModelForCausalLM", model_class)
            setattr(transformers_module, "AutoTokenizer", tokenizer_class)

            with (
                patch("inference.MODEL_CACHE_DIR", cache_dir),
                patch("inference._adapter_is_present", return_value=True),
                patch("inference._base_model_is_present", return_value=True),
                patch("inference._ensure_adapter", return_value=adapter_path),
                patch.dict(
                    "sys.modules",
                    {"peft": peft_module, "transformers": transformers_module},
                ),
            ):
                ProductExtractor.from_s3(
                    None,
                    s3_client=cast(ModelS3Client, MagicMock()),
                    batch_size=1,
                )

            offload_dir = cache_dir / "offload"
            self.assertTrue(offload_dir.is_dir())
            base_loader.assert_called_once_with(
                str(base_model_path),
                dtype="auto",
                device_map="auto",
                offload_folder=str(offload_dir),
            )
            adapter_loader.assert_called_once_with(
                base_loader.return_value,
                str(adapter_path),
                offload_folder=str(offload_dir),
            )


class PromptConstructionTests(unittest.TestCase):
    def test_schema_and_taxonomy_are_built_from_categories_file(self) -> None:
        schema_path = Path(__file__).parent.parent / "categories.schema.json"
        source = cast(
            dict[str, object],
            json.loads(schema_path.read_text(encoding="utf-8")),
        )
        categories = cast(list[dict[str, object]], source["categories"])
        category_labels = [cast(str, category["category"]) for category in categories]
        subcategory_labels = list(
            dict.fromkeys(
                subcategory
                for category in categories
                for subcategory in cast(list[str], category["subcategories"])
            )
        )

        output_schema = cast(dict[str, object], json.loads(OUTPUT_SCHEMA_JSON))
        properties = cast(dict[str, object], output_schema["properties"])
        self.assertEqual(
            list(properties),
            [
                "product_name",
                "product_category",
                "product_subcategory",
                "image_url",
                "brand",
                "attributes",
            ],
        )
        for field in (
            "product_name",
            "product_category",
            "product_subcategory",
            "image_url",
            "brand",
        ):
            self.assertEqual(
                cast(dict[str, object], properties[field])["type"],
                "string",
            )
        self.assertEqual(
            cast(dict[str, object], properties["product_category"])["enum"],
            category_labels,
        )
        self.assertEqual(
            cast(dict[str, object], properties["product_subcategory"])["enum"],
            subcategory_labels,
        )
        self.assertEqual(
            output_schema["required"],
            [
                "product_name",
                "product_category",
                "product_subcategory",
                "image_url",
                "brand",
                "attributes",
            ],
        )
        self.assertEqual(
            properties["attributes"],
            {"type": "object", "additionalProperties": True},
        )
        self.assertFalse(output_schema["additionalProperties"])

        expected_taxonomy = "\n".join(
            f"- {category['category']}: "
            f"{', '.join(cast(list[str], category['subcategories']))}"
            for category in categories
        )
        self.assertEqual(CATEGORY_TAXONOMY, expected_taxonomy)
        self.assertIn(OUTPUT_SCHEMA_JSON, SYSTEM_PROMPT)
        self.assertIn(CATEGORY_TAXONOMY, SYSTEM_PROMPT)


class ProductResponseTests(unittest.TestCase):
    def test_maps_training_schema_and_converts_empty_values_to_null(self) -> None:
        response = json.dumps(
            {
                "product_name": "Chair",
                "product_category": "Furniture & Bedding",
                "product_subcategory": "Sofas & Chairs",
                "image_url": "",
                "brand": "Example",
                "attributes": {},
            }
        )

        self.assertEqual(
            parse_product_response(response, "https://shop.example/item"),
            {
                "name": "Chair",
                "image_url": None,
                "category": "Furniture & Bedding",
                "subcategory": "Sofas & Chairs",
                "brand": "Example",
                "attributes": None,
            },
        )

    def test_invalid_or_non_object_response_produces_null_fields(self) -> None:
        page_url = "https://shop.example/item"
        with patch("inference.logger.warning") as log_warning:
            result = parse_product_response("not json", page_url)

        self.assertEqual(
            result,
            {
                "name": None,
                "image_url": None,
                "category": None,
                "subcategory": None,
                "brand": None,
                "attributes": None,
            },
        )
        log_warning.assert_called_once_with(
            "Model response was not valid JSON for page %s", page_url
        )

    def test_extracts_pages_in_configured_batches_and_preserves_order(self) -> None:
        model = FakeModel(
            [
                json.dumps({"product_name": "First"}),
                json.dumps({"product_name": "Second"}),
            ]
        )
        tokenizer = FakeTokenizer()
        extractor = ProductExtractor(
            cast(CausalModel, model),
            cast(Tokenizer, tokenizer),
            batch_size=2,
        )
        pages: list[PageContent] = [
            {"url": "https://shop.example/first", "html": "<p>First</p>"},
            {"url": "https://shop.example/second", "html": "<p>Second</p>"},
        ]

        results = extractor.extract(pages)

        self.assertEqual(model.batch_sizes, [2])
        self.assertEqual(
            [result["name"] for result in results],
            ["First", "Second"],
        )
        self.assertEqual(
            tokenizer.template_calls,
            [
                (
                    [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {
                            "role": "user",
                            "content": (
                                "Page URL: https://shop.example/first\n\n"
                                "Cleaned HTML:\n<p>First</p>"
                            ),
                        },
                    ],
                    False,
                    True,
                ),
                (
                    [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {
                            "role": "user",
                            "content": (
                                "Page URL: https://shop.example/second\n\n"
                                "Cleaned HTML:\n<p>Second</p>"
                            ),
                        },
                    ],
                    False,
                    True,
                ),
            ],
        )
        self.assertEqual(model.generation_kwargs[0]["max_new_tokens"], 512)
        self.assertIs(model.generation_kwargs[0]["do_sample"], False)
        self.assertIs(model.generation_kwargs[0]["use_cache"], True)

    def test_retries_failed_batch_per_page(self) -> None:
        model = FakeModel(
            [
                json.dumps({"product_name": "First"}),
                json.dumps({"product_name": "Second"}),
            ],
            fail_multi_page_batches=True,
        )
        extractor = ProductExtractor(
            cast(CausalModel, model),
            cast(Tokenizer, FakeTokenizer()),
            batch_size=2,
        )
        pages: list[PageContent] = [
            {"url": "https://shop.example/first", "html": "<p>First</p>"},
            {"url": "https://shop.example/second", "html": "<p>Second</p>"},
        ]

        with patch("inference.logger.exception"):
            results = extractor.extract(pages)

        self.assertEqual(model.batch_sizes, [2, 1, 1])
        self.assertEqual([result["name"] for result in results], ["First", "Second"])

    def test_uses_cached_adapter_without_downloading_archive(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            cache_dir = Path(temp_dir)
            adapter_dir = cache_dir / "adapter"
            adapter_dir.mkdir()
            (adapter_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
            (adapter_dir / "adapter_model.safetensors").write_bytes(b"weights")
            s3_client = MagicMock()

            adapter_path = _ensure_adapter(
                None,
                s3_client=cast(ModelS3Client, s3_client),
                cache_dir=cache_dir,
            )

        self.assertEqual(adapter_path, cache_dir / "adapter")
        s3_client.download_file.assert_not_called()

    def test_downloads_and_extracts_adapter_when_cache_is_missing(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source_dir = root / "source"
            source_dir.mkdir()
            (source_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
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

    def test_uses_cached_base_model_without_downloading(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            cache_dir = Path(temp_dir)
            base_dir = cache_dir / "base"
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
            [("inference-net/Schematron-8B", str(cache_dir / "base"))],
        )
        self.assertEqual(base_path, cache_dir / "base")


if __name__ == "__main__":
    unittest.main()
