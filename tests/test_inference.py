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
    CausalModel,
    ModelS3Client,
    ProductExtractor,
    Tokenizer,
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

    def eval(self) -> None:
        pass

    def generate(self, **kwargs: object) -> FakeTensor:
        input_ids = cast(FakeTensor, kwargs["input_ids"])
        count = input_ids.shape[0]
        self.batch_sizes.append(count)
        if count > 1 and self.fail_multi_page_batches:
            raise RuntimeError("batch failure")
        responses = self.responses[self.next_response : self.next_response + count]
        self.next_response += count
        return FakeTensor((count, 1), responses)


class ProductResponseTests(unittest.TestCase):
    def test_maps_training_schema_and_converts_empty_values_to_null(self) -> None:
        response = json.dumps(
            {
                "product_name": "Chair",
                "product_category": "Furniture",
                "image_url": "",
                "brand": "Example",
                "attributes": {},
            }
        )

        self.assertEqual(
            parse_product_response(response),
            {
                "name": "Chair",
                "image_url": None,
                "category": "Furniture",
                "brand": "Example",
                "attributes": None,
            },
        )

    def test_invalid_or_non_object_response_produces_null_fields(self) -> None:
        self.assertEqual(
            parse_product_response("not json"),
            {
                "name": None,
                "image_url": None,
                "category": None,
                "brand": None,
                "attributes": None,
            },
        )

    def test_extracts_pages_in_configured_batches_and_preserves_order(self) -> None:
        model = FakeModel(
            [
                json.dumps({"product_name": "First"}),
                json.dumps({"product_name": "Second"}),
            ]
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

        results = extractor.extract(pages)

        self.assertEqual(model.batch_sizes, [2])
        self.assertEqual(
            [result["name"] for result in results],
            ["First", "Second"],
        )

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
