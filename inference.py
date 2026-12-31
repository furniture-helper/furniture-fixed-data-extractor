import json
import math
import os
import shutil
import tarfile
import tempfile
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Protocol, TypedDict, cast
from urllib.parse import urlsplit

from database import JSONValue
from logger import logger
from s3_storage import PageContent


BASE_MODEL_NAME = "inference-net/Schematron-8B"
MODEL_CACHE_DIR = Path(".model")
SYSTEM_PROMPT = """Extract product details from the supplied e-commerce page.
Return only one valid JSON object that conforms to this JSON Schema:
{"$schema":"https://json-schema.org/draft/2020-12/schema","type":"object","properties":{"product_name":{"type":"string"},"product_category":{"type":"string"},"image_url":{"type":"string"},"brand":{"type":"string"},"attributes":{"type":"object","additionalProperties":true}},"required":["product_name","product_category","image_url","brand","attributes"],"additionalProperties":false}
Copy the product name, product category, image URL, brand, and attribute values exactly as they
appear in the page. Do not normalize, translate, infer, resolve, or reformat
them. Keep attribute keys unchanged. Use an empty string for a string field
that is not present and an empty object when no attributes are present. Do not
include markdown or explanations."""


class ProductResult(TypedDict):
    name: str | None
    image_url: str | None
    category: str | None
    brand: str | None
    attributes: JSONValue


class ModelS3Client(Protocol):
    def download_file(self, Bucket: str, Key: str, Filename: str) -> None: ...


class Tensor(Protocol):
    @property
    def shape(self) -> tuple[int, ...]: ...

    def __getitem__(self, key: object) -> "Tensor": ...


class ModelInputs(Protocol):
    def __getitem__(self, key: str) -> Tensor: ...

    def __iter__(self) -> Iterator[str]: ...

    def __len__(self) -> int: ...

    def to(self, device: object) -> "ModelInputs": ...


class CausalModel(Protocol):
    @property
    def device(self) -> object: ...

    def eval(self) -> None: ...

    def generate(self, **kwargs: object) -> Tensor: ...


class ChatMessage(TypedDict):
    role: str
    content: str


class Tokenizer(Protocol):
    eos_token: str | None
    eos_token_id: int | None
    pad_token: str | None
    pad_token_id: int | None
    padding_side: str
    chat_template: str | None

    def __call__(
        self, text: list[str], *, return_tensors: str, padding: bool
    ) -> ModelInputs: ...

    def apply_chat_template(
        self,
        conversation: list[ChatMessage],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
    ) -> str: ...

    def batch_decode(
        self, sequences: Tensor, *, skip_special_tokens: bool
    ) -> list[str]: ...


def _empty_result() -> ProductResult:
    return {
        "name": None,
        "image_url": None,
        "category": None,
        "brand": None,
        "attributes": None,
    }


def _as_json_value(value: object) -> JSONValue | None:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, list):
        parsed_items: list[JSONValue] = []
        for item in cast(list[object], value):
            parsed_item = _as_json_value(item)
            if parsed_item is None and item is not None:
                return None
            parsed_items.append(parsed_item)
        return parsed_items
    if isinstance(value, dict) and all(isinstance(key, str) for key in value):
        parsed_object: dict[str, JSONValue] = {}
        for key, item in cast(dict[object, object], value).items():
            if not isinstance(key, str):
                return None
            parsed_item = _as_json_value(item)
            if parsed_item is None and item is not None:
                return None
            parsed_object[key] = parsed_item
        return parsed_object
    return None


def parse_product_response(response: str) -> ProductResult:
    """Convert model JSON to database fields; absent and empty values become NULL."""
    try:
        decoded: object = json.loads(response)
    except (json.JSONDecodeError, TypeError):
        logger.warning("Model response was not valid JSON")
        return _empty_result()

    if not isinstance(decoded, dict):
        logger.warning("Model response JSON was not an object")
        return _empty_result()

    result = _empty_result()
    decoded_object = cast(dict[object, object], decoded)
    string_fields = {
        "product_name": "name",
        "image_url": "image_url",
        "product_category": "category",
        "brand": "brand",
    }
    for model_key, result_key in string_fields.items():
        value = decoded_object.get(model_key)
        if isinstance(value, str) and value:
            result[result_key] = value

    attributes = decoded_object.get("attributes")
    if isinstance(attributes, dict) and attributes:
        parsed_attributes = _as_json_value(
            cast(dict[object, object], attributes)
        )
        if isinstance(parsed_attributes, dict):
            result["attributes"] = parsed_attributes

    if all(value is None for value in result.values()):
        logger.warning("Model response contained no usable product fields")
    return result


def _safe_extract(archive_path: Path, destination: Path) -> None:
    root = destination.resolve()
    with tarfile.open(archive_path, mode="r:gz") as archive:
        members = archive.getmembers()
        for member in members:
            target = (destination / member.name).resolve()
            if not target.is_relative_to(root) or not (member.isfile() or member.isdir()):
                raise ValueError("Model archive contains an unsupported or unsafe path")
        archive.extractall(destination, members=members, filter="data")


def _find_adapter_directory(root: Path) -> Path:
    adapter_configs = list(root.rglob("adapter_config.json"))
    if len(adapter_configs) != 1:
        raise ValueError("Model archive must contain exactly one adapter_config.json")
    return adapter_configs[0].parent


def _adapter_is_present(path: Path) -> bool:
    has_weights = any(
        candidate.is_file()
        for pattern in ("adapter_model.safetensors", "adapter_model.bin")
        for candidate in path.glob(pattern)
    )
    return (path / "adapter_config.json").is_file() and has_weights


def _base_model_is_present(path: Path) -> bool:
    has_weights = any(path.glob("model*.safetensors")) or any(
        path.glob("pytorch_model*.bin")
    )
    has_tokenizer = any(
        (path / filename).is_file()
        for filename in ("tokenizer.json", "tokenizer.model", "spiece.model", "vocab.json")
    )
    return (path / "config.json").is_file() and has_weights and has_tokenizer


def _model_archive_location(model_s3_path: str) -> tuple[str, str]:
    parsed = urlsplit(model_s3_path)
    key = parsed.path.lstrip("/")
    if parsed.scheme != "s3" or not parsed.netloc or not key:
        raise ValueError("MODEL_S3_PATH must use the form s3://bucket/key")
    return parsed.netloc, key


def _ensure_adapter(
    model_s3_path: str | None, *, s3_client: ModelS3Client, cache_dir: Path
) -> Path:
    adapter_path = cache_dir / "adapter"
    if _adapter_is_present(adapter_path):
        return adapter_path
    if not model_s3_path:
        raise ValueError(
            "MODEL_S3_PATH is required when the LoRA adapter is not cached"
        )

    bucket_name, key = _model_archive_location(model_s3_path)
    archive_path = cache_dir / "adapter.tar.gz"
    s3_client.download_file(
        Bucket=bucket_name, Key=key, Filename=str(archive_path)
    )
    with tempfile.TemporaryDirectory(prefix="adapter-stage-", dir=cache_dir) as stage:
        stage_path = Path(stage)
        _safe_extract(archive_path, stage_path)
        extracted_adapter = _find_adapter_directory(stage_path)
        if not _adapter_is_present(extracted_adapter):
            raise ValueError("Model archive is missing LoRA adapter weights")
        if adapter_path.exists():
            shutil.rmtree(adapter_path)
        shutil.move(str(extracted_adapter), str(adapter_path))
    return adapter_path


def _ensure_base_model(cache_dir: Path) -> Path:
    base_model_path = cache_dir / "base"
    if not _base_model_is_present(base_model_path):
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id=BASE_MODEL_NAME,
            local_dir=str(base_model_path),
        )
    if not _base_model_is_present(base_model_path):
        raise ValueError("Downloaded base model is missing required model or tokenizer files")
    return base_model_path


def _positive_batch_size(value: str | None) -> int:
    if value is None:
        return 1
    try:
        batch_size = int(value)
    except ValueError as error:
        raise ValueError("MAX_INFERENCE_BATCH_SIZE must be a positive integer") from error
    if batch_size <= 0:
        raise ValueError("MAX_INFERENCE_BATCH_SIZE must be a positive integer")
    return batch_size


class ProductExtractor:
    def __init__(
        self,
        model: CausalModel,
        tokenizer: Tokenizer,
        *,
        batch_size: int,
        max_new_tokens: int = 1024,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        if max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be a positive integer")
        self.model = model
        self.tokenizer = tokenizer
        self.batch_size = batch_size
        self.max_new_tokens = max_new_tokens
        self.model.eval()
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    @classmethod
    def from_s3(
        cls,
        model_s3_path: str | None,
        *,
        s3_client: ModelS3Client,
        batch_size: int,
    ) -> "ProductExtractor":
        cache_dir = MODEL_CACHE_DIR
        cache_dir.mkdir(parents=True, exist_ok=True)
        adapter_cached = _adapter_is_present(cache_dir / "adapter")
        base_model_cached = _base_model_is_present(cache_dir / "base")
        adapter_path = _ensure_adapter(
            None if adapter_cached else model_s3_path,
            s3_client=s3_client,
            cache_dir=cache_dir,
        )
        base_model_path = (
            cache_dir / "base" if base_model_cached else _ensure_base_model(cache_dir)
        )

        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        base_model = AutoModelForCausalLM.from_pretrained(
            str(base_model_path), torch_dtype="auto", device_map="auto"
        )
        model = PeftModel.from_pretrained(base_model, str(adapter_path))
        tokenizer = AutoTokenizer.from_pretrained(str(base_model_path))
        return cls(
            cast(CausalModel, model),
            cast(Tokenizer, tokenizer),
            batch_size=batch_size,
        )

    def _format_prompt(self, html: str) -> str:
        messages: list[ChatMessage] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"HTML page:\n{html}"},
        ]
        if self.tokenizer.chat_template:
            return self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        return f"{SYSTEM_PROMPT}\n\nHTML page:\n{html}\n\n"

    def _generate(self, prompts: list[str]) -> list[str]:
        tokenized = self.tokenizer(
            prompts, return_tensors="pt", padding=True
        ).to(self.model.device)
        inputs = {name: tokenized[name] for name in tokenized}
        input_width = inputs["input_ids"].shape[1]
        generated = self.model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        return self.tokenizer.batch_decode(
            generated[:, input_width:], skip_special_tokens=True
        )

    def extract(self, pages: Sequence[PageContent]) -> list[ProductResult]:
        """Return one product result per page, preserving input order."""
        results: list[ProductResult] = []
        valid_pages = [page for page in pages if page["html"] is not None]
        valid_results: list[ProductResult] = []

        for offset in range(0, len(valid_pages), self.batch_size):
            batch = valid_pages[offset : offset + self.batch_size]
            prompts = [self._format_prompt(cast(str, page["html"])) for page in batch]
            try:
                responses = self._generate(prompts)
                if len(responses) != len(batch):
                    raise ValueError("Inference returned an unexpected number of responses")
                valid_results.extend(parse_product_response(response) for response in responses)
            except Exception:
                logger.exception(
                    "Batched inference failed for %d pages; retrying individually",
                    len(batch),
                )
                for prompt in prompts:
                    try:
                        response = self._generate([prompt])[0]
                        valid_results.append(parse_product_response(response))
                    except Exception:
                        logger.exception("Inference failed for one page")
                        valid_results.append(_empty_result())

        valid_iter = iter(valid_results)
        for page in pages:
            results.append(next(valid_iter) if page["html"] is not None else _empty_result())
        return results


def configured_batch_size() -> int:
    return _positive_batch_size(os.environ.get("MAX_INFERENCE_BATCH_SIZE"))
