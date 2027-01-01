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


class CategoryDefinition(TypedDict):
    category: str
    subcategories: list[str]


def _load_categories(path: Path) -> list[CategoryDefinition]:
    raw: object = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Category schema must be a JSON object")

    categories_value = cast(dict[object, object], raw).get("categories")
    if not isinstance(categories_value, list):
        raise ValueError("Category schema must contain a categories list")

    categories: list[CategoryDefinition] = []
    for raw_category in cast(list[object], categories_value):
        if not isinstance(raw_category, dict):
            raise ValueError("Each category schema entry must be an object")
        category_object = cast(dict[object, object], raw_category)
        category = category_object.get("category")
        subcategories_value = category_object.get("subcategories")
        if not isinstance(category, str):
            raise ValueError("Each category schema entry must have a string category")
        if not isinstance(subcategories_value, list):
            raise ValueError(
                "Each category schema entry must have a subcategories list"
            )

        subcategories: list[str] = []
        for subcategory in cast(list[object], subcategories_value):
            if not isinstance(subcategory, str):
                raise ValueError("Category subcategory labels must be strings")
            subcategories.append(subcategory)
        categories.append({"category": category, "subcategories": subcategories})

    return categories


def _build_prompt_values(
    categories: Sequence[CategoryDefinition],
) -> tuple[str, str]:
    category_labels = [category["category"] for category in categories]
    subcategory_labels = list(
        dict.fromkeys(
            subcategory
            for category in categories
            for subcategory in category["subcategories"]
        )
    )
    schema: dict[str, object] = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "properties": {
            "product_name": {"type": "string"},
            "product_category": {"type": "string", "enum": category_labels},
            "product_subcategory": {
                "type": "string",
                "enum": subcategory_labels,
            },
            "image_url": {"type": "string"},
            "brand": {"type": "string"},
            "attributes": {"type": "object", "additionalProperties": True},
        },
        "required": [
            "product_name",
            "product_category",
            "product_subcategory",
            "image_url",
            "brand",
            "attributes",
        ],
        "additionalProperties": False,
    }
    output_schema_json = json.dumps(schema, separators=(",", ":"), ensure_ascii=False)
    category_taxonomy = "\n".join(
        f"- {category['category']}: {', '.join(category['subcategories'])}"
        for category in categories
    )
    return output_schema_json, category_taxonomy


OUTPUT_SCHEMA_JSON, CATEGORY_TAXONOMY = _build_prompt_values(
    _load_categories(Path(__file__).with_name("categories.schema.json"))
)
SYSTEM_PROMPT = f"""Extract product details and taxonomy labels from the supplied e-commerce page.
Return only one valid JSON object that conforms to this JSON Schema:
{OUTPUT_SCHEMA_JSON}
Classify the product into exactly one product_category and a matching
product_subcategory using the exact labels in this taxonomy:
{CATEGORY_TAXONOMY}
The subcategory must be listed under the selected category. Base this
classification on the product information; do not copy category labels from
page text. Copy product_name, image_url, brand, and attribute values from the
page without normalizing, translating, or reformatting them. Keep attribute
keys unchanged. Use an empty string for a string field that is not present and
an empty object when no attributes are present. Do not include markdown or
explanations."""


class ProductResult(TypedDict):
    name: str | None
    image_url: str | None
    category: str | None
    subcategory: str | None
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
        "subcategory": None,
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


def parse_product_response(response: str, page_url: str) -> ProductResult:
    """Convert model JSON to database fields; absent and empty values become NULL."""
    try:
        decoded: object = json.loads(response)
    except (json.JSONDecodeError, TypeError):
        logger.warning("Model response was not valid JSON for page %s", page_url)
        return _empty_result()

    if not isinstance(decoded, dict):
        logger.warning("Model response JSON was not an object for page %s", page_url)
        return _empty_result()

    result = _empty_result()
    decoded_object = cast(dict[object, object], decoded)
    string_fields = {
        "product_name": "name",
        "image_url": "image_url",
        "product_category": "category",
        "product_subcategory": "subcategory",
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
        logger.warning(
            "Model response contained no usable product fields for page %s", page_url
        )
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
        max_new_tokens: int = 512,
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
        offload_dir = cache_dir / "offload"
        offload_dir.mkdir(parents=True, exist_ok=True)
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
            str(base_model_path),
            dtype="auto",
            device_map="auto",
            offload_folder=str(offload_dir),
        )
        model = PeftModel.from_pretrained(
            base_model,
            str(adapter_path),
            offload_folder=str(offload_dir),
        )
        tokenizer = AutoTokenizer.from_pretrained(str(base_model_path))
        return cls(
            cast(CausalModel, model),
            cast(Tokenizer, tokenizer),
            batch_size=batch_size,
        )

    def _format_prompt(self, url: str, content: str) -> str:
        messages: list[ChatMessage] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Page URL: {url}\n\nCleaned HTML:\n{content}",
            },
        ]
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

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
            use_cache=True,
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
            prompts = [
                self._format_prompt(page["url"], cast(str, page["html"]))
                for page in batch
            ]
            try:
                responses = self._generate(prompts)
                if len(responses) != len(batch):
                    raise ValueError("Inference returned an unexpected number of responses")
                valid_results.extend(
                    parse_product_response(response, page["url"])
                    for page, response in zip(batch, responses, strict=True)
                )
            except Exception:
                logger.exception(
                    "Batched inference failed for %d pages; retrying individually",
                    len(batch),
                )
                for page, prompt in zip(batch, prompts, strict=True):
                    try:
                        response = self._generate([prompt])[0]
                        valid_results.append(
                            parse_product_response(response, page["url"])
                        )
                    except Exception:
                        logger.exception(
                            "Inference failed for page %s", page["url"]
                        )
                        valid_results.append(_empty_result())

        valid_iter = iter(valid_results)
        for page in pages:
            results.append(next(valid_iter) if page["html"] is not None else _empty_result())
        return results


def configured_batch_size() -> int:
    return _positive_batch_size(os.environ.get("MAX_INFERENCE_BATCH_SIZE"))
