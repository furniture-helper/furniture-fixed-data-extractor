import html
import json
import os
import re
import shutil
import signal
import subprocess
import tarfile
import tempfile
import threading
import time
from collections.abc import Iterable, Iterator, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from http.client import HTTPException
from itertools import islice
from pathlib import Path
from typing import Literal, Protocol, TypedDict, cast
from urllib.error import HTTPError, URLError
from urllib.parse import unquote, urlsplit
from urllib.request import Request, urlopen

from database import JSONValue
from logger import logger, page_id
from s3_storage import PageContent
from train_product_extraction_unsloth_qlora import (
    CATEGORY_SUBCATEGORIES,
    OUTPUT_SCHEMA,
    parse_generated_json,
    render_prompt_ids,
)


BASE_MODEL_NAME = "inference-net/Schematron-3B"
MODEL_CACHE_DIR = Path(".model")
BASE_MODEL_CACHE_NAME = "base-schematron-3b"
ADAPTER_CACHE_NAME = "adapter-schematron-3b"
MAX_NEW_TOKENS = 512
MAX_MODEL_LEN = 8192
MAX_PROMPT_TOKENS = MAX_MODEL_LEN - MAX_NEW_TOKENS
# HTTP statuses that reject one request without implying the server is unhealthy.
_REJECTED_REQUEST_STATUSES = frozenset({400, 413, 422})
VLLM_HOST = "127.0.0.1"
VLLM_PORT = 8000
VLLM_STARTUP_TIMEOUT_SECONDS = 600
_LOGGED_OUTPUT_CHARACTERS = 1000
RETRY_REPETITION_PENALTY = 1.05
# One branch per category so decoding cannot pair it with another's subcategory.
# Property order matches OUTPUT_SCHEMA, and so the training targets.
GUIDED_OUTPUT_SCHEMA: dict[str, object] = {
    "anyOf": [
        {
            "type": "object",
            "properties": {
                **OUTPUT_SCHEMA["properties"],
                "product_category": {"type": "string", "enum": [category]},
                "product_subcategory": {"type": "string", "enum": subcategories},
            },
            "required": OUTPUT_SCHEMA["required"],
            "additionalProperties": False,
        }
        for category, subcategories in CATEGORY_SUBCATEGORIES.items()
    ]
}


class ProductResult(TypedDict):
    name: str | None
    image_url: str | None
    category: str | None
    subcategory: str | None
    brand: str | None
    attributes: JSONValue


InferenceOutcome = Literal[
    "accepted",
    "invalid_json",
    "schema_invalid",
    "non_finite_number",
    "not_on_page",
]


class ModelS3Client(Protocol):
    def download_file(self, Bucket: str, Key: str, Filename: str) -> None: ...


class ChatTokenizer(Protocol):
    """The tokenizer members used here and by the training prompt renderer."""

    chat_template: object
    eos_token_id: int

    def __call__(
        self, text: str, *, add_special_tokens: bool
    ) -> Mapping[str, list[int]]: ...

    def apply_chat_template(
        self,
        conversation: list[dict[str, str]],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
    ) -> list[int]: ...

    def decode(self, token_ids: list[int], *, skip_special_tokens: bool) -> str: ...


class Completion(TypedDict):
    text: str
    finish_reason: str | None
    completion_tokens: int | None


class InferenceServerError(RuntimeError):
    """The server or its transport failed; results must not be persisted."""


class RequestRejectedError(RuntimeError):
    """The server rejected one page's request."""


class InferenceClient(Protocol):
    def generate(
        self,
        prompt_ids: list[int],
        *,
        eos_token_id: int,
        repetition_penalty: float = 1.0,
    ) -> Completion: ...

    def close(self) -> None: ...


class VllmServeClient:
    def __init__(
        self,
        base_model_path: Path,
        adapter_path: Path,
        *,
        batch_size: int,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        self.base_model_path = base_model_path
        self.adapter_path = adapter_path
        self.batch_size = batch_size
        self.process: subprocess.Popen[bytes] | None = None
        self.base_url = f"http://{VLLM_HOST}:{VLLM_PORT}"

    def command(self) -> list[str]:
        return [
            "vllm",
            "serve",
            str(self.base_model_path),
            "--host",
            VLLM_HOST,
            "--port",
            str(VLLM_PORT),
            "--dtype",
            "bfloat16",
            "--quantization",
            "bitsandbytes",
            "--enable-lora",
            "--lora-modules",
            f"product-extractor={self.adapter_path}",
            "--max-lora-rank",
            "16",
            "--max-loras",
            "1",
            "--max-model-len",
            str(MAX_MODEL_LEN),
            "--max-num-seqs",
            str(self.batch_size),
            "--gpu-memory-utilization",
            "0.9",
            "--enable-prefix-caching",
            "--generation-config",
            "vllm",
            "--disable-log-requests",
        ]

    def start(self) -> None:
        if self.process is not None:
            raise RuntimeError("vLLM server has already been started")
        started_at = time.monotonic()
        self.process = subprocess.Popen(self.command())
        deadline = time.monotonic() + VLLM_STARTUP_TIMEOUT_SECONDS
        while time.monotonic() < deadline:
            return_code = self.process.poll()
            if return_code is not None:
                raise RuntimeError(
                    f"vLLM server exited during startup with status {return_code}"
                )
            try:
                with urlopen(f"{self.base_url}/health", timeout=2) as response:
                    if response.status == 200:
                        logger.info(
                            "vLLM server is ready",
                            extra={
                                "event": "vllm.server_ready",
                                "context": {
                                    "startup_seconds": round(
                                        time.monotonic() - started_at, 3
                                    )
                                },
                            },
                        )
                        return
            except (TimeoutError, URLError):
                time.sleep(1)

        self.close()
        raise TimeoutError("vLLM server did not become ready before the timeout")

    def _post(self, path: str, payload: dict[str, object]) -> dict[object, object]:
        request = Request(
            f"{self.base_url}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=1800) as response:
                decoded: object = json.loads(response.read())
        except HTTPError as error:
            error_type = (
                RequestRejectedError
                if error.code in _REJECTED_REQUEST_STATUSES
                else InferenceServerError
            )
            raise error_type(f"vLLM request failed with HTTP {error.code}") from error
        except (OSError, HTTPException, ValueError) as error:
            raise InferenceServerError(
                "Could not get a response from the vLLM inference server"
            ) from error

        if not isinstance(decoded, dict):
            raise InferenceServerError("vLLM returned a non-object response")
        return cast(dict[object, object], decoded)

    def generate(
        self,
        prompt_ids: list[int],
        *,
        eos_token_id: int,
        repetition_penalty: float = 1.0,
    ) -> Completion:
        # Token IDs are sent as-is so vLLM cannot re-tokenize or add a second BOS.
        payload: dict[str, object] = {
            "model": "product-extractor",
            "prompt": prompt_ids,
            "max_tokens": MAX_NEW_TOKENS,
            "temperature": 0.0,
            "repetition_penalty": repetition_penalty,
            "stop_token_ids": [eos_token_id],
            "skip_special_tokens": True,
            "guided_json": GUIDED_OUTPUT_SCHEMA,
        }
        response_object = self._post("/v1/completions", payload)
        choices = response_object.get("choices")
        if not isinstance(choices, list) or not choices:
            raise InferenceServerError("vLLM response did not contain a completion")
        first_choice = cast(list[object], choices)[0]
        if not isinstance(first_choice, dict):
            raise InferenceServerError("vLLM returned an invalid completion")
        choice = cast(dict[object, object], first_choice)
        content = choice.get("text")
        if not isinstance(content, str):
            raise InferenceServerError("vLLM completion text was not a string")
        finish_reason = choice.get("finish_reason")
        usage = response_object.get("usage")
        completion_tokens = (
            usage.get("completion_tokens")
            if isinstance(usage, dict)
            and type(usage.get("completion_tokens")) is int
            else None
        )
        return {
            "text": content.strip(),
            "finish_reason": finish_reason if isinstance(finish_reason, str) else None,
            "completion_tokens": completion_tokens,
        }

    def close(self) -> None:
        if self.process is None or self.process.poll() is not None:
            return
        if os.name == "posix":
            self.process.send_signal(signal.SIGINT)
        else:
            self.process.terminate()
        try:
            self.process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()


def _empty_result() -> ProductResult:
    return {
        "name": None,
        "image_url": None,
        "category": None,
        "subcategory": None,
        "brand": None,
        "attributes": None,
    }


def _rejection_detail(response: str) -> str:
    def reject_duplicate_keys(
        pairs: list[tuple[str, JSONValue]],
    ) -> dict[str, JSONValue]:
        parsed: dict[str, JSONValue] = {}
        for key, value in pairs:
            if key in parsed:
                raise ValueError(f"Duplicate JSON key: {key[:100]}")
            parsed[key] = value
        return parsed

    try:
        json.loads(response, object_pairs_hook=reject_duplicate_keys)
    except ValueError as error:
        return str(error)
    return "Valid JSON that fails the field, type, or category checks"


def _output_context(response: str) -> dict[str, str | int]:
    """Describe rejected output for logs, keeping both ends to expose loops."""
    return {
        "detail": _rejection_detail(response),
        "output_characters": len(response),
        "output_start": response[:_LOGGED_OUTPUT_CHARACTERS],
        "output_end": response[_LOGGED_OUTPUT_CHARACTERS:][
            -_LOGGED_OUTPUT_CHARACTERS:
        ],
    }


def _appears_on_page(value: str, url: str, html_content: str) -> bool:
    """Whether a value was copied from the page, ignoring case, spacing and encoding."""

    def normalize(text: str) -> str:
        # Image URLs are often percent-encoded, e.g. /_next/image?url=https%3A%2F%2F...
        return " ".join(unquote(html.unescape(text)).split()).casefold()

    sources = (
        url,
        html_content,
        # Text split across tags, either between words or within one.
        re.sub(r"<[^>]+>", " ", html_content),
        re.sub(r"<[^>]+>", "", html_content),
    )
    wanted = normalize(value)
    return any(wanted in normalize(source) for source in sources)


def parse_product_response(response: str, page_url: str) -> ProductResult:
    """Convert model JSON to database fields; empty values become NULL.

    Output that is not schema valid is rejected as a whole, never repaired.
    """
    result, _ = _parse_product_response(response, page_id(page_url))
    return result


def _parse_product_response(
    response: str, page_identifier: str, attempt: str = "guided"
) -> tuple[ProductResult, InferenceOutcome]:
    parsed, json_valid, schema_valid = parse_generated_json(response)
    if not schema_valid:
        status = "schema_invalid" if json_valid else "invalid_json"
        logger.warning(
            "Rejected model response",
            extra={
                "event": "inference.output_rejected",
                "context": {
                    "page_id": page_identifier,
                    "attempt": attempt,
                    "reason": status,
                    **_output_context(response),
                },
            },
        )
        return _empty_result(), status

    decoded = cast(dict[str, JSONValue], parsed)
    attributes = decoded["attributes"]
    try:
        # Overflowing numbers parse as infinity, which JSONB cannot store.
        json.dumps(attributes, allow_nan=False)
    except ValueError:
        logger.warning(
            "Rejected model response",
            extra={
                "event": "inference.output_rejected",
                "context": {
                    "page_id": page_identifier,
                    "attempt": attempt,
                    "reason": "non_finite_number",
                    **_output_context(response),
                },
            },
        )
        return _empty_result(), "non_finite_number"

    def text_field(key: str) -> str | None:
        return cast(str, decoded[key]) or None

    return (
        {
            "name": text_field("product_name"),
            "image_url": text_field("image_url"),
            "category": text_field("product_category"),
            "subcategory": text_field("product_subcategory"),
            "brand": text_field("brand"),
            "attributes": attributes or None,
        },
        "accepted",
    )


def _load_tokenizer(adapter_path: Path) -> ChatTokenizer:
    """Load the tokenizer saved with the adapter, as used during training."""
    from transformers import AutoTokenizer

    # The training job's newer Transformers saves "from_slow", which makes 4.x
    # fail to load it. Rewrite the file because vLLM loads this tokenizer too.
    config_path = adapter_path / "tokenizer_config.json"
    config = cast(
        dict[str, JSONValue], json.loads(config_path.read_text(encoding="utf-8"))
    )
    if config.pop("from_slow", None) is not None:
        config_path.write_text(json.dumps(config), encoding="utf-8")

    return cast(ChatTokenizer, AutoTokenizer.from_pretrained(str(adapter_path)))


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


def _validate_adapter_base_model(path: Path) -> None:
    config: object = json.loads(
        (path / "adapter_config.json").read_text(encoding="utf-8")
    )
    if not isinstance(config, dict):
        raise ValueError("LoRA adapter config must be a JSON object")
    configured_base = cast(dict[object, object], config).get(
        "base_model_name_or_path"
    )
    if configured_base != BASE_MODEL_NAME:
        raise ValueError(
            f"LoRA adapter must target {BASE_MODEL_NAME}; found {configured_base!r}"
        )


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
    adapter_path = cache_dir / ADAPTER_CACHE_NAME
    if _adapter_is_present(adapter_path):
        _validate_adapter_base_model(adapter_path)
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
        _validate_adapter_base_model(extracted_adapter)
        if adapter_path.exists():
            shutil.rmtree(adapter_path)
        shutil.move(str(extracted_adapter), str(adapter_path))
    return adapter_path


def _ensure_base_model(cache_dir: Path) -> Path:
    base_model_path = cache_dir / BASE_MODEL_CACHE_NAME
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
        model: InferenceClient,
        *,
        tokenizer: ChatTokenizer,
        batch_size: int,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        self.model = model
        self.tokenizer = tokenizer
        self.batch_size = batch_size
        # Fast tokenizers are not safe to share across threads.
        self._tokenizer_lock = threading.Lock()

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
        adapter_cached = _adapter_is_present(cache_dir / ADAPTER_CACHE_NAME)
        base_model_cached = _base_model_is_present(
            cache_dir / BASE_MODEL_CACHE_NAME
        )
        adapter_path = _ensure_adapter(
            None if adapter_cached else model_s3_path,
            s3_client=s3_client,
            cache_dir=cache_dir,
        )
        base_model_path = (
            cache_dir / BASE_MODEL_CACHE_NAME
            if base_model_cached
            else _ensure_base_model(cache_dir)
        )
        tokenizer = _load_tokenizer(adapter_path)

        model = VllmServeClient(
            base_model_path,
            adapter_path,
            batch_size=batch_size,
        )
        extractor = cls(model, tokenizer=tokenizer, batch_size=batch_size)
        try:
            model.start()
            # Fail here if every request would be rejected (e.g. unsupported schema).
            model.generate(
                extractor._prompt_ids("about:blank", ""),
                eos_token_id=tokenizer.eos_token_id,
            )
        except Exception:
            model.close()
            raise
        return extractor

    def close(self) -> None:
        self.model.close()

    def _prompt_ids(self, url: str, content: str) -> list[int]:
        """Render the prompt exactly as in training, truncating long content."""
        with self._tokenizer_lock:
            prompt_ids, truncated = render_prompt_ids(
                self.tokenizer, url, content, MAX_PROMPT_TOKENS
            )
        # Transformers 5 can return a mapping here, which would yield string keys.
        assert all(isinstance(token_id, int) for token_id in prompt_ids)
        if truncated:
            logger.warning(
                "Input HTML was truncated to fit the context window",
                extra={
                    "event": "inference.prompt_truncated",
                    "context": {
                        "page_id": page_id(url),
                        "prompt_tokens": len(prompt_ids),
                        "max_prompt_tokens": MAX_PROMPT_TOKENS,
                    },
                },
            )
        return prompt_ids

    def _extract_page(self, page: PageContent) -> ProductResult:
        url = page["url"]
        identifier = page_id(url)
        if page["html"] is None:
            logger.warning(
                "Page content is unavailable",
                extra={
                    "event": "inference.page_completed",
                    "context": {"page_id": identifier, "outcome": "missing_html"},
                },
            )
            return _empty_result()
        try:
            prompt_ids = self._prompt_ids(url, page["html"])
        except ValueError:
            logger.warning(
                "Could not build an inference prompt",
                extra={
                    "event": "inference.page_completed",
                    "context": {"page_id": identifier, "outcome": "prompt_rejected"},
                },
            )
            return _empty_result()
        return self._infer_with_retries(prompt_ids, url, page["html"])

    def _infer_with_retries(
        self, prompt_ids: list[int], url: str, html_content: str
    ) -> ProductResult:
        """Retry rejected output once with a repetition penalty."""
        identifier = page_id(url)
        attempts = (("guided", 1.0), ("penalized", RETRY_REPETITION_PENALTY))
        started_at = time.monotonic()
        result = _empty_result()
        outcome: InferenceOutcome | Literal["request_rejected"] = "request_rejected"
        completion: Completion | None = None
        final_attempt = attempts[0][0]
        for attempt, repetition_penalty in attempts:
            try:
                completion = self.model.generate(
                    prompt_ids,
                    eos_token_id=self.tokenizer.eos_token_id,
                    repetition_penalty=repetition_penalty,
                )
            except RequestRejectedError:
                logger.warning(
                    "Inference request was rejected",
                    extra={
                        "event": "inference.request_rejected",
                        "context": {"page_id": identifier, "attempt": attempt},
                    },
                )
                # A page the server refuses outright is not worth retrying.
                if completion is None:
                    break
                continue
            except InferenceServerError:
                logger.error(
                    "Inference server failed",
                    extra={
                        "event": "inference.server_failure",
                        "context": {
                            "page_id": identifier,
                            "attempt": attempt,
                            "prompt_tokens": len(prompt_ids),
                            "inference_seconds": round(
                                time.monotonic() - started_at, 3
                            ),
                        },
                    },
                )
                raise
            final_attempt = attempt
            if completion["finish_reason"] == "length":
                logger.warning(
                    "Model output reached the token limit",
                    extra={
                        "event": "inference.output_truncated",
                        "context": {
                            "page_id": identifier,
                            "attempt": attempt,
                            "max_new_tokens": MAX_NEW_TOKENS,
                            "completion_tokens": completion["completion_tokens"],
                        },
                    },
                )
            result, outcome = _parse_product_response(
                completion["text"], identifier, attempt
            )
            # The penalty also discourages copying, so check copied values.
            if (
                attempt == "penalized"
                and outcome == "accepted"
                and not all(
                    _appears_on_page(value, url, html_content)
                    for value in (result["name"], result["image_url"])
                    if value is not None
                )
            ):
                logger.warning(
                    "Rejected model response",
                    extra={
                        "event": "inference.output_rejected",
                        "context": {
                            "page_id": identifier,
                            "attempt": attempt,
                            "reason": "not_on_page",
                            **_output_context(completion["text"]),
                            "detail": "Name or image URL is not on the page",
                        },
                    },
                )
                result, outcome = _empty_result(), "not_on_page"
            if outcome == "accepted":
                break
        logger.info(
            "Inference page completed",
            extra={
                "event": "inference.page_completed",
                "context": {
                    "page_id": identifier,
                    "outcome": outcome,
                    "attempt": final_attempt,
                    "prompt_tokens": len(prompt_ids),
                    "completion_tokens": (
                        completion["completion_tokens"] if completion else None
                    ),
                    "finish_reason": (
                        completion["finish_reason"] if completion else None
                    ),
                    "inference_seconds": round(time.monotonic() - started_at, 3),
                },
            },
        )
        return result

    def extract(
        self, pages: Iterable[PageContent]
    ) -> Iterator[tuple[PageContent, ProductResult]]:
        """Yield each page with its result as soon as it finishes.

        Pages are read ahead of the free slots so a slow page never idles the others.
        Raises InferenceServerError if the server cannot be relied on.
        """
        source = iter(pages)
        pending: dict[Future[ProductResult], PageContent] = {}
        executor = ThreadPoolExecutor(max_workers=self.batch_size)
        try:
            while True:
                for page in islice(source, 2 * self.batch_size - len(pending)):
                    pending[executor.submit(self._extract_page, page)] = page
                if not pending:
                    return
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    yield pending.pop(future), future.result()
        finally:
            executor.shutdown(cancel_futures=True)


def configured_batch_size() -> int:
    return _positive_batch_size(os.environ.get("MAX_INFERENCE_BATCH_SIZE"))
