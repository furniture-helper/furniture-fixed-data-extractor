"""SageMaker entry point for Unsloth QLoRA product extraction fine-tuning."""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Any


LOGGER = logging.getLogger("product_extraction_training")
CATEGORY_SCHEMA_CANDIDATES = (
    Path(__file__).with_name("categories.schema.json"),
    Path(__file__).resolve().parent.parent / "categories.schema.json",
)
CATEGORY_SCHEMA_PATH = next(
    (path for path in CATEGORY_SCHEMA_CANDIDATES if path.is_file()),
    None,
)
if CATEGORY_SCHEMA_PATH is None:
    raise FileNotFoundError(
        "categories.schema.json must be next to the training script or in the repository root."
    )
with CATEGORY_SCHEMA_PATH.open("r", encoding="utf-8") as category_schema_file:
    CATEGORY_SCHEMA = json.load(category_schema_file)
CATEGORY_SUBCATEGORIES = {
    entry["category"]: entry["subcategories"]
    for entry in CATEGORY_SCHEMA["categories"]
}
CATEGORY_NAMES = list(CATEGORY_SUBCATEGORIES)
SUBCATEGORY_NAMES = sorted({
    subcategory
    for subcategories in CATEGORY_SUBCATEGORIES.values()
    for subcategory in subcategories
})
CATEGORY_TAXONOMY_PROMPT = "\n".join(
    f"- {category}: {', '.join(subcategories)}"
    for category, subcategories in CATEGORY_SUBCATEGORIES.items()
)
EXPECTED_FIELDS = {
    "product_name",
    "product_category",
    "product_subcategory",
    "image_url",
    "brand",
    "attributes",
}
OUTPUT_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "properties": {
        "product_name": {"type": "string"},
        "product_category": {"type": "string", "enum": CATEGORY_NAMES},
        "product_subcategory": {"type": "string", "enum": SUBCATEGORY_NAMES},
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
SYSTEM_PROMPT = f"""Extract product details and taxonomy labels from the supplied e-commerce page.
Return only one valid JSON object that conforms to this JSON Schema:
{json.dumps(OUTPUT_SCHEMA, ensure_ascii=False, separators=(",", ":"))}
Classify the product into exactly one product_category and a matching
product_subcategory using the exact labels in this taxonomy:
{CATEGORY_TAXONOMY_PROMPT}
The subcategory must be listed under the selected category. Base this
classification on the product information; do not copy category labels from
page text. Copy product_name, image_url, brand, and attribute values from the
page without normalizing, translating, or reformatting them. Keep attribute
keys unchanged. Use an empty string for a string field that is not present and
an empty object when no attributes are present. Do not include markdown or
explanations."""


def is_valid_category_pair(category: str, subcategory: str) -> bool:
    return (
        category in CATEGORY_SUBCATEGORIES
        and subcategory in CATEGORY_SUBCATEGORIES[category]
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", default="inference-net/Schematron-3B")
    parser.add_argument("--num_train_epochs", type=float, default=3.0)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--per_device_train_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument("--max_seq_length", type=int, default=4096)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lora_dropout", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--unsloth_version", default="2026.12.16")
    return parser.parse_args()


def install_unsloth(unsloth_version: str) -> None:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required for this SageMaker training job.")
    if torch.__version__.split("+")[0] != "2.11.0" or torch.version.cuda != "13.0":
        raise RuntimeError(
            "The Unsloth install extra is pinned for PyTorch 2.11.0 / CUDA 13.0; "
            f"found torch={torch.__version__}, CUDA={torch.version.cuda}."
        )

    subprocess.check_call(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-cache-dir",
            f"unsloth[cu130-torch2110]=={unsloth_version}",
            "--extra-index-url",
            "https://download.pytorch.org/whl/cu130",
        ]
    )


def load_jsonl_records(directory: str) -> list[dict[str, Any]]:
    root = Path(directory)
    files = sorted(root.rglob("*.jsonl"))
    if not files:
        raise FileNotFoundError(f"No JSONL data files found in SageMaker channel {root}.")

    records: list[dict[str, Any]] = []
    for path in files:
        with path.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(f"Invalid JSON in {path}:{line_number}: {error}") from error
                validate_record(record, path, line_number)
                records.append(record)

    if not records:
        raise ValueError(f"No records found in SageMaker channel {root}.")
    return records


def validate_record(record: Any, path: Path, line_number: int) -> None:
    if not isinstance(record, dict):
        raise TypeError(f"Expected a JSON object in {path}:{line_number}.")
    if not isinstance(record.get("url"), str) or not isinstance(record.get("content"), str):
        raise TypeError(f"Expected string url/content fields in {path}:{line_number}.")
    target = record.get("target")
    if not isinstance(target, dict) or set(target) != EXPECTED_FIELDS:
        raise ValueError(
            f"Expected target fields {sorted(EXPECTED_FIELDS)} in {path}:{line_number}."
        )
    if any(
        not isinstance(target[field], str)
        for field in (
            "product_name",
            "product_category",
            "product_subcategory",
            "image_url",
            "brand",
        )
    ):
        raise TypeError(f"Expected string target labels in {path}:{line_number}.")
    if not is_valid_category_pair(
        target["product_category"],
        target["product_subcategory"],
    ):
        raise ValueError(
            f"Invalid product category/subcategory pair in {path}:{line_number}: "
            f"{target['product_category']!r} / {target['product_subcategory']!r}."
        )
    if not isinstance(target["attributes"], dict):
        raise TypeError(f"Expected an object-valued attributes target in {path}:{line_number}.")


def build_messages(url: str, content: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Page URL: {url}\n\nCleaned HTML:\n{content}"},
    ]


def render_prompt_ids(
    tokenizer: Any,
    url: str,
    content: str,
    max_prompt_tokens: int,
) -> tuple[list[int], bool]:
    if max_prompt_tokens <= 0:
        raise ValueError("The response leaves no token budget for the prompt.")
    if not getattr(tokenizer, "chat_template", None):
        raise ValueError("The base model tokenizer must define a chat template.")

    prompt_ids = tokenizer.apply_chat_template(
        build_messages(url, content),
        tokenize=True,
        add_generation_prompt=True,
    )
    prompt_ids = list(prompt_ids)
    if len(prompt_ids) <= max_prompt_tokens:
        return prompt_ids, False

    content_ids = tokenizer(content, add_special_tokens=False)["input_ids"]
    low, high = 0, len(content_ids)
    best_prompt: list[int] | None = None

    while low <= high:
        keep_tokens = (low + high) // 2
        shortened_content = tokenizer.decode(
            content_ids[:keep_tokens],
            skip_special_tokens=True,
        )
        candidate = tokenizer.apply_chat_template(
            build_messages(url, shortened_content),
            tokenize=True,
            add_generation_prompt=True,
        )
        candidate = list(candidate)
        if len(candidate) <= max_prompt_tokens:
            best_prompt = candidate
            low = keep_tokens + 1
        else:
            high = keep_tokens - 1

    if best_prompt is None:
        raise ValueError(
            "The fixed system prompt and page URL exceed the configured prompt token budget."
        )
    return best_prompt, True


def encode_training_record(
    record: dict[str, Any],
    tokenizer: Any,
    max_seq_length: int,
) -> tuple[dict[str, list[int]], bool]:
    target_text = json.dumps(
        record["target"],
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )
    response_ids = tokenizer(target_text, add_special_tokens=False)["input_ids"]
    if tokenizer.eos_token_id is None:
        raise ValueError("The model tokenizer must define an EOS token.")
    response_ids = list(response_ids) + [tokenizer.eos_token_id]
    if len(response_ids) >= max_seq_length:
        raise ValueError(
            f"Target for URL {record['url']} is longer than max_seq_length={max_seq_length}."
        )

    prompt_ids, truncated = render_prompt_ids(
        tokenizer,
        record["url"],
        record["content"],
        max_seq_length - len(response_ids),
    )
    input_ids = prompt_ids + response_ids
    labels = ([-100] * len(prompt_ids)) + response_ids
    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": labels,
    }, truncated


def parse_generated_json(text: str) -> tuple[Any | None, bool, bool]:
    def reject_constant(value: str) -> None:
        raise ValueError(f"Non-standard JSON constant: {value}")

    def reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        parsed: dict[str, Any] = {}
        for key, value in pairs:
            if key in parsed:
                raise ValueError(f"Duplicate JSON key: {key}")
            parsed[key] = value
        return parsed

    try:
        parsed = json.loads(
            text,
            object_pairs_hook=reject_duplicate_keys,
            parse_constant=reject_constant,
        )
    except (json.JSONDecodeError, ValueError):
        return None, False, False

    schema_valid = (
        isinstance(parsed, dict)
        and set(parsed) == EXPECTED_FIELDS
        and all(
            isinstance(parsed[field], str)
            for field in (
                "product_name",
                "product_category",
                "product_subcategory",
                "image_url",
                "brand",
            )
        )
        and isinstance(parsed["attributes"], dict)
        and is_valid_category_pair(
            parsed["product_category"],
            parsed["product_subcategory"],
        )
    )
    return parsed, True, schema_valid


def evaluate_test_set(
    model: Any,
    tokenizer: Any,
    records: list[dict[str, Any]],
    torch: Any,
    max_seq_length: int,
    max_new_tokens: int,
    predictions_path: Path,
) -> dict[str, Any]:
    model.eval()
    valid_json = 0
    schema_valid = 0
    exact_counts = {field: 0 for field in sorted(EXPECTED_FIELDS)}
    all_fields_exact = 0
    truncated_prompts = 0
    model_device = next(model.parameters()).device
    predictions_path.parent.mkdir(parents=True, exist_ok=True)

    with predictions_path.open("w", encoding="utf-8") as predictions_file:
        for record in records:
            max_prompt_tokens = max_seq_length - max_new_tokens
            prompt_ids, truncated = render_prompt_ids(
                tokenizer,
                record["url"],
                record["content"],
                max_prompt_tokens,
            )
            truncated_prompts += int(truncated)
            input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=model_device)
            attention_mask = torch.ones_like(input_ids)

            with torch.inference_mode():
                generated = model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    eos_token_id=tokenizer.eos_token_id,
                    pad_token_id=tokenizer.pad_token_id,
                )

            completion = tokenizer.decode(
                generated[0, input_ids.shape[1] :],
                skip_special_tokens=True,
            ).strip()
            parsed, json_valid, has_schema = parse_generated_json(completion)
            valid_json += int(json_valid)
            schema_valid += int(has_schema)

            exact = {}
            for field in exact_counts:
                exact[field] = bool(has_schema and parsed[field] == record["target"][field])
                exact_counts[field] += int(exact[field])
            row_exact = bool(has_schema and all(exact.values()))
            all_fields_exact += int(row_exact)

            predictions_file.write(
                json.dumps(
                    {
                        "url": record["url"],
                        "prediction": completion,
                        "parsed_prediction": parsed,
                        "target": record["target"],
                        "strict_schema_valid": has_schema,
                        "all_fields_exact": row_exact,
                    },
                    ensure_ascii=False,
                    allow_nan=False,
                )
                + "\n"
            )

    count = len(records)
    return {
        "test_examples": count,
        "json_parse_rate": valid_json / count,
        "strict_schema_rate": schema_valid / count,
        "exact_match_product_name": exact_counts["product_name"] / count,
        "exact_match_product_category": exact_counts["product_category"] / count,
        "exact_match_product_subcategory": exact_counts["product_subcategory"] / count,
        "exact_match_image_url": exact_counts["image_url"] / count,
        "exact_match_brand": exact_counts["brand"] / count,
        "exact_match_attributes": exact_counts["attributes"] / count,
        "exact_match_all_fields": all_fields_exact / count,
        "truncated_test_prompts": truncated_prompts,
    }


def log_validation_examples(
    model: Any,
    tokenizer: Any,
    records: list[dict[str, Any]],
    torch: Any,
    max_seq_length: int,
    max_new_tokens: int,
) -> None:
    model.eval()
    sample_count = min(10, len(records))
    model_device = next(model.parameters()).device
    LOGGER.info(
        "Logging generated results for the first %d of %d validation examples.",
        sample_count,
        len(records),
    )

    for index, record in enumerate(records[:sample_count], start=1):
        prompt_ids, truncated = render_prompt_ids(
            tokenizer,
            record["url"],
            record["content"],
            max_seq_length - max_new_tokens,
        )
        input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=model_device)
        attention_mask = torch.ones_like(input_ids)

        with torch.inference_mode():
            generated = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
            )

        completion = tokenizer.decode(
            generated[0, input_ids.shape[1] :],
            skip_special_tokens=True,
        ).strip()
        parsed, json_valid, schema_valid = parse_generated_json(completion)
        field_matches = {
            field: bool(schema_valid and parsed[field] == record["target"][field])
            for field in sorted(EXPECTED_FIELDS)
        }
        LOGGER.info(
            "Validation example %d/%d: %s",
            index,
            len(records),
            json.dumps(
                {
                    "url": record["url"],
                    "prediction": completion,
                    "target": record["target"],
                    "json_parse_valid": json_valid,
                    "strict_schema_valid": schema_valid,
                    "field_exact_matches": field_matches,
                    "prompt_truncated": truncated,
                },
                ensure_ascii=False,
                allow_nan=False,
                separators=(",", ":"),
            ),
        )


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        stream=sys.stdout,
    )
    args = parse_args()
    if args.max_seq_length <= args.max_new_tokens:
        raise ValueError("max_seq_length must be greater than max_new_tokens.")
    if args.num_train_epochs <= 0 or args.learning_rate <= 0 or args.weight_decay < 0:
        raise ValueError(
            "Training epochs and learning rate must be positive; weight decay must be non-negative."
        )
    if (
        args.per_device_train_batch_size < 1
        or args.gradient_accumulation_steps < 1
        or args.lora_r < 1
        or args.lora_alpha < 1
        or args.max_new_tokens < 1
        or not 0 <= args.lora_dropout < 1
    ):
        raise ValueError(
            "Batch, accumulation, LoRA, and generation settings are outside their valid ranges."
        )
    install_unsloth(args.unsloth_version)

    import torch
    from transformers import Trainer, TrainingArguments, set_seed
    from unsloth import FastLanguageModel

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable inside the SageMaker training container.")
    set_seed(args.seed)

    train_records = load_jsonl_records(os.environ.get("SM_CHANNEL_TRAIN", "/opt/ml/input/data/train"))
    validation_records = load_jsonl_records(
        os.environ.get("SM_CHANNEL_VALIDATION", "/opt/ml/input/data/validation")
    )
    test_records = load_jsonl_records(os.environ.get("SM_CHANNEL_TEST", "/opt/ml/input/data/test"))
    LOGGER.info(
        "Loaded %d train, %d validation, and %d test examples.",
        len(train_records),
        len(validation_records),
        len(test_records),
    )

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model_id,
        max_seq_length=args.max_seq_length,
        dtype=dtype,
        load_in_4bit=True,
    )
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token is None:
            raise ValueError("The model tokenizer has neither a pad token nor an EOS token.")
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = FastLanguageModel.get_peft_model(
        model,
        r=args.lora_r,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=args.seed,
        use_rslora=False,
        loftq_config=None,
    )
    model.config.use_cache = False

    train_data = []
    validation_data = []
    train_truncated = 0
    validation_truncated = 0
    for record in train_records:
        encoded, was_truncated = encode_training_record(record, tokenizer, args.max_seq_length)
        train_data.append(encoded)
        train_truncated += int(was_truncated)
    for record in validation_records:
        encoded, was_truncated = encode_training_record(record, tokenizer, args.max_seq_length)
        validation_data.append(encoded)
        validation_truncated += int(was_truncated)
    LOGGER.info(
        "Prompt truncation: train=%d/%d, validation=%d/%d.",
        train_truncated,
        len(train_records),
        validation_truncated,
        len(validation_records),
    )

    class CausalDataCollator:
        def __call__(self, features: list[dict[str, list[int]]]) -> dict[str, Any]:
            max_length = max(len(feature["input_ids"]) for feature in features)
            batch_size = len(features)
            input_ids = torch.full(
                (batch_size, max_length),
                tokenizer.pad_token_id,
                dtype=torch.long,
            )
            attention_mask = torch.zeros((batch_size, max_length), dtype=torch.long)
            labels = torch.full((batch_size, max_length), -100, dtype=torch.long)

            for row, feature in enumerate(features):
                length = len(feature["input_ids"])
                input_ids[row, :length] = torch.tensor(feature["input_ids"], dtype=torch.long)
                attention_mask[row, :length] = 1
                labels[row, :length] = torch.tensor(feature["labels"], dtype=torch.long)
            return {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "labels": labels,
            }

    use_bf16 = torch.cuda.is_bf16_supported()
    training_args = TrainingArguments(
        output_dir="/opt/ml/checkpoints",
        num_train_epochs=args.num_train_epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        logging_strategy="steps",
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to="none",
        bf16=use_bf16,
        fp16=not use_bf16,
        dataloader_num_workers=0,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_data,
        eval_dataset=validation_data,
        data_collator=CausalDataCollator(),
    )
    trainer.train()
    validation_metrics = trainer.evaluate()

    model_dir = Path(os.environ.get("SM_MODEL_DIR", "/opt/ml/model"))
    model_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(model_dir)
    tokenizer.save_pretrained(model_dir)
    with (model_dir / "deployment_config.json").open("w", encoding="utf-8") as file:
        json.dump(
            {
                "base_model_id": args.model_id,
                "adapter_type": "Unsloth QLoRA",
                "training_quantization": "4-bit",
                "output_schema": OUTPUT_SCHEMA,
            },
            file,
            ensure_ascii=False,
            indent=2,
        )

    FastLanguageModel.for_inference(model)
    log_validation_examples(
        model=model,
        tokenizer=tokenizer,
        records=validation_records,
        torch=torch,
        max_seq_length=args.max_seq_length,
        max_new_tokens=args.max_new_tokens,
    )
    output_data_dir = Path("/opt/ml/output/data")
    test_metrics = evaluate_test_set(
        model=model,
        tokenizer=tokenizer,
        records=test_records,
        torch=torch,
        max_seq_length=args.max_seq_length,
        max_new_tokens=args.max_new_tokens,
        predictions_path=output_data_dir / "test_predictions.jsonl",
    )

    metrics = {
        "validation": {
            key: float(value) if isinstance(value, (int, float)) else str(value)
            for key, value in validation_metrics.items()
        },
        "test": test_metrics,
        "prompt_truncation": {
            "train": train_truncated,
            "validation": validation_truncated,
        },
    }
    metrics_json = json.dumps(metrics, ensure_ascii=False, indent=2, allow_nan=False)
    output_data_dir.mkdir(parents=True, exist_ok=True)
    (output_data_dir / "test_metrics.json").write_text(metrics_json, encoding="utf-8")
    (model_dir / "test_metrics.json").write_text(metrics_json, encoding="utf-8")

    print(f"eval_loss={float(validation_metrics['eval_loss'])}")
    for name, value in test_metrics.items():
        if isinstance(value, (int, float)):
            print(f"{name}={value}")
    LOGGER.info("Adapter and tokenizer saved to %s.", model_dir)
    LOGGER.info("Test metrics saved to %s and %s.", output_data_dir / "test_metrics.json", model_dir / "test_metrics.json")


if __name__ == "__main__":
    main()
