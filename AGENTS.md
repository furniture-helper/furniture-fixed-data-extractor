# Project guidance

## Purpose and scope

This project processes minimized product-page HTML from S3, extracts structured product data with a fine-tuned `inference-net/Schematron-3B` model served by vLLM with BitsAndBytes 4-bit quantization, and writes the results to PostgreSQL. The project deliverable is a Docker image suitable for later use with AWS Batch. Deploying or configuring AWS Batch is out of scope.

Use `prompt.md` as the detailed source of requirements. Do not assume a language, framework, inference runtime, batch size, or deployment configuration that the requirements do not specify.

## Input selection and source data

- The authoritative classification table name is `public.page_classifications`.
- Process URLs that have a row in `page_classifications` and `minimized_pages`, are active (`pages.is_active = true`), have a `pages.s3_key` other than `NOT_CRAWLED` or `REDIRECT`, were crawled in the last 14 days (`pages.last_crawled_at`), and do not yet have a row in `products_fixed_data`.
- Read the HTML object's S3 key from `minimized_pages.s3_key`, and the object from `MINIMIZED_HTML_BUCKET_NAME`. Do not substitute `page_classifications.s3_key`.
- Only process pages with `page_classifications.type = 'product'`; the model was trained on product pages only.

## Database

Connect to AWS RDS PostgreSQL using RDS IAM database authentication. Read connection settings from:

- `PG_HOST`
- `PG_PORT`
- `PG_DATABASE`
- `PG_SCHEMA`
- `RDS_IAM_USER`

IAM authentication tokens expire after 15 minutes. Ensure the connection pool refreshes or replaces connections using a current token so processing can continue after token expiration.

Use the configured schema and preserve the provided table contracts:

- `page_classifications`: `url` primary key, `s3_key`, `type`, and classification timestamps.
- `minimized_pages`: `url` primary key, `s3_key`, and minimization timestamps.
- `products_fixed_data`: `url` primary key; nullable product fields `name`, `image_url`, `category`, `brand`, and JSONB `attributes`; plus `last_inferred_at`, `created_at`, and `updated_at`.

The database schema shown in `prompt.md` is under `public`; `PG_SCHEMA` supplies the configured schema at runtime. Keep SQL parameterized and preserve database defaults where fields are not part of the extraction result.

## Model and extraction behavior

- Download the model archive from the S3 location in `MODEL_S3_PATH`. The archive contains a LoRA adapter, not a standalone model.
- Load the adapter together with the base model `inference-net/Schematron-3B`; the adapter must target this base model.
- Run `vllm serve` with BitsAndBytes 4-bit quantization and prefix caching enabled.
- Keep the identical system prompt and JSON schema before each page's HTML so vLLM can reuse the common prompt prefix.
- Extract the product fields represented by `products_fixed_data`. Missing values must be `NULL` (including absent `attributes`); do not fabricate product data.
- Persist one output row per selected URL. If inference produces no usable result or page-level extraction fails (rejected request, missing or undecodable S3 object), still insert the row with the product fields set to `NULL` and `last_inferred_at` set to the current timestamp.
- On server or infrastructure failures, abort the run without writing rows for the affected pages so they are retried later. Pages are fed to inference continuously (never wait for a chunk to drain), and completed results are saved in chunks.
- The prompt, truncation and output validation must match training: import them from `train_product_extraction_unsloth_qlora.py`, an unmodified copy from `furniture-ir-model` kept beside `categories.schema.json`. Never rewrite the prompt; re-copy both files after retraining.
- Render token IDs with the adapter artifact's tokenizer and send those IDs to vLLM. Use an 8192-token context: 7680 prompt plus 512 new tokens, temperature 0.
- Reject output that is not schema valid (NULL product fields); do not repair it.
- The guided decoding schema pairs each category only with its own subcategories. Rejected pages are retried once, guided, with a repetition penalty and the same token limit; the retry is also rejected if its name or image URL is not on the page.
- Truncate HTML from the end when it does not fit, and constrain output with the JSON schema.
- Avoid processing URLs already present in `products_fixed_data`; its primary key is `url`.

## Container

Provide a `Dockerfile` that builds an image containing the dependencies and runtime required for inference and database/S3 access. The image is intended for AWS Batch, but deployment resources and configuration are not part of this project.

## Changes and verification

Keep changes aligned with the requirements in `prompt.md`. When adding or changing extraction behavior, verify input selection, use of the minimized-page S3 key, IAM token refresh, loading the LoRA adapter with the base model, and persistence of both successful and empty/failed extraction results. Do not include real credentials or tokens in source, logs, or tests.

## Python typing

Add precise type annotations to functions, methods, and structured values. Prefer concrete types, `TypedDict`, protocols, and explicit recursive JSON types over `Any` or other broad generic annotations.
