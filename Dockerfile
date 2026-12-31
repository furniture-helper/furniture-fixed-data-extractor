# syntax=docker/dockerfile:1.7

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

WORKDIR /app

RUN apt-get update \
    && apt-get install --no-install-recommends -y ca-certificates libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN python -m pip install --no-cache-dir \
        --index-url https://download.pytorch.org/whl/cu124 \
        "torch==2.6.0" \
    && python -m pip install --no-cache-dir -r requirements.txt \
    && python -c "import torch; assert torch.version.cuda is not None, 'CUDA-enabled PyTorch is required'; print(f'PyTorch {torch.__version__} with CUDA {torch.version.cuda}')"

COPY categories.schema.json database.py inference.py logger.py main.py s3_storage.py ./

ARG MODEL_S3_PATH
ARG AWS_REGION
ARG AWS_PROFILE

RUN --mount=type=secret,id=aws_credentials,target=/run/secrets/aws_credentials,required=false \
    --mount=type=secret,id=aws_config,target=/run/secrets/aws_config,required=false \
    --mount=type=secret,id=aws_access_key_id,target=/run/secrets/aws_access_key_id,required=false \
    --mount=type=secret,id=aws_secret_access_key,target=/run/secrets/aws_secret_access_key,required=false \
    --mount=type=secret,id=aws_session_token,target=/run/secrets/aws_session_token,required=false \
    --mount=type=secret,id=hf_token,target=/run/secrets/hf_token,required=false \
    MODEL_S3_PATH="${MODEL_S3_PATH}" \
    AWS_REGION="${AWS_REGION}" \
    BUILD_AWS_PROFILE="${AWS_PROFILE}" \
    AWS_SHARED_CREDENTIALS_FILE=/run/secrets/aws_credentials \
    AWS_CONFIG_FILE=/run/secrets/aws_config \
    HF_HOME=/tmp/huggingface \
    python - <<'PY'
import os
import shutil
from pathlib import Path

import boto3

from inference import (
    MODEL_CACHE_DIR,
    _adapter_is_present,
    _base_model_is_present,
    _ensure_adapter,
    _ensure_base_model,
)

model_s3_path = os.environ.get("MODEL_S3_PATH")
if not model_s3_path:
    raise SystemExit("Pass --build-arg MODEL_S3_PATH=s3://bucket/key")

for secret_name, environment_name in (
    ("aws_access_key_id", "AWS_ACCESS_KEY_ID"),
    ("aws_secret_access_key", "AWS_SECRET_ACCESS_KEY"),
    ("aws_session_token", "AWS_SESSION_TOKEN"),
    ("hf_token", "HF_TOKEN"),
):
    secret_path = Path("/run/secrets") / secret_name
    if secret_path.is_file():
        secret_value = secret_path.read_text(encoding="utf-8").strip()
        if secret_value:
            os.environ[environment_name] = secret_value

profile = os.environ.get("BUILD_AWS_PROFILE")
if profile:
    os.environ["AWS_PROFILE"] = profile
else:
    os.environ.pop("AWS_PROFILE", None)

region = os.environ.get("AWS_REGION")
if region and not os.environ.get("AWS_DEFAULT_REGION"):
    os.environ["AWS_DEFAULT_REGION"] = region

cache_dir = MODEL_CACHE_DIR
cache_dir.mkdir(parents=True, exist_ok=True)
adapter_path = _ensure_adapter(
    model_s3_path,
    s3_client=boto3.client("s3"),
    cache_dir=cache_dir,
)
base_model_path = _ensure_base_model(cache_dir)
(cache_dir / "adapter.tar.gz").unlink(missing_ok=True)

if not _adapter_is_present(adapter_path):
    raise SystemExit("The downloaded LoRA adapter is incomplete")
if not _base_model_is_present(base_model_path):
    raise SystemExit("The downloaded base model is incomplete")

shutil.rmtree(Path(os.environ["HF_HOME"]), ignore_errors=True)
PY

CMD ["python", "main.py"]
