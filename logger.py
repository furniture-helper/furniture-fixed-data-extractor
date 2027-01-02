import hashlib
import json
import logging
import os
import sys
from datetime import datetime, timezone
from typing import TypeAlias, TypeGuard


LogContextValue: TypeAlias = str | int | float | bool | None
LogContext: TypeAlias = dict[str, LogContextValue]


_LOG_LEVELS: dict[str, int] = {
    "DEBUG": logging.DEBUG,
    "INFO": logging.INFO,
    "WARNING": logging.WARNING,
    "WARN": logging.WARNING,
    "ERROR": logging.ERROR,
    "CRITICAL": logging.CRITICAL,
    "FATAL": logging.CRITICAL,
}


def _configured_log_level() -> int:
    level_name = os.environ.get("LOG_LEVEL", "INFO").strip().upper()
    try:
        return _LOG_LEVELS[level_name]
    except KeyError as error:
        allowed_levels = ", ".join(_LOG_LEVELS)
        raise ValueError(f"LOG_LEVEL must be one of: {allowed_levels}") from error


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        entry: dict[str, object] = {
            "timestamp": (
                datetime.fromtimestamp(record.created, timezone.utc)
                .isoformat(timespec="milliseconds")
                .replace("+00:00", "Z")
            ),
            "level": record.levelname.lower(),
            "message": record.getMessage(),
        }
        event = getattr(record, "event", None)
        if isinstance(event, str):
            entry["event"] = event
        context = getattr(record, "context", None)
        if _is_log_context(context):
            entry["context"] = context
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(entry)


def page_id(url: str) -> str:
    """Return a stable opaque identifier for a page URL."""
    return hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]


def _is_log_context(value: object) -> TypeGuard[LogContext]:
    return isinstance(value, dict) and all(
        isinstance(key, str)
        and (field is None or type(field) in (str, int, float, bool))
        for key, field in value.items()
    )


logger = logging.getLogger("product_data_extractor")
logger.setLevel(_configured_log_level())
logger.propagate = False

if not any(getattr(handler, "_product_data_json", False) for handler in logger.handlers):
    json_handler = logging.StreamHandler(sys.stdout)
    json_handler.setFormatter(JsonFormatter())
    setattr(json_handler, "_product_data_json", True)
    logger.addHandler(json_handler)
