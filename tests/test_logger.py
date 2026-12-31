import json
import logging
import os
import sys
import unittest
from unittest.mock import patch

from logger import JsonFormatter, _configured_log_level, logger


class JsonFormatterTests(unittest.TestCase):
    def test_log_level_defaults_to_info(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(_configured_log_level(), logging.INFO)

    def test_log_level_reads_environment_case_insensitively(self) -> None:
        with patch.dict(os.environ, {"LOG_LEVEL": "debug"}):
            self.assertEqual(_configured_log_level(), logging.DEBUG)

    def test_invalid_log_level_is_rejected(self) -> None:
        with patch.dict(os.environ, {"LOG_LEVEL": "verbose"}):
            with self.assertRaisesRegex(ValueError, "LOG_LEVEL"):
                _configured_log_level()

    def test_formats_log_record_as_json_with_utc_timestamp(self) -> None:
        record = logging.LogRecord(
            name="test",
            level=logging.WARNING,
            pathname=__file__,
            lineno=1,
            msg="A warning",
            args=(),
            exc_info=None,
        )

        entry = json.loads(JsonFormatter().format(record))

        self.assertEqual(entry["level"], "warning")
        self.assertEqual(entry["message"], "A warning")
        self.assertTrue(entry["timestamp"].endswith("Z"))

    def test_logger_is_a_configured_singleton(self) -> None:
        self.assertIs(logger, logging.getLogger("product_data_extractor"))
        self.assertFalse(logger.propagate)
        self.assertEqual(logger.getEffectiveLevel(), _configured_log_level())
        self.assertTrue(
            any(
                isinstance(handler.formatter, JsonFormatter)
                and handler.stream is sys.stdout
                for handler in logger.handlers
            )
        )


if __name__ == "__main__":
    unittest.main()
