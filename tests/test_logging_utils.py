"""Tests for logging utilities module."""
import logging
import tempfile
import unittest
from pathlib import Path


class LoggingUtilsTests(unittest.TestCase):
    def test_setup_logging_returns_logger(self):
        from tepid_h1.logging_utils import setup_logging
        logger = setup_logging(level="DEBUG")
        self.assertIsInstance(logger, logging.Logger)
        self.assertEqual(logger.name, "tepid_h1")

    def test_setup_logging_with_json_format(self):
        from tepid_h1.logging_utils import setup_logging
        logger = setup_logging(json_format=True)
        self.assertIsInstance(logger, logging.Logger)

    def test_setup_logging_with_file(self):
        from tepid_h1.logging_utils import setup_logging
        log_path = Path(tempfile.mktemp(suffix=".log"))
        try:
            logger = setup_logging(log_file=log_path)
            self.assertIsInstance(logger, logging.Logger)
            self.assertTrue(log_path.exists())
        finally:
            import time
            time.sleep(0.5)  # Let go of file handle
            if log_path.exists():
                try:
                    log_path.unlink()
                except PermissionError:
                    pass

    def test_log_training_step(self):
        from tepid_h1.logging_utils import log_training_step, setup_logging
        logger = setup_logging()
        # Should not raise
        log_training_step(logger, step=1, loss=1.0, gradient_norm=0.5, learning_rate=1e-3)


class TextFormatterTests(unittest.TestCase):
    def test_format_output(self):
        from tepid_h1.logging_utils import _TextFormatter
        formatter = _TextFormatter()
        record = logging.LogRecord(
            name="test", level=logging.INFO, pathname="", lineno=0,
            msg="Test message", args=(), exc_info=None,
        )
        output = formatter.format(record)
        self.assertIn("Test message", output)
        self.assertIn("INFO", output)


class JsonFormatterTests(unittest.TestCase):
    def test_format_output(self):
        from tepid_h1.logging_utils import _JsonFormatter
        formatter = _JsonFormatter()
        record = logging.LogRecord(
            name="test", level=logging.INFO, pathname="", lineno=0,
            msg="Test message", args=(), exc_info=None,
        )
        output = formatter.format(record)
        self.assertIn("Test message", output)
        self.assertIn("INFO", output)


if __name__ == "__main__":
    unittest.main()