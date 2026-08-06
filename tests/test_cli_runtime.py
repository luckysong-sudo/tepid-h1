"""Extended tests for CLI module - coverage improvement."""
import json
import sys
import tempfile
import unittest
from io import StringIO
from pathlib import Path
from unittest.mock import patch


class CLIRuntimePathTests(unittest.TestCase):
    """Test CLI helper functions."""

    def test_main_plan_command_prototype(self):
        """Test plan command with prototype variant."""
        from tepid_h1.cli import main

        with patch.object(sys, "argv", ["tepid-h1", "plan", "--variant", "prototype"]), \
             patch("sys.stdout", new=StringIO()) as mock_stdout:
            result = main()
            self.assertEqual(result, 0)
            output = mock_stdout.getvalue()
            plan = json.loads(output)
            self.assertIn("layers", plan)
            self.assertIn("config", plan)

    def test_main_plan_command_reference(self):
        """Test plan command with reference variant."""
        from tepid_h1.cli import main

        with patch.object(sys, "argv", ["tepid-h1", "plan", "--variant", "reference"]), \
             patch("sys.stdout", new=StringIO()) as mock_stdout:
            result = main()
            self.assertEqual(result, 0)
            output = mock_stdout.getvalue()
            plan = json.loads(output)
            self.assertIn("layers", plan)

    def test_main_version_flag(self):
        """Test --version flag."""
        from tepid_h1.cli import build_parser

        parser = build_parser()
        with self.assertRaises(SystemExit):
            parser.parse_args(["--version"])

    def test_parse_candidate_edge_cases(self):
        """Test _parse_candidate with edge cases."""
        from tepid_h1.cli import _parse_candidate

        # Valid cases
        size, path = _parse_candidate("16000=/path/to/vocab.json")
        self.assertEqual(size, 16000)
        self.assertEqual(path, Path("/path/to/vocab.json"))

        # Invalid format (no separator)
        with self.assertRaisesRegex(ValueError, "VOCAB_SIZE"):
            _parse_candidate("invalid")

        # Invalid vocab size
        with self.assertRaisesRegex(ValueError, "invalid candidate"):
            _parse_candidate("abc=/path/to/vocab.json")

    def test_load_tokenizer_import_error(self):
        """Test _load_tokenizer raises on import error."""
        from tepid_h1.cli import _load_tokenizer

        with patch.dict('sys.modules', {'tokenizers': None}), \
             self.assertRaisesRegex(RuntimeError, "tokenizer-benchmark"):
            _load_tokenizer(Path("/fake/path.json"))

    def test_write_payload_creates_nested_dirs(self):
        """Test _write_payload creates nested directories."""
        from tepid_h1.cli import _write_payload

        with tempfile.TemporaryDirectory() as tmpdir:
            report_path = Path(tmpdir) / "a" / "b" / "c" / "report.json"
            _write_payload({"test": 1}, report_path)
            self.assertTrue(report_path.exists())
            content = json.loads(report_path.read_text())
            self.assertEqual(content["test"], 1)

    def test_write_payload_no_report(self):
        """Test _write_payload with None report."""
        from tepid_h1.cli import _write_payload
        import io

        old_stdout = sys.stdout
        sys.stdout = io.StringIO()
        try:
            _write_payload({"version": 1}, None)
            output = sys.stdout.getvalue()
            data = json.loads(output)
            self.assertEqual(data["version"], 1)
        finally:
            sys.stdout = old_stdout


class CLIValidationTests(unittest.TestCase):
    """Test CLI validation via main() function."""

    def test_main_train_smoke_invalid_steps(self):
        """Test train-smoke with invalid steps via main()."""
        from tepid_h1.cli import main

        with patch.object(sys, "argv", ["tepid-h1", "train-smoke", "--steps", "0",
                                         "--batch-size", "1", "--sequence-length", "8",
                                         "--learning-rate", "0.001"]):
            with self.assertRaisesRegex(ValueError, "positive"):
                main()

    def test_main_train_smoke_invalid_batch_size(self):
        """Test train-smoke with invalid batch size."""
        from tepid_h1.cli import main

        with patch.object(sys, "argv", ["tepid-h1", "train-smoke", "--steps", "1",
                                         "--batch-size", "0", "--sequence-length", "8",
                                         "--learning-rate", "0.001"]):
            with self.assertRaisesRegex(ValueError, "positive"):
                main()

    def test_main_train_smoke_invalid_sequence_length(self):
        """Test train-smoke with invalid sequence length."""
        from tepid_h1.cli import main

        with patch.object(sys, "argv", ["tepid-h1", "train-smoke", "--steps", "1",
                                         "--batch-size", "1", "--sequence-length", "1",
                                         "--learning-rate", "0.001"]):
            with self.assertRaisesRegex(ValueError, "between"):
                main()

    def test_main_train_smoke_invalid_learning_rate(self):
        """Test train-smoke with invalid learning rate."""
        from tepid_h1.cli import main

        with patch.object(sys, "argv", ["tepid-h1", "train-smoke", "--steps", "1",
                                         "--batch-size", "1", "--sequence-length", "8",
                                         "--learning-rate", "0"]):
            with self.assertRaisesRegex(ValueError, "positive"):
                main()

    def test_main_train_smoke_invalid_weight_decay(self):
        """Test train-smoke with invalid weight decay."""
        from tepid_h1.cli import main

        with patch.object(sys, "argv", ["tepid-h1", "train-smoke", "--steps", "1",
                                         "--batch-size", "1", "--sequence-length", "8",
                                         "--learning-rate", "0.001", "--weight-decay", "-0.1"]):
            with self.assertRaisesRegex(ValueError, "non-negative"):
                main()

    def test_main_train_smoke_invalid_adam_beta1(self):
        """Test train-smoke with invalid adam_beta1."""
        from tepid_h1.cli import main

        with patch.object(sys, "argv", ["tepid-h1", "train-smoke", "--steps", "1",
                                         "--batch-size", "1", "--sequence-length", "8",
                                         "--learning-rate", "0.001", "--adam-beta1", "1.5"]):
            with self.assertRaisesRegex(ValueError, "Adam"):
                main()

    def test_main_train_smoke_invalid_adam_beta2(self):
        """Test train-smoke with invalid adam_beta2."""
        from tepid_h1.cli import main

        with patch.object(sys, "argv", ["tepid-h1", "train-smoke", "--steps", "1",
                                         "--batch-size", "1", "--sequence-length", "8",
                                         "--learning-rate", "0.001", "--adam-beta2", "-0.1"]):
            with self.assertRaisesRegex(ValueError, "Adam"):
                main()
