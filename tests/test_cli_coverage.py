"""Tests for CLI module coverage."""
import json
import tempfile
import unittest
from pathlib import Path


class CLIFunctionTests(unittest.TestCase):
    """Test CLI helper functions."""

    def test_parse_candidate_valid(self):
        from tepid_h1.cli import _parse_candidate

        vocab_size, path = _parse_candidate("64000=/path/to/vocab.json")
        self.assertEqual(vocab_size, 64000)
        self.assertEqual(path, Path("/path/to/vocab.json"))

    def test_parse_candidate_no_separator(self):
        from tepid_h1.cli import _parse_candidate

        with self.assertRaisesRegex(ValueError, "VOCAB_SIZE"):
            _parse_candidate("invalid")

    def test_parse_candidate_invalid_vocab_size(self):
        from tepid_h1.cli import _parse_candidate

        with self.assertRaisesRegex(ValueError, "vocab size"):
            _parse_candidate("abc=/path/to/vocab.json")

    def test_write_payload_no_report(self):
        # Should print without error
        import io
        import sys

        from tepid_h1.cli import _write_payload
        old_stdout = sys.stdout
        sys.stdout = io.StringIO()
        try:
            _write_payload({"test": 1}, None)
            output = sys.stdout.getvalue()
            self.assertIn("test", output)
        finally:
            sys.stdout = old_stdout

    def test_write_payload_with_report(self):
        from tepid_h1.cli import _write_payload

        with tempfile.TemporaryDirectory() as tmpdir:
            report_path = Path(tmpdir) / "report.json"
            _write_payload({"test": 1}, report_path)
            self.assertTrue(report_path.exists())
            content = json.loads(report_path.read_text())
            self.assertEqual(content["test"], 1)


class CLIMainTests(unittest.TestCase):
    """Test CLI main command routing."""

    def test_plan_command(self):
        from tepid_h1.cli import main

        with tempfile.NamedTemporaryFile(suffix='.json', delete=False) as f:
            f.write(b'{}')

        import sys
        old_argv = sys.argv
        try:
            sys.argv = ["tepid-h1", "plan"]
            result = main()
            self.assertEqual(result, 0)
        finally:
            sys.argv = old_argv

    def test_baseline_report_command(self):
        import sys

        from tepid_h1.cli import main
        old_argv = sys.argv
        try:
            sys.argv = ["tepid-h1", "baseline-report", "--variant", "smoke"]
            result = main()
            self.assertEqual(result, 0)
        finally:
            sys.argv = old_argv

    def test_baseline_report_prototype(self):
        import sys

        from tepid_h1.cli import main
        old_argv = sys.argv
        try:
            sys.argv = ["tepid-h1", "baseline-report", "--variant", "prototype"]
            result = main()
            self.assertEqual(result, 0)
        finally:
            sys.argv = old_argv

    def test_delta_validate_command(self):
        import sys

        from tepid_h1.cli import main
        old_argv = sys.argv
        try:
            sys.argv = ["tepid-h1", "delta-validate", "--sequence-length", "4", "--iterations", "1"]
            result = main()
            self.assertEqual(result, 0)
        finally:
            sys.argv = old_argv

    def test_delta_validate_skip_gradients(self):
        import sys

        from tepid_h1.cli import main
        old_argv = sys.argv
        try:
            sys.argv = ["tepid-h1", "delta-validate", "--skip-gradients", "--iterations", "1"]
            result = main()
            self.assertEqual(result, 0)
        finally:
            sys.argv = old_argv

    def test_train_smoke_validation_steps(self):
        import sys

        from tepid_h1.cli import main
        old_argv = sys.argv
        try:
            # Invalid steps should raise
            sys.argv = ["tepid-h1", "train-smoke", "--steps", "0"]
            with self.assertRaisesRegex(ValueError, "steps"):
                main()
        finally:
            sys.argv = old_argv

    def test_train_smoke_sequence_length_validation(self):
        import sys

        from tepid_h1.cli import main
        old_argv = sys.argv
        try:
            sys.argv = ["tepid-h1", "train-smoke", "--sequence-length", "1"]
            with self.assertRaisesRegex(ValueError, "sequence-length"):
                main()
        finally:
            sys.argv = old_argv

    def test_train_smoke_learning_rate_validation(self):
        import sys

        from tepid_h1.cli import main
        old_argv = sys.argv
        try:
            sys.argv = ["tepid-h1", "train-smoke", "--learning-rate", "0"]
            with self.assertRaisesRegex(ValueError, "learning-rate"):
                main()
        finally:
            sys.argv = old_argv

    def test_train_smoke_resume_requires_checkpoint(self):
        import sys

        from tepid_h1.cli import main
        old_argv = sys.argv
        try:
            sys.argv = ["tepid-h1", "train-smoke", "--resume"]
            with self.assertRaisesRegex(ValueError, "checkpoint"):
                main()
        finally:
            sys.argv = old_argv

    def test_train_smoke_corpus_requires_inventory(self):
        import sys

        from tepid_h1.cli import main
        old_argv = sys.argv
        try:
            with tempfile.NamedTemporaryFile(suffix='.jsonl', delete=False) as f:
                corpus_path = f.name
            sys.argv = ["tepid-h1", "train-smoke", "--corpus", corpus_path]
            with self.assertRaisesRegex(ValueError, "inventory"):
                main()
        finally:
            sys.argv = old_argv

    def test_moe_balance_report_command(self):
        import sys

        from tepid_h1.cli import main
        old_argv = sys.argv
        try:
            sys.argv = ["tepid-h1", "moe-balance-report", "--steps", "1"]
            result = main()
            self.assertEqual(result, 0)
        finally:
            sys.argv = old_argv

    def test_compare_smoke_command(self):
        import sys

        from tepid_h1.cli import main
        old_argv = sys.argv
        try:
            sys.argv = ["tepid-h1", "compare-smoke", "--steps", "1"]
            result = main()
            self.assertEqual(result, 0)
        finally:
            sys.argv = old_argv


class RetrievalCommandTests(unittest.TestCase):
    """Test retrieval-related CLI commands."""

    def test_retrieval_generate_command(self):
        import sys

        from tepid_h1.cli import main
        old_argv = sys.argv
        try:
            with tempfile.NamedTemporaryFile(suffix='.jsonl', delete=False) as prompts:
                prompts.write(b'{"text": "hello world"}\n')
                prompts_path = prompts.name
            with tempfile.NamedTemporaryFile(suffix='.jsonl', delete=False) as answers:
                answers_path = answers.name

            sys.argv = ["tepid-h1", "retrieval-generate", "--prompts", prompts_path,
                       "--answers", answers_path, "--length", "64", "--length", "128"]
            result = main()
            self.assertEqual(result, 0)
        finally:
            sys.argv = old_argv

    def test_retrieval_score_command(self):
        import sys

        from tepid_h1.cli import main
        from tepid_h1.evaluation import generate_retrieval_suite, write_retrieval_suite
        old_argv = sys.argv
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                cases = generate_retrieval_suite(lengths=(64,), positions=(0.5,), seed=42)
                prompts_path = Path(tmpdir) / "prompts.jsonl"
                answers_path = Path(tmpdir) / "answers.jsonl"
                predictions_path = Path(tmpdir) / "predictions.jsonl"

                write_retrieval_suite(cases, prompts_path=prompts_path, answers_path=answers_path)

                # Create predictions file (oracle)
                import json as json_mod
                with open(predictions_path, 'w') as f:
                    f.writelines(json_mod.dumps({
                            "case_id": case.case_id,
                            "answer": case.expected_answer,
                        }) + '\n' for case in cases)

                sys.argv = ["tepid-h1", "retrieval-score",
                          "--answers", str(answers_path),
                          "--predictions", str(predictions_path)]
                result = main()
                self.assertEqual(result, 0)
        finally:
            sys.argv = old_argv


if __name__ == "__main__":
    unittest.main()
