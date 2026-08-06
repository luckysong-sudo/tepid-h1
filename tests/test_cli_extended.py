"""Extended tests for CLI module."""
import json
import tempfile
import unittest
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent


class CLIFunctionTests(unittest.TestCase):
    """Test CLI helper functions."""

    def test_load_tokenizer_not_installed(self):
        def test_load_tokenizer_not_installed(self):
            """Test _load_tokenizer raises when tokenizers not installed."""
            from unittest.mock import patch

            from tepid_h1.cli import _load_tokenizer

            with patch.dict('sys.modules', {'tokenizers': None}), self.assertRaisesRegex(RuntimeError, "tokenizer-benchmark"):
                _load_tokenizer(Path("/fake/path.json"))

    def test_parse_candidate_various_sizes(self):
        """Test _parse_candidate with various vocab sizes."""
        from tepid_h1.cli import _parse_candidate

        for vocab_size in [16000, 32000, 64000, 80000, 96000]:
            size, path = _parse_candidate(f"{vocab_size}=/path/to/vocab.json")
            self.assertEqual(size, vocab_size)
            self.assertEqual(path, Path("/path/to/vocab.json"))

    def test_write_payload_prints_json(self):
        """Test _write_payload outputs valid JSON."""
        import io
        import sys

        from tepid_h1.cli import _write_payload

        old_stdout = sys.stdout
        sys.stdout = io.StringIO()
        try:
            _write_payload({"test": 1, "nested": {"a": 2}}, None)
            output = sys.stdout.getvalue()
            data = json.loads(output)
            self.assertEqual(data["test"], 1)
            self.assertEqual(data["nested"]["a"], 2)
        finally:
            sys.stdout = old_stdout

    def test_write_payload_creates_report_file(self):
        """Test _write_payload creates report file."""
        from tepid_h1.cli import _write_payload

        with tempfile.TemporaryDirectory() as tmpdir:
            report_path = Path(tmpdir) / "subdir" / "report.json"
            _write_payload({"version": 1}, report_path)
            self.assertTrue(report_path.exists())
            content = json.loads(report_path.read_text())
            self.assertEqual(content["version"], 1)

    def test_write_payload_nested_directories(self):
        """Test _write_payload creates nested directories."""
        from tepid_h1.cli import _write_payload

        with tempfile.TemporaryDirectory() as tmpdir:
            report_path = Path(tmpdir) / "a" / "b" / "c" / "report.json"
            _write_payload({"x": 1}, report_path)
            self.assertTrue(report_path.exists())


class CLIMainExtendedTests(unittest.TestCase):
    """Extended tests for CLI main function."""

    def test_plan_reference_variant(self):
        """Test plan command with reference variant."""
        import sys
        from io import StringIO
        from unittest.mock import patch

        from tepid_h1.cli import main

        with patch.object(sys, "argv", ["tepid-h1", "plan", "--variant", "reference"]), patch(
            "sys.stdout", new=StringIO()
        ) as mock_stdout:
            result = main()
            self.assertEqual(result, 0)
            output = mock_stdout.getvalue()
            plan = json.loads(output)
            self.assertIn("layers", plan)

    def test_baseline_report_reference(self):
        """Test baseline-report command with reference variant."""
        import sys
        from io import StringIO
        from unittest.mock import patch

        from tepid_h1.cli import main

        with patch.object(sys, "argv", ["tepid-h1", "baseline-report", "--variant", "reference"]), patch(
            "sys.stdout", new=StringIO()
        ) as mock_stdout:
            result = main()
            self.assertEqual(result, 0)
            output = mock_stdout.getvalue()
            self.assertIn("baseline", output)

    def test_train_smoke_negative_weight_decay(self):
        """Test train-smoke rejects negative weight decay."""
        import sys

        from tepid_h1.cli import main

        old_argv = sys.argv
        try:
            sys.argv = ["tepid-h1", "train-smoke", "--weight-decay", "-0.1"]
            with self.assertRaisesRegex(ValueError, "weight-decay"):
                main()
        finally:
            sys.argv = old_argv

    def test_train_smoke_invalid_adam_beta1(self):
        """Test train-smoke rejects invalid Adam beta1."""
        import sys

        from tepid_h1.cli import main

        old_argv = sys.argv
        try:
            sys.argv = ["tepid-h1", "train-smoke", "--adam-beta1", "1.5"]
            with self.assertRaisesRegex(ValueError, "betas"):
                main()
        finally:
            sys.argv = old_argv

    def test_train_smoke_invalid_adam_beta2(self):
        """Test train-smoke rejects invalid Adam beta2."""
        import sys

        from tepid_h1.cli import main

        old_argv = sys.argv
        try:
            sys.argv = ["tepid-h1", "train-smoke", "--adam-beta2", "-0.5"]
            with self.assertRaisesRegex(ValueError, "betas"):
                main()
        finally:
            sys.argv = old_argv

    def test_train_smoke_invalid_adam_epsilon(self):
        """Test train-smoke rejects invalid Adam epsilon."""
        import sys

        from tepid_h1.cli import main

        old_argv = sys.argv
        try:
            sys.argv = ["tepid-h1", "train-smoke", "--adam-epsilon", "0"]
            with self.assertRaisesRegex(ValueError, "adam-epsilon"):
                main()
        finally:
            sys.argv = old_argv

    def test_train_smoke_invalid_max_gradient_norm(self):
        """Test train-smoke rejects invalid max gradient norm."""
        import sys

        from tepid_h1.cli import main

        old_argv = sys.argv
        try:
            sys.argv = ["tepid-h1", "train-smoke", "--max-gradient-norm", "-1.0"]
            with self.assertRaisesRegex(ValueError, "max-gradient-norm"):
                main()
        finally:
            sys.argv = old_argv

    def test_train_smoke_sequence_length_too_small(self):
        """Test train-smoke rejects sequence length < 2."""
        import sys

        from tepid_h1.cli import main

        old_argv = sys.argv
        try:
            sys.argv = ["tepid-h1", "train-smoke", "--sequence-length", "1"]
            with self.assertRaisesRegex(ValueError, "sequence-length"):
                main()
        finally:
            sys.argv = old_argv

    def test_train_smoke_sequence_length_too_large(self):
        """Test train-smoke rejects sequence length > 64."""
        import sys

        from tepid_h1.cli import main

        old_argv = sys.argv
        try:
            sys.argv = ["tepid-h1", "train-smoke", "--sequence-length", "65"]
            with self.assertRaisesRegex(ValueError, "sequence-length"):
                main()
        finally:
            sys.argv = old_argv

    def test_train_smoke_resume_missing_checkpoint(self):
        """Test train-smoke with resume but missing checkpoint."""
        import sys

        from tepid_h1.cli import main

        old_argv = sys.argv
        try:
            sys.argv = ["tepid-h1", "train-smoke", "--resume", "--checkpoint", "/nonexistent.pt"]
            with self.assertRaises(FileNotFoundError):
                main()
        finally:
            sys.argv = old_argv

    def test_train_smoke_corpus_without_inventory(self):
        """Test train-smoke rejects corpus without inventory."""
        import sys

        from tepid_h1.cli import main

        old_argv = sys.argv
        try:
            with tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False) as f:
                corpus_path = f.name
            sys.argv = ["tepid-h1", "train-smoke", "--corpus", corpus_path]
            with self.assertRaisesRegex(ValueError, "inventory"):
                main()
        finally:
            sys.argv = old_argv

    def test_train_smoke_inventory_without_corpus(self):
        """Test train-smoke rejects inventory without corpus."""
        import sys

        from tepid_h1.cli import main

        old_argv = sys.argv
        try:
            with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
                inventory_path = f.name
            sys.argv = ["tepid-h1", "train-smoke", "--inventory", inventory_path]
            with self.assertRaisesRegex(ValueError, "corpus"):
                main()
        finally:
            sys.argv = old_argv

    def test_train_smoke_validation_steps_zero(self):
        """Test train-smoke rejects zero validation steps."""
        import sys

        from tepid_h1.cli import main

        old_argv = sys.argv
        try:
            sys.argv = ["tepid-h1", "train-smoke", "--validation-steps", "0"]
            with self.assertRaisesRegex(ValueError, "validation-steps"):
                main()
        finally:
            sys.argv = old_argv

    def test_train_smoke_validation_corpus_requires_corpus(self):
        """Test train-smoke rejects validation corpus without training corpus."""
        import sys

        from tepid_h1.cli import main

        old_argv = sys.argv
        try:
            with tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False) as f:
                val_corpus_path = f.name
            sys.argv = ["tepid-h1", "train-smoke", "--validation-corpus", val_corpus_path]
            with self.assertRaisesRegex(ValueError, "corpus"):
                main()
        finally:
            sys.argv = old_argv

    def test_train_smoke_steps_exceed_total(self):
        """Test train-smoke rejects steps exceeding total."""
        import sys

        from tepid_h1.cli import main

        old_argv = sys.argv
        try:
            sys.argv = ["tepid-h1", "train-smoke", "--steps", "100", "--total-steps", "10"]
            with self.assertRaisesRegex(ValueError, "exceed"):
                main()
        finally:
            sys.argv = old_argv

    def test_moe_balance_invalid_batch_size(self):
        """Test moe-balance-report rejects zero batch size."""
        import sys

        from tepid_h1.cli import main

        old_argv = sys.argv
        try:
            sys.argv = ["tepid-h1", "moe-balance-report", "--batch-size", "0"]
            with self.assertRaisesRegex(ValueError, "batch_size"):
                main()
        finally:
            sys.argv = old_argv

    def test_moe_balance_invalid_sequence_length(self):
        """Test moe-balance-report rejects zero sequence length."""
        import sys

        from tepid_h1.cli import main

        old_argv = sys.argv
        try:
            sys.argv = ["tepid-h1", "moe-balance-report", "--sequence-length", "0"]
            with self.assertRaisesRegex(ValueError, "sequence_length"):
                main()
        finally:
            sys.argv = old_argv

    def test_moe_balance_invalid_steps(self):
        """Test moe-balance-report rejects zero steps."""
        import sys

        from tepid_h1.cli import main

        old_argv = sys.argv
        try:
            sys.argv = ["tepid-h1", "moe-balance-report", "--steps", "0"]
            with self.assertRaisesRegex(ValueError, "steps"):
                main()
        finally:
            sys.argv = old_argv

    def test_compare_smoke_corpus_without_inventory(self):
        """Test compare-smoke rejects corpus without inventory."""
        import sys

        from tepid_h1.cli import main

        old_argv = sys.argv
        try:
            with tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False) as f:
                corpus_path = f.name
            sys.argv = ["tepid-h1", "compare-smoke", "--corpus", corpus_path]
            with self.assertRaisesRegex(ValueError, "corpus"):
                main()
        finally:
            sys.argv = old_argv

    def test_compare_smoke_inventory_without_corpus(self):
        """Test compare-smoke rejects inventory without corpus."""
        import sys

        from tepid_h1.cli import main

        old_argv = sys.argv
        try:
            with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
                inventory_path = f.name
            sys.argv = ["tepid-h1", "compare-smoke", "--inventory", inventory_path]
            with self.assertRaisesRegex(ValueError, "inventory"):
                main()
        finally:
            sys.argv = old_argv

    def test_delta_validate_command(self):
        """Test delta-validate command runs successfully."""
        import sys
        from io import StringIO
        from unittest.mock import patch

        from tepid_h1.cli import main

        with patch.object(sys, "argv", ["tepid-h1", "delta-validate", "--iterations", "1"]), patch(
            "sys.stdout", new=StringIO()
        ):
            result = main()
            self.assertEqual(result, 0)

    def test_delta_validate_cuda_device(self):
        """Test delta-validate accepts cuda device."""
        from tepid_h1.cli import build_parser

        parser = build_parser()
        args = parser.parse_args(["delta-validate", "--device", "cuda"])
        self.assertEqual(args.device, "cuda")

    def test_delta_validate_dtype_bf16(self):
        """Test delta-validate accepts bfloat16 dtype."""
        from tepid_h1.cli import build_parser

        parser = build_parser()
        args = parser.parse_args(["delta-validate", "--dtype", "bfloat16"])
        self.assertEqual(args.dtype, "bfloat16")

    def test_delta_validate_dtype_fp16(self):
        """Test delta-validate accepts float16 dtype."""
        from tepid_h1.cli import build_parser

        parser = build_parser()
        args = parser.parse_args(["delta-validate", "--dtype", "float16"])
        self.assertEqual(args.dtype, "float16")

    def test_retrieval_score_command(self):
        """Test retrieval-score command."""
        import sys
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        from tepid_h1.cli import main
        from tepid_h1.evaluation import generate_retrieval_suite, write_retrieval_suite

        with tempfile.TemporaryDirectory() as tmpdir:
            cases = generate_retrieval_suite(lengths=(64,), positions=(0.5,), seed=42)
            prompts_path = Path(tmpdir) / "prompts.jsonl"
            answers_path = Path(tmpdir) / "answers.jsonl"
            predictions_path = Path(tmpdir) / "predictions.jsonl"

            write_retrieval_suite(cases, prompts_path=prompts_path, answers_path=answers_path)

            import json as json_mod
            with open(predictions_path, 'w') as f:
                f.writelines(json_mod.dumps({
                    "case_id": case.case_id,
                    "answer": case.expected_answer,
                }) + '\n' for case in cases)

            with patch.object(sys, "argv", [
                "tepid-h1", "retrieval-score",
                "--answers", str(answers_path),
                "--predictions", str(predictions_path),
            ]):
                result = main()
                self.assertEqual(result, 0)

    def test_retrieval_score_low_accuracy(self):
        """Test retrieval-score with minimum accuracy."""
        import sys
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        from tepid_h1.cli import main
        from tepid_h1.evaluation import generate_retrieval_suite, write_retrieval_suite

        with tempfile.TemporaryDirectory() as tmpdir:
            cases = generate_retrieval_suite(lengths=(64,), positions=(0.5,), seed=42)
            prompts_path = Path(tmpdir) / "prompts.jsonl"
            answers_path = Path(tmpdir) / "answers.jsonl"
            predictions_path = Path(tmpdir) / "predictions.jsonl"

            write_retrieval_suite(cases, prompts_path=prompts_path, answers_path=answers_path)

            import json as json_mod
            with open(predictions_path, 'w') as f:
                f.writelines(json_mod.dumps({
                    "case_id": case.case_id,
                    "answer": case.expected_answer,
                }) + '\n' for case in cases)

            with patch.object(sys, "argv", [
                "tepid-h1", "retrieval-score",
                "--answers", str(answers_path),
                "--predictions", str(predictions_path),
                "--minimum-accuracy", "0.5",
            ]):
                result = main()
                self.assertEqual(result, 0)

    def test_corpus_compare_command(self):
        """Test corpus-compare command."""
        import sys
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        from tepid_h1.cli import main

        with tempfile.TemporaryDirectory() as tmpdir:
            training_path = Path(tmpdir) / "training.jsonl"
            validation_path = Path(tmpdir) / "validation.jsonl"

            # Create different content for training and validation
            with open(training_path, 'w') as f:
                f.write('{"id": "1", "source_id": "train", "domain": "en", "token_ids": [1, 2, 3]}\n')
            with open(validation_path, 'w') as f:
                f.write('{"id": "2", "source_id": "val", "domain": "zh", "token_ids": [4, 5, 6]}\n')

            with patch.object(sys, "argv", [
                "tepid-h1", "corpus-compare",
                str(training_path),
                str(validation_path),
            ]):
                result = main()
                self.assertEqual(result, 0)

    def test_decontaminate_validation(self):
        """Test decontaminate parameter validation."""
        from tepid_h1.cli import build_parser

        parser = build_parser()
        with tempfile.NamedTemporaryFile(suffix=".jsonl") as training, tempfile.NamedTemporaryFile(suffix=".jsonl") as benchmark:
            args = parser.parse_args([
                "decontaminate",
                "--training", training.name,
                "--benchmark", benchmark.name,
                "--ngram-size", "3",
                "--threshold", "0.5",
            ])
            self.assertEqual(args.ngram_size, 3)
            self.assertEqual(args.threshold, 0.5)


if __name__ == "__main__":
    unittest.main()
