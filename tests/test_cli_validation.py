"""Additional tests for CLI module coverage."""
import json
import sys
import tempfile
import unittest
from pathlib import Path


class CLIValidationTests(unittest.TestCase):
    """Test CLI validation error paths."""

    def test_train_smoke_weight_decay_negative(self):
        from tepid_h1.cli import main

        old_argv = sys.argv
        try:
            sys.argv = ["tepid-h1", "train-smoke", "--weight-decay", "-0.1"]
            with self.assertRaisesRegex(ValueError, "weight-decay"):
                main()
        finally:
            sys.argv = old_argv

    def test_train_smoke_adam_beta1_invalid(self):
        from tepid_h1.cli import main

        old_argv = sys.argv
        try:
            sys.argv = ["tepid-h1", "train-smoke", "--adam-beta1", "1.5"]
            with self.assertRaisesRegex(ValueError, "betas"):
                main()
        finally:
            sys.argv = old_argv

    def test_train_smoke_adam_epsilon_zero(self):
        from tepid_h1.cli import main

        old_argv = sys.argv
        try:
            sys.argv = ["tepid-h1", "train-smoke", "--adam-epsilon", "0"]
            with self.assertRaisesRegex(ValueError, "adam-epsilon"):
                main()
        finally:
            sys.argv = old_argv

    def test_train_smoke_max_gradient_norm_zero(self):
        from tepid_h1.cli import main

        old_argv = sys.argv
        try:
            sys.argv = ["tepid-h1", "train-smoke", "--max-gradient-norm", "0"]
            with self.assertRaisesRegex(ValueError, "max-gradient-norm"):
                main()
        finally:
            sys.argv = old_argv

    def test_delta_validate_command_with_report(self):
        from tepid_h1.cli import main

        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            report_path = f.name
        try:
            old_argv = sys.argv
            sys.argv = [
                "tepid-h1", "delta-validate",
                "--backend", "eager", "--device", "cpu",
                "--sequence-length", "4", "--iterations", "1",
                "--report", report_path,
            ]
            result = main()
            self.assertEqual(result, 0)
            data = json.loads(Path(report_path).read_text())
            self.assertIn("numerical_passed", data)
            self.assertIn("config", data)
        finally:
            sys.argv = old_argv
            Path(report_path).unlink(missing_ok=True)

    def test_corpus_compare_command(self):
        from tepid_h1.cli import main

        with tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False) as training:
            training.write(b'{"id": "1", "source_id": "src1", "domain": "en", "token_ids": [1, 2, 3]}\n')
            training_path = training.name
        with tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False) as validation:
            validation.write(b'{"id": "2", "source_id": "src2", "domain": "en", "token_ids": [4, 5, 6]}\n')
            validation_path = validation.name

        old_argv = sys.argv
        try:
            sys.argv = ["tepid-h1", "corpus-compare", training_path, validation_path]
            result = main()
            self.assertEqual(result, 0)
        finally:
            sys.argv = old_argv
            Path(training_path).unlink(missing_ok=True)
            Path(validation_path).unlink(missing_ok=True)

    def test_train_smoke_validation_corpus_requires_corpus(self):
        from tepid_h1.cli import main

        old_argv = sys.argv
        try:
            with tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False) as f:
                val_path = f.name
            sys.argv = ["tepid-h1", "train-smoke", "--validation-corpus", val_path]
            with self.assertRaisesRegex(ValueError, "validation-corpus"):
                main()
        finally:
            sys.argv = old_argv

    def test_compare_smoke_corpus_requires_inventory(self):
        from tepid_h1.cli import main

        old_argv = sys.argv
        try:
            with tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False) as f:
                corpus_path = f.name
            sys.argv = ["tepid-h1", "compare-smoke", "--corpus", corpus_path]
            with self.assertRaisesRegex(ValueError, "inventory"):
                main()
        finally:
            sys.argv = old_argv


class CLIRetrievalTests(unittest.TestCase):
    """Test retrieval CLI integration."""

    def test_retrieval_score_minimum_accuracy_failure(self):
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

                # Create wrong predictions
                import json as json_mod
                with open(predictions_path, 'w') as f:
                    f.writelines(json_mod.dumps({
                        "case_id": case.case_id,
                        "answer": "wrong_answer",
                    }) + '\n' for case in cases)

                sys.argv = [
                    "tepid-h1", "retrieval-score",
                    "--answers", str(answers_path),
                    "--predictions", str(predictions_path),
                    "--minimum-accuracy", "1.0",
                ]
                result = main()
                self.assertEqual(result, 4)
        finally:
            sys.argv = old_argv


if __name__ == "__main__":
    unittest.main()
