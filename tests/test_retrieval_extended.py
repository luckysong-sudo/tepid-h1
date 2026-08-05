"""Additional tests for evaluation retrieval coverage."""
import json
import tempfile
import unittest
from pathlib import Path


class RetrievalEdgeCaseTests(unittest.TestCase):
    """Test edge cases in retrieval evaluation."""

    def test_retrieval_generate_empty_lengths(self):
        from tepid_h1.evaluation import generate_retrieval_suite
        with self.assertRaisesRegex(ValueError, "lengths"):
            generate_retrieval_suite(lengths=())

    def test_retrieval_generate_invalid_length(self):
        from tepid_h1.evaluation import generate_retrieval_suite
        with self.assertRaisesRegex(ValueError, "lengths"):
            generate_retrieval_suite(lengths=(16,))

    def test_retrieval_generate_duplicate_lengths(self):
        from tepid_h1.evaluation import generate_retrieval_suite
        with self.assertRaisesRegex(ValueError, "unique"):
            generate_retrieval_suite(lengths=(64, 64))

    def test_retrieval_generate_empty_positions(self):
        from tepid_h1.evaluation import generate_retrieval_suite
        with self.assertRaisesRegex(ValueError, "positions"):
            generate_retrieval_suite(positions=())

    def test_retrieval_generate_invalid_position(self):
        from tepid_h1.evaluation import generate_retrieval_suite
        with self.assertRaisesRegex(ValueError, "positions"):
            generate_retrieval_suite(positions=(0.0, 0.5))
        with self.assertRaisesRegex(ValueError, "positions"):
            generate_retrieval_suite(positions=(0.5, 1.0))

    def test_retrieval_generate_duplicate_positions(self):
        from tepid_h1.evaluation import generate_retrieval_suite
        with self.assertRaisesRegex(ValueError, "unique"):
            generate_retrieval_suite(positions=(0.5, 0.5))

    def test_write_retrieval_suite_empty(self):
        from tepid_h1.evaluation import write_retrieval_suite
        with self.assertRaisesRegex(ValueError, "empty"):
            write_retrieval_suite([], prompts_path="prompts.jsonl", answers_path="answers.jsonl")

    def test_load_answer_key_invalid_case_id(self):
        from tepid_h1.evaluation import load_answer_key
        path = tempfile.mktemp(suffix='.jsonl')
        try:
            with open(path, 'w') as f:
                f.write('{"case_id": "", "answer": "test", "target_tokens": 64, "insertion_fraction": 0.5}\n')
            with self.assertRaisesRegex(TypeError, "case_id"):
                load_answer_key(path)
        finally:
            Path(path).unlink(missing_ok=True)

    def test_load_answer_key_duplicate_case_id(self):
        from tepid_h1.evaluation import load_answer_key
        path = tempfile.mktemp(suffix='.jsonl')
        try:
            with open(path, 'w') as f:
                f.write('{"case_id": "1", "answer": "a", "target_tokens": 64, "insertion_fraction": 0.5}\n')
                f.write('{"case_id": "1", "answer": "b", "target_tokens": 64, "insertion_fraction": 0.5}\n')
            with self.assertRaisesRegex(ValueError, "duplicate"):
                load_answer_key(path)
        finally:
            Path(path).unlink(missing_ok=True)

    def test_load_answer_key_invalid_answer(self):
        from tepid_h1.evaluation import load_answer_key
        path = tempfile.mktemp(suffix='.jsonl')
        try:
            with open(path, 'w') as f:
                f.write('{"case_id": "1", "answer": "", "target_tokens": 64, "insertion_fraction": 0.5}\n')
            with self.assertRaisesRegex(TypeError, "answer"):
                load_answer_key(path)
        finally:
            Path(path).unlink(missing_ok=True)

    def test_load_predictions_duplicate_case_id(self):
        from tepid_h1.evaluation import load_predictions
        path = tempfile.mktemp(suffix='.jsonl')
        try:
            with open(path, 'w') as f:
                f.write('{"case_id": "1", "answer": "a"}\n')
                f.write('{"case_id": "1", "answer": "b"}\n')
            with self.assertRaisesRegex(ValueError, "duplicate"):
                load_predictions(path)
        finally:
            Path(path).unlink(missing_ok=True)

    def test_score_retrieval_unknown_case_id(self):
        from tepid_h1.evaluation import score_retrieval
        answers = {"1": {"answer": "a", "target_tokens": 64, "insertion_fraction": 0.5}}
        predictions = {"2": "b"}
        with self.assertRaisesRegex(ValueError, "unknown"):
            score_retrieval(answers, predictions)

    def test_score_retrieval_minimum_accuracy_validation(self):
        from tepid_h1.evaluation import score_retrieval
        answers = {"1": {"answer": "a", "target_tokens": 64, "insertion_fraction": 0.5}}
        predictions = {"1": "a"}
        with self.assertRaisesRegex(ValueError, "minimum_accuracy"):
            score_retrieval(answers, predictions, minimum_accuracy=-0.1)
        with self.assertRaisesRegex(ValueError, "minimum_accuracy"):
            score_retrieval(answers, predictions, minimum_accuracy=1.1)


class RetrievalScoringTests(unittest.TestCase):
    """Test retrieval scoring aggregation."""

    def test_score_retrieval_perfect(self):
        import tempfile

        from tepid_h1.evaluation import (
            generate_retrieval_suite,
            load_answer_key,
            load_predictions,
            score_retrieval,
            write_retrieval_suite,
        )

        cases = generate_retrieval_suite(lengths=(64,), positions=(0.5,), seed=42)
        with tempfile.TemporaryDirectory() as tmpdir:
            prompts_path = Path(tmpdir) / "prompts.jsonl"
            answers_path = Path(tmpdir) / "answers.jsonl"
            predictions_path = Path(tmpdir) / "predictions.jsonl"

            write_retrieval_suite(cases, prompts_path=prompts_path, answers_path=answers_path)

            with open(predictions_path, 'w') as f:
                for case in cases:
                    json.dump({"case_id": case.case_id, "answer": case.expected_answer}, f)
                    f.write('\n')

            answers = load_answer_key(answers_path)
            predictions = load_predictions(predictions_path)
            result = score_retrieval(answers, predictions)

            self.assertTrue(result["passed"])
            self.assertEqual(result["accuracy"], 1.0)
            self.assertEqual(result["coverage"], 1.0)
            self.assertEqual(len(result["failures"]), 0)

    def test_score_retrieval_with_failures(self):
        import tempfile

        from tepid_h1.evaluation import (
            generate_retrieval_suite,
            load_answer_key,
            load_predictions,
            score_retrieval,
            write_retrieval_suite,
        )

        cases = generate_retrieval_suite(lengths=(64,), positions=(0.5,), seed=42)
        with tempfile.TemporaryDirectory() as tmpdir:
            answers_path = Path(tmpdir) / "answers.jsonl"
            predictions_path = Path(tmpdir) / "predictions.jsonl"

            write_retrieval_suite(cases, prompts_path=answers_path, answers_path=answers_path)

            with open(predictions_path, 'w') as f:
                for case in cases:
                    json.dump({"case_id": case.case_id, "answer": "wrong"}, f)
                    f.write('\n')

            answers = load_answer_key(answers_path)
            predictions = load_predictions(predictions_path)
            result = score_retrieval(answers, predictions)

            self.assertFalse(result["passed"])
            self.assertEqual(result["accuracy"], 0.0)
            self.assertGreater(len(result["failures"]), 0)


if __name__ == "__main__":
    unittest.main()
