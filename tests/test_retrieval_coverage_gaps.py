"""Tests for retrieval module coverage gaps."""
import tempfile
import unittest
from pathlib import Path

from tepid_h1.evaluation.retrieval import (
    RetrievalCase,
    generate_retrieval_suite,
    load_answer_key,
    write_retrieval_suite,
)


class TestRetrievalCoverageGaps(unittest.TestCase):
    """Test retrieval module coverage gaps."""

    def test_retrieval_case_prompt_record(self):
        """Test RetrievalCase.prompt_record() method."""
        case = RetrievalCase(
            case_id="test-001",
            target_tokens=100,
            insertion_fraction=0.5,
            insertion_index=50,
            prompt="this is a test prompt",
            expected_answer="test answer",
        )
        record = case.prompt_record()
        self.assertEqual(record["schema_version"], 1)
        self.assertEqual(record["case_id"], "test-001")
        self.assertEqual(record["task"], "key_value_exact_retrieval")
        self.assertEqual(record["reference_tokenizer"], "whitespace-v1")
        self.assertEqual(record["target_tokens"], 100)
        self.assertEqual(record["insertion_fraction"], 0.5)
        self.assertEqual(record["insertion_index"], 50)
        self.assertEqual(record["prompt"], "this is a test prompt")

    def test_retrieval_case_answer_record(self):
        """Test RetrievalCase.answer_record() method."""
        case = RetrievalCase(
            case_id="test-001",
            target_tokens=100,
            insertion_fraction=0.5,
            insertion_index=50,
            prompt="this is a test prompt",
            expected_answer="test answer",
        )
        record = case.answer_record()
        self.assertEqual(record["schema_version"], 1)
        self.assertEqual(record["case_id"], "test-001")
        self.assertEqual(record["target_tokens"], 100)
        self.assertEqual(record["insertion_fraction"], 0.5)
        self.assertEqual(record["answer"], "test answer")

    def test_generate_retrieval_suite_multiple_lengths(self):
        """Test generate_retrieval_suite with multiple token lengths."""
        cases = generate_retrieval_suite(
            lengths=(50, 100, 150),
            positions=(0.25, 0.5, 0.75),
            seed=42,
        )
        self.assertEqual(len(cases), 9)  # 3 lengths × 3 positions
        for case in cases:
            self.assertTrue(case.case_id.startswith("retrieval-"))
            self.assertIn("target_tokens", case.__dict__)

    def test_generate_retrieval_suite_single_config(self):
        """Test generate_retrieval_suite with single config."""
        cases = generate_retrieval_suite(
            lengths=(200,),
            positions=(0.5,),
            seed=123,
        )
        self.assertEqual(len(cases), 1)
        self.assertEqual(cases[0].target_tokens, 200)
        self.assertEqual(cases[0].insertion_fraction, 0.5)

    def test_retrieval_case_immutability(self):
        """Test that RetrievalCase is immutable (frozen dataclass)."""
        case = RetrievalCase(
            case_id="test",
            target_tokens=50,
            insertion_fraction=0.3,
            insertion_index=15,
            prompt="prompt text",
            expected_answer="answer",
        )
        with self.assertRaises((ValueError, AttributeError)):
            case.case_id = "modified"

    def test_write_retrieval_suite_multi_cases(self):
        """Test write_retrieval_suite with multiple cases."""
        cases = generate_retrieval_suite(
            lengths=(50, 100),
            positions=(0.5,),
            seed=42,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            prompts_path = Path(tmpdir) / "prompts.jsonl"
            answers_path = Path(tmpdir) / "answers.jsonl"
            write_retrieval_suite(cases, prompts_path=prompts_path, answers_path=answers_path)
            self.assertTrue(prompts_path.exists())
            self.assertTrue(answers_path.exists())

    def test_load_answer_key_single_case(self):
        """Test load_answer_key with valid answer key."""
        cases = generate_retrieval_suite(
            lengths=(50,),
            positions=(0.5,),
            seed=42,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            prompts_path = Path(tmpdir) / "prompts.jsonl"
            answers_path = Path(tmpdir) / "answers.jsonl"
            write_retrieval_suite(cases, prompts_path=prompts_path, answers_path=answers_path)
            answers = load_answer_key(answers_path)
            self.assertEqual(len(answers), 1)
            self.assertIn(cases[0].case_id, answers)
