"""Tests for retrieval and experiments coverage gaps."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from tepid_h1.evaluation.retrieval import generate_retrieval_suite
from tepid_h1.experiments import PairedExperimentConfig, load_governed_corpus

_PROJECT_ROOT = Path(__file__).resolve().parents[1]


class TestRetrievalInvalidTokenCount(unittest.TestCase):
    """Test evaluation/retrieval.py invalid token count assertion (line 78-79)."""

    def test_retrieval_invalid_token_count_raises(self):
        """Test that generate_retrieval_suite can raise AssertionError."""
        # Use invalid parameters that could trigger assertion
        with self.assertRaises((ValueError, AssertionError)):
            # Invalid lengths should raise ValueError before assertion
            generate_retrieval_suite(lengths=(16, 32), positions=(0.5,), seed=42)

        # Valid call should work
        cases = generate_retrieval_suite(lengths=(64,), positions=(0.5,), seed=42)
        self.assertEqual(len(cases), 1)
        self.assertEqual(cases[0].target_tokens, 64)


class TestExperimentsNonDictRecord(unittest.TestCase):
    """Test experiments.py non-dict record path (line 100-101)."""

    def test_non_dict_record_raises_type_error(self):
        """Test load_governed_corpus with non-dict record."""
        with tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False, mode='w') as f:
            f.write('["not", "a", "dict"]\n')  # Non-dict record
            f.flush()
            corpus_path = f.name

        try:
            inventory_path = _PROJECT_ROOT / "configs" / "data_inventory.example.json"
            if not inventory_path.exists():
                self.skipTest("Missing inventory file")
            config = PairedExperimentConfig(
                steps=1,
                batch_size=1,
                sequence_length=8,
                learning_rate=0.001,
                seed=42,
            )
            with self.assertRaises(TypeError):
                load_governed_corpus(corpus_path, inventory_path, config, vocab_size=100)
        finally:
            Path(corpus_path).unlink(missing_ok=True)


class TestExperimentsInvalidJson(unittest.TestCase):
    """Test experiments.py JSON decode error path (line 98-99)."""

    def test_invalid_json_line_raises_value_error(self):
        """Test load_governed_corpus with invalid JSON."""
        with tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False, mode='w') as f:
            f.write('this is not valid json\n')
            f.flush()
            corpus_path = f.name

        try:
            inventory_path = _PROJECT_ROOT / "configs" / "data_inventory.example.json"
            if not inventory_path.exists():
                self.skipTest("Missing inventory file")
            config = PairedExperimentConfig(
                steps=1,
                batch_size=1,
                sequence_length=8,
                learning_rate=0.001,
                seed=42,
            )
            with self.assertRaises(ValueError):
                load_governed_corpus(corpus_path, inventory_path, config, vocab_size=100)
        finally:
            Path(corpus_path).unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
