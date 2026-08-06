"""Tests for data/stats missing coverage lines."""
import tempfile
import unittest
from pathlib import Path

try:
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


@unittest.skipIf(not HAS_TORCH, "PyTorch is not installed")
class CorpusStatsTests(unittest.TestCase):
    """Test CorpusStats and load_paired_corpus_records."""

    def test_load_paired_corpus_records_missing_fields(self):
        """Test load_paired_corpus_records with missing required fields."""
        from tepid_h1.data.stats import load_paired_corpus_records

        with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False) as f:
            f.write('{"id": "1", "source_id": "s1", "token_ids": [1, 2, 3]}\n')
            temp_path = f.name

        try:
            with self.assertRaises(ValueError):
                load_paired_corpus_records(temp_path)
        finally:
            Path(temp_path).unlink()

    def test_summarize_paired_corpus_empty(self):
        """Test summarize_paired_corpus with empty file."""
        from tepid_h1.data.stats import summarize_paired_corpus

        with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False) as f:
            temp_path = f.name

        try:
            with self.assertRaises(ValueError):
                summarize_paired_corpus(temp_path)
        finally:
            Path(temp_path).unlink()

    def test_summarize_paired_corpus_invalid_token_type(self):
        """Test summarize_paired_corpus with non-integer token IDs."""
        from tepid_h1.data.stats import summarize_paired_corpus

        with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False) as f:
            f.write('{"id": "1", "source_id": "s1", "domain": "test", "token_ids": [1, "a", 3]}\n')
            temp_path = f.name

        try:
            with self.assertRaises(TypeError):
                summarize_paired_corpus(temp_path)
        finally:
            Path(temp_path).unlink()

    def test_corpus_stats_to_dict(self):
        """Test CorpusStats.to_dict() method."""
        from tepid_h1.data.stats import CorpusStats

        stats = CorpusStats(
            file_path="/test/path.jsonl",
            record_count=10,
            source_ids=("s1",),
            domains=("test",),
            records_by_source={"s1": 10},
            records_by_domain={"test": 10},
            total_token_ids=100,
            min_sequence_length=10,
            max_sequence_length=10,
            mean_sequence_length=10.0,
            unique_token_ids=50,
            token_id_min=0,
            token_id_max=99,
            duplicate_record_ids=(),
        )
        result = stats.to_dict()
        self.assertEqual(result["record_count"], 10)
        self.assertEqual(result["file_path"], "/test/path.jsonl")

    def test_load_paired_corpus_records_non_dict(self):
        """Test load_paired_corpus_records with non-dict JSON."""
        from tepid_h1.data.stats import load_paired_corpus_records

        with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False) as f:
            f.write('[1, 2, 3]\n')
            temp_path = f.name

        try:
            with self.assertRaises(TypeError):
                load_paired_corpus_records(temp_path)
        finally:
            Path(temp_path).unlink()


@unittest.skipIf(not HAS_TORCH, "PyTorch is not installed")
class SplitIsolationReportTests(unittest.TestCase):
    """Test SplitIsolationReport."""

    def test_split_isolation_report_to_dict(self):
        """Test SplitIsolationReport.to_dict() method."""
        from tepid_h1.data.stats import SplitIsolationReport

        report = SplitIsolationReport(
            clean=True,
            training_file_sha256="abc123",
            validation_file_sha256="def456",
            training_source_ids=("s1",),
            validation_source_ids=("s2",),
            shared_source_ids=(),
            shared_record_ids=(),
        )
        result = report.to_dict()
        self.assertTrue(result["clean"])
        self.assertEqual(result["training_file_sha256"], "abc123")


if __name__ == "__main__":
    unittest.main()
