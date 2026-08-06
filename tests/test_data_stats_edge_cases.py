"""Tests for data stats edge cases."""
import tempfile
import unittest
from pathlib import Path

from tepid_h1.data.stats import CorpusStats, summarize_paired_corpus


class TestDataStatsEdgeCases(unittest.TestCase):
    """Tests for data stats edge cases."""

    def test_summarize_paired_corpus_empty_raises(self):
        """Test summarize_paired_corpus raises on empty file."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False) as f:
            f.write('')
            path = f.name
        try:
            with self.assertRaisesRegex(ValueError, "must contain at least one record"):
                summarize_paired_corpus(path)
        finally:
            Path(path).unlink(missing_ok=True)

    def test_summarize_paired_corpus_single_record(self):
        """Test summarize_paired_corpus with single record."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False) as f:
            f.write('{"id": "1", "source_id": "src", "domain": "en", "token_ids": [1, 2, 3]}\n')
            path = f.name
        try:
            stats = summarize_paired_corpus(path)
            self.assertEqual(stats.record_count, 1)
            self.assertEqual(stats.domains, ("en",))
            self.assertEqual(stats.source_ids, ("src",))
        finally:
            Path(path).unlink(missing_ok=True)

    def test_corpus_stats_record_count(self):
        """Test CorpusStats.record_count property."""
        stats = CorpusStats(
            file_path="test.jsonl",
            record_count=100,
            source_ids=("src1",),
            domains=("en", "zh"),
            records_by_source={"src1": 100},
            records_by_domain={"en": 50, "zh": 50},
            total_token_ids=10000,
            min_sequence_length=1,
            max_sequence_length=100,
            mean_sequence_length=50.0,
            unique_token_ids=1000,
            token_id_min=0,
            token_id_max=999,
            duplicate_record_ids=(),
        )
        self.assertEqual(stats.record_count, 100)
        self.assertEqual(stats.to_dict()["record_count"], 100)

    def test_corpus_stats_domains_sorted(self):
        """Test CorpusStats domains are sorted."""
        stats = CorpusStats(
            file_path="test.jsonl",
            record_count=10,
            source_ids=("src",),
            domains=("en", "zh"),
            records_by_source={"src": 10},
            records_by_domain={"en": 5, "zh": 5},
            total_token_ids=1000,
            min_sequence_length=1,
            max_sequence_length=100,
            mean_sequence_length=50.0,
            unique_token_ids=100,
            token_id_min=0,
            token_id_max=99,
            duplicate_record_ids=(),
        )
        self.assertEqual(stats.domains, ("en", "zh"))

    def test_summarize_paired_corpus_invalid_json(self):
        """Test summarize_paired_corpus with invalid JSON."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False) as f:
            f.write('{"invalid json\n')
            path = f.name
        try:
            with self.assertRaises(ValueError):
                summarize_paired_corpus(path)
        finally:
            Path(path).unlink(missing_ok=True)

    def test_summarize_paired_corpus_non_dict_line(self):
        """Test summarize_paired_corpus with non-dict line."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False) as f:
            f.write('["not", "a", "dict"]\n')
            path = f.name
        try:
            with self.assertRaises(TypeError):
                summarize_paired_corpus(path)
        finally:
            Path(path).unlink(missing_ok=True)
