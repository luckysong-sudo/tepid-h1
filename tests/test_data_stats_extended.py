"""Additional tests for data stats coverage."""
import tempfile
import unittest
from pathlib import Path


class CorpusStatsEdgeCaseTests(unittest.TestCase):
    """Test edge cases in corpus stats."""

    def test_duplicate_record_ids(self):
        from tepid_h1.data.stats import summarize_paired_corpus

        corpus_path = tempfile.mktemp(suffix='.jsonl')
        try:
            with open(corpus_path, 'w') as f:
                f.write('{"id": "1", "source_id": "src", "domain": "en", "token_ids": [1, 2, 3]}\n')
                f.write('{"id": "1", "source_id": "src", "domain": "en", "token_ids": [4, 5, 6]}\n')
            stats = summarize_paired_corpus(corpus_path)
            self.assertEqual(stats.duplicate_record_ids, ("1",))
        finally:
            if Path(corpus_path).exists():
                try:
                    Path(corpus_path).unlink()
                except PermissionError:
                    pass

    def test_multiple_domains(self):
        from tepid_h1.data.stats import summarize_paired_corpus

        corpus_path = tempfile.mktemp(suffix='.jsonl')
        try:
            with open(corpus_path, 'w') as f:
                f.write('{"id": "1", "source_id": "src", "domain": "en", "token_ids": [1, 2, 3]}\n')
                f.write('{"id": "2", "source_id": "src", "domain": "zh", "token_ids": [4, 5]}\n')
                f.write('{"id": "3", "source_id": "src", "domain": "code", "token_ids": [6, 7, 8, 9]}\n')
            stats = summarize_paired_corpus(corpus_path)
            self.assertEqual(stats.domains, ("code", "en", "zh"))
            self.assertEqual(stats.record_count, 3)
            self.assertEqual(stats.total_token_ids, 9)
            self.assertEqual(stats.min_sequence_length, 2)
            self.assertEqual(stats.max_sequence_length, 4)
        finally:
            if Path(corpus_path).exists():
                try:
                    Path(corpus_path).unlink()
                except PermissionError:
                    pass

    def test_non_integer_token_id(self):
        from tepid_h1.data.stats import summarize_paired_corpus

        corpus_path = tempfile.mktemp(suffix='.jsonl')
        try:
            with open(corpus_path, 'w') as f:
                f.write('{"id": "1", "source_id": "src", "domain": "en", "token_ids": [1, "a", 3]}\n')
            with self.assertRaisesRegex(TypeError, "token id"):
                summarize_paired_corpus(corpus_path)
        finally:
            if Path(corpus_path).exists():
                try:
                    Path(corpus_path).unlink()
                except PermissionError:
                    pass

    def test_missing_field(self):
        from tepid_h1.data.stats import summarize_paired_corpus

        corpus_path = tempfile.mktemp(suffix='.jsonl')
        try:
            with open(corpus_path, 'w') as f:
                f.write('{"id": "1", "source_id": "src", "domain": "en"}\n')
            with self.assertRaisesRegex(ValueError, "token_ids"):
                summarize_paired_corpus(corpus_path)
        finally:
            if Path(corpus_path).exists():
                try:
                    Path(corpus_path).unlink()
                except PermissionError:
                    pass


class SplitIsolationTests(unittest.TestCase):
    """Test corpus isolation checking."""

    def test_isolation_check_clean_split(self):
        from tepid_h1.data.stats import check_paired_corpus_isolation

        training_path = tempfile.mktemp(suffix='.jsonl')
        validation_path = tempfile.mktemp(suffix='.jsonl')
        try:
            with open(training_path, 'w') as f:
                f.write('{"id": "1", "source_id": "src1", "domain": "en", "token_ids": [1, 2, 3]}\n')
            with open(validation_path, 'w') as f:
                f.write('{"id": "2", "source_id": "src2", "domain": "en", "token_ids": [4, 5, 6]}\n')

            report = check_paired_corpus_isolation(training_path, validation_path)
            self.assertTrue(report.clean)
            self.assertEqual(report.shared_source_ids, ())
            self.assertEqual(report.shared_record_ids, ())
        finally:
            Path(training_path).unlink(missing_ok=True)
            Path(validation_path).unlink(missing_ok=True)

    def test_isolation_check_shared_source(self):
        from tepid_h1.data.stats import check_paired_corpus_isolation

        training_path = tempfile.mktemp(suffix='.jsonl')
        validation_path = tempfile.mktemp(suffix='.jsonl')
        try:
            with open(training_path, 'w') as f:
                f.write('{"id": "1", "source_id": "src1", "domain": "en", "token_ids": [1, 2, 3]}\n')
            with open(validation_path, 'w') as f:
                f.write('{"id": "2", "source_id": "src1", "domain": "en", "token_ids": [4, 5, 6]}\n')

            report = check_paired_corpus_isolation(training_path, validation_path)
            self.assertFalse(report.clean)
            self.assertEqual(report.shared_source_ids, ("src1",))
        finally:
            Path(training_path).unlink(missing_ok=True)
            Path(validation_path).unlink(missing_ok=True)

    def test_isolation_check_shared_record(self):
        from tepid_h1.data.stats import check_paired_corpus_isolation

        training_path = tempfile.mktemp(suffix='.jsonl')
        validation_path = tempfile.mktemp(suffix='.jsonl')
        try:
            with open(training_path, 'w') as f:
                f.write('{"id": "1", "source_id": "src1", "domain": "en", "token_ids": [1, 2, 3]}\n')
            with open(validation_path, 'w') as f:
                f.write('{"id": "1", "source_id": "src2", "domain": "en", "token_ids": [4, 5, 6]}\n')

            report = check_paired_corpus_isolation(training_path, validation_path)
            self.assertFalse(report.clean)
            self.assertEqual(report.shared_record_ids, ("1",))
        finally:
            Path(training_path).unlink(missing_ok=True)
            Path(validation_path).unlink(missing_ok=True)

    def test_isolation_identical_files_rejected(self):
        from tepid_h1.data.stats import check_paired_corpus_isolation

        path = tempfile.mktemp(suffix='.jsonl')
        try:
            with open(path, 'w') as f:
                f.write('{"id": "1", "source_id": "src", "domain": "en", "token_ids": [1, 2, 3]}\n')
            with self.assertRaisesRegex(ValueError, "different"):
                check_paired_corpus_isolation(path, path)
        finally:
            Path(path).unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
