"""Tests for data statistics module."""
import tempfile
import unittest
from pathlib import Path


class DataStatsTests(unittest.TestCase):
    def test_load_corpus(self):
        from tepid_h1.data import load_corpus
        corpus_path = tempfile.mktemp(suffix='.jsonl')
        try:
            with open(corpus_path, 'w') as f:
                f.write('{"text": "hello world", "domain": "en"}\n')
                f.write('{"text": "foo bar", "domain": "zh"}\n')
                f.write('{"text": "code example", "domain": "code"}\n')
            corpus = load_corpus(corpus_path)
            self.assertEqual(len(corpus), 3)
            self.assertEqual(corpus[0].text, "hello world")
        finally:
            if Path(corpus_path).exists():
                try:
                    Path(corpus_path).unlink()
                except PermissionError:
                    pass

    def test_load_corpus_invalid_json(self):
        from tepid_h1.data import load_corpus
        corpus_path = tempfile.mktemp(suffix='.jsonl')
        try:
            with open(corpus_path, 'w') as f:
                f.write('not valid json\n')
            with self.assertRaisesRegex(ValueError, "invalid JSON"):
                load_corpus(corpus_path)
        finally:
            if Path(corpus_path).exists():
                try:
                    Path(corpus_path).unlink()
                except PermissionError:
                    pass

    def test_load_corpus_missing_text_field(self):
        from tepid_h1.data import load_corpus
        corpus_path = tempfile.mktemp(suffix='.jsonl')
        try:
            with open(corpus_path, 'w') as f:
                f.write('{"domain": "en"}\n')  # missing 'text' field
            with self.assertRaisesRegex(TypeError, "text"):
                load_corpus(corpus_path)
        finally:
            if Path(corpus_path).exists():
                try:
                    Path(corpus_path).unlink()
                except PermissionError:
                    pass

    def test_load_corpus_empty_file(self):
        from tepid_h1.data.tokenizer_benchmark import load_corpus
        corpus_path = tempfile.mktemp(suffix='.jsonl')
        try:
            with open(corpus_path, 'w'):
                pass  # empty file
            with self.assertRaisesRegex(ValueError, "at least one sample"):
                load_corpus(corpus_path)
        finally:
            if Path(corpus_path).exists():
                try:
                    Path(corpus_path).unlink()
                except PermissionError:
                    pass

    def test_summarize_paired_corpus(self):
        from tepid_h1.data import summarize_paired_corpus
        corpus_path = tempfile.mktemp(suffix='.jsonl')
        try:
            with open(corpus_path, 'w') as f:
                f.write('{"id": "1", "source_id": "src", "domain": "en", "token_ids": [1, 2, 3]}\n')
                f.write('{"id": "2", "source_id": "src", "domain": "en", "token_ids": [4, 5, 6]}\n')
            stats = summarize_paired_corpus(corpus_path)
            self.assertEqual(stats.record_count, 2)
            self.assertEqual(stats.domains, ("en",))
        finally:
            if Path(corpus_path).exists():
                try:
                    Path(corpus_path).unlink()
                except PermissionError:
                    pass

    def test_summarize_paired_corpus_with_duplicates(self):
        from tepid_h1.data import summarize_paired_corpus
        corpus_path = tempfile.mktemp(suffix='.jsonl')
        try:
            with open(corpus_path, 'w') as f:
                f.write('{"id": "1", "source_id": "src", "domain": "en", "token_ids": [1, 2, 3]}\n')
                f.write('{"id": "1", "source_id": "src", "domain": "en", "token_ids": [4, 5, 6]}\n')
            stats = summarize_paired_corpus(corpus_path)
            self.assertEqual(stats.record_count, 2)
            self.assertEqual(stats.duplicate_record_ids, ("1",))
        finally:
            if Path(corpus_path).exists():
                try:
                    Path(corpus_path).unlink()
                except PermissionError:
                    pass

    def test_corpus_digest(self):
        from tepid_h1.data import corpus_digest, load_corpus
        corpus_path = tempfile.mktemp(suffix='.jsonl')
        try:
            with open(corpus_path, 'w') as f:
                f.write('{"text": "test content", "domain": "en"}\n')
                f.write('{"text": "more content", "domain": "zh"}\n')
                f.write('{"text": "code sample", "domain": "code"}\n')
            samples = load_corpus(corpus_path)
            digest = corpus_digest(samples)
            self.assertIsInstance(digest, str)
            self.assertEqual(len(digest), 64)  # SHA-256 hex length
        finally:
            if Path(corpus_path).exists():
                try:
                    Path(corpus_path).unlink()
                except PermissionError:
                    pass

    def test_corpus_digest_empty(self):
        from tepid_h1.data import corpus_digest
        samples = []
        digest = corpus_digest(samples)
        self.assertIsInstance(digest, str)
        self.assertEqual(len(digest), 64)


if __name__ == "__main__":
    unittest.main()
