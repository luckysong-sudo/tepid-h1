"""Additional tests for tokenizer benchmark coverage."""
import tempfile
import unittest
from pathlib import Path


class TokenizerBenchmarkTests(unittest.TestCase):
    """Test tokenizer benchmark edge cases."""

    def test_load_corpus_missing_domain(self):
        corpus_path = tempfile.mktemp(suffix='.jsonl')
        try:
            with open(corpus_path, 'w') as f:
                f.write('{"text": "hello", "domain": "invalid"}\n')
            from tepid_h1.data import load_corpus
            with self.assertRaisesRegex(ValueError, "domain"):
                load_corpus(corpus_path)
        finally:
            if Path(corpus_path).exists():
                try:
                    Path(corpus_path).unlink()
                except PermissionError:
                    pass

    def test_load_corpus_missing_text(self):
        corpus_path = tempfile.mktemp(suffix='.jsonl')
        try:
            with open(corpus_path, 'w') as f:
                f.write('{"domain": "en"}\n')
            from tepid_h1.data import load_corpus
            with self.assertRaisesRegex(TypeError, "text"):
                load_corpus(corpus_path)
        finally:
            if Path(corpus_path).exists():
                try:
                    Path(corpus_path).unlink()
                except PermissionError:
                    pass

    def test_load_corpus_empty_text(self):
        corpus_path = tempfile.mktemp(suffix='.jsonl')
        try:
            with open(corpus_path, 'w') as f:
                f.write('{"text": "", "domain": "en"}\n')
            from tepid_h1.data import load_corpus
            with self.assertRaisesRegex(ValueError, "text"):
                load_corpus(corpus_path)
        finally:
            if Path(corpus_path).exists():
                try:
                    Path(corpus_path).unlink()
                except PermissionError:
                    pass

    def test_load_corpus_empty_file(self):
        corpus_path = tempfile.mktemp(suffix='.jsonl')
        try:
            with open(corpus_path, 'w') as f:
                f.write('')
            from tepid_h1.data import load_corpus
            with self.assertRaisesRegex(ValueError, "at least one"):
                load_corpus(corpus_path)
        finally:
            if Path(corpus_path).exists():
                try:
                    Path(corpus_path).unlink()
                except PermissionError:
                    pass

    def test_benchmark_candidate_invalid_vocab_size(self):
        from tepid_h1.data.tokenizer_benchmark import benchmark_candidate
        with self.assertRaisesRegex(ValueError, "vocab_size"):
            benchmark_candidate(
                name="test",
                vocab_size=50000,
                encode=lambda t: [1, 2, 3],
                samples=[type('obj', (object,), {'domain': 'en', 'text': 'test'})()],
            )

    def test_benchmark_candidate_empty_samples(self):
        from tepid_h1.data.tokenizer_benchmark import benchmark_candidate
        with self.assertRaisesRegex(ValueError, "samples"):
            benchmark_candidate(
                name="test",
                vocab_size=64000,
                encode=lambda t: [1, 2, 3],
                samples=[],
            )

    def test_select_candidate_missing_domains(self):
        from tepid_h1.data.tokenizer_benchmark import select_candidate
        candidates = [
            {
                "name": "64k",
                "vocab_size": 64000,
                "domains": {"en": {"bytes_per_token": 1.0}},
            },
            {
                "name": "80k",
                "vocab_size": 80000,
                "domains": {"en": {"bytes_per_token": 1.0}},
            },
            {
                "name": "96k",
                "vocab_size": 96000,
                "domains": {"en": {"bytes_per_token": 1.0}},
            },
        ]
        with self.assertRaisesRegex(ValueError, "domains"):
            select_candidate(candidates)

    def test_select_candidate_wrong_count(self):
        from tepid_h1.data.tokenizer_benchmark import select_candidate
        candidates = [
            {
                "name": "64k",
                "vocab_size": 64000,
                "domains": {"en": {"bytes_per_token": 1.0}, "zh": {"bytes_per_token": 1.0}, "code": {"bytes_per_token": 1.0}},
            },
        ]
        with self.assertRaisesRegex(ValueError, "exactly one"):
            select_candidate(candidates)

    def test_cached_tokenize_with_cache(self):
        from tepid_h1.data.tokenizer_benchmark import cached_tokenize
        calls = []
        def encode(text):
            calls.append(text)
            return [1, 2, 3]
        result1, _ = cached_tokenize(encode, "test", name="default")
        result2, _ = cached_tokenize(encode, "test", name="default")
        self.assertEqual(result1, result2)
        self.assertEqual(len(calls), 1)

    def test_cached_tokenize_type_error(self):
        from tepid_h1.data.tokenizer_benchmark import cached_tokenize
        with self.assertRaisesRegex(TypeError, "callable"):
            cached_tokenize("not_callable", "test")

    def test_cached_tokenize_error_wrapping(self):
        from tepid_h1.data.tokenizer_benchmark import cached_tokenize
        def encode(text):
            raise ValueError("tokenization failed")
        with self.assertRaisesRegex(RuntimeError, "tokenization failed"):
            cached_tokenize(encode, "test")


if __name__ == "__main__":
    unittest.main()
