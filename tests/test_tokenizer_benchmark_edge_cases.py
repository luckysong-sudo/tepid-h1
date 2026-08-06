"""Tests for tokenizer benchmark edge cases."""

import tempfile
import unittest

from tepid_h1.data.tokenizer_benchmark import load_corpus


class TestTokenizerBenchmarkEdgeCases(unittest.TestCase):
    """Tests for tokenizer benchmark edge cases."""

    def test_load_corpus_empty_lines(self):
        """Test that empty lines are skipped."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            f.write('{"text": "hello", "domain": "zh"}\n')
            f.write('\n')  # Empty line
            f.write('{"text": "world", "domain": "en"}\n')
            f.write('{"text": "code", "domain": "code"}\n')  # Need all domains
            f.flush()
            samples = load_corpus(f.name)
        self.assertEqual(len(samples), 3)

    def test_load_corpus_missing_text(self):
        """Test that missing text field raises TypeError."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            f.write('{"domain": "zh"}\n')
            f.flush()
            with self.assertRaises(TypeError) as ctx:
                load_corpus(f.name)
            self.assertIn("'text'", str(ctx.exception))

    def test_load_corpus_invalid_domain(self):
        """Test that invalid domain raises ValueError."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            f.write('{"text": "hello", "domain": "unknown"}\n')
            f.write('{"text": "world", "domain": "zh"}\n')
            f.write('{"text": "code", "domain": "code"}\n')
            f.flush()
            with self.assertRaises(ValueError) as ctx:
                load_corpus(f.name)
            self.assertIn("domain", str(ctx.exception))

    def test_load_corpus_invalid_json(self):
        """Test that invalid JSON raises ValueError."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            f.write('not json\n')
            f.flush()
            with self.assertRaises(ValueError) as ctx:
                load_corpus(f.name)
            self.assertIn("JSON", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
