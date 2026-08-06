"""Tests for decontamination edge cases."""

import tempfile
import unittest

from tepid_h1.data.decontamination import compare_corpora, load_text_records


class TestDecontaminationEdgeCases(unittest.TestCase):
    """Tests for decontamination edge cases."""

    def test_load_text_records_empty_lines(self):
        """Test that empty lines are skipped in text records."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            f.write('{"id": "1", "text": "hello"}\n')
            f.write('\n')  # Empty line
            f.write('{"id": "2", "text": "world"}\n')
            f.flush()
            records = load_text_records(f.name)
        self.assertEqual(len(records), 2)
        self.assertEqual(records[0].record_id, "1")
        self.assertEqual(records[1].record_id, "2")

    def test_load_text_records_empty_text(self):
        """Test that empty text raises ValueError."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            f.write('{"id": "1", "text": ""}\n')
            f.flush()
            with self.assertRaises(ValueError) as ctx:
                load_text_records(f.name)
            self.assertIn("empty text", str(ctx.exception))

    def test_load_text_records_non_string_text(self):
        """Test that non-string text raises TypeError."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            f.write('{"id": "1", "text": 123}\n')
            f.flush()
            with self.assertRaises(TypeError) as ctx:
                load_text_records(f.name)
            self.assertIn("'text'", str(ctx.exception))

    def test_compare_corpora_empty_input(self):
        """Test that empty corpora raise ValueError."""
        with self.assertRaises(ValueError) as ctx:
            compare_corpora((), ())
        self.assertIn("empty", str(ctx.exception))

    def test_compare_corpora_validation(self):
        """Test ngram_size and threshold validation."""
        records = [
            type("TextRecord", (), {"record_id": "1", "text": "hello"})()
        ]
        with self.assertRaises(ValueError):
            compare_corpora(records, records, ngram_size=0)
        with self.assertRaises(ValueError):
            compare_corpora(records, records, similarity_threshold=0.0)
        with self.assertRaises(ValueError):
            compare_corpora(records, records, similarity_threshold=1.1)

    def test_file_sha256(self):
        """Test file SHA-256 computation."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write("test content")
            f.flush()
            from tepid_h1.data.decontamination import file_sha256
            digest = file_sha256(f.name)
            self.assertEqual(len(digest), 64)  # SHA-256 produces 64 hex chars


if __name__ == "__main__":
    unittest.main()
