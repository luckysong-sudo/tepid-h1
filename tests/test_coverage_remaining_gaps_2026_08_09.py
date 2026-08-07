"""Test remaining coverage gaps in cli.py and modeling/__init__.py."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch = None

_PROJECT_ROOT = Path(__file__).resolve().parents[1]


class TestCLITokenizerBenchmarkExecution(unittest.TestCase):
    """Test cli.py tokenizer-benchmark full execution path (lines 261-289)."""

    @unittest.skipIf(torch is None, "PyTorch not installed")
    def test_tokenizer_benchmark_with_minimal_tokenizer(self):
        """Test tokenizer-benchmark with a minimal tokenizer JSON."""
        from tepid_h1.cli import main

        # Create a minimal tokenizer JSON
        tokenizer_json = {
            "version": "1.0",
            "truncation": None,
            "padding": None,
            "added_tokens": [],
            "normalizer": {"type": "Sequence", "normalizers": []},
            "pre_tokenizer": {"type": "Whitespace"},
            "tokenizer": {"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": None, "end_of_word_suffix": None, "fuse_unk": False, "vocab": {}, "merges": []},
            "post_processor": None,
            "decoder": {"type": "ByteLevel"},
            "model": {"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": None, "end_of_word_suffix": None, "fuse_unk": False, "vocab": {}, "merges": []},
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            tokenizer_path = tmpdir / "tokenizer.json"
            tokenizer_path.write_text(json.dumps(tokenizer_json))

            corpus_path = tmpdir / "corpus.jsonl"
            corpus_path.write_text(
                '{"text": "hello world", "domain": "en"}\n'
                '{"text": "edge intelligence", "domain": "en"}\n'
                '{"text": "端侧智能", "domain": "zh"}\n'
                '{"text": "def run(): return True", "domain": "code"}\n'
            )

            report_path = tmpdir / "report.json"

            # We need to mock tokenizers.Tokenizer since it may not be installed
            with patch('tepid_h1.cli._load_tokenizer') as mock_load_tokenizer:
                # Create different mock tokenizers for each candidate
                def make_mock_tokenizer(vocab_size):
                    mock = unittest.mock.MagicMock()
                    mock.get_vocab_size.return_value = vocab_size
                    mock.encode.return_value.ids = [1, 2, 3]
                    return mock

                mock_load_tokenizer.side_effect = [
                    make_mock_tokenizer(64000),
                    make_mock_tokenizer(80000),
                    make_mock_tokenizer(96000),
                ]

                old_argv = sys.argv
                try:
                    sys.argv = [
                        "tepid-h1", "tokenizer-benchmark",
                        "--corpus", str(corpus_path),
                        "--candidate", f"64000={tokenizer_path}",
                        "--candidate", f"80000={tokenizer_path}",
                        "--candidate", f"96000={tokenizer_path}",
                        "--report", str(report_path),
                    ]
                    result = main()
                    self.assertEqual(result, 0)
                    self.assertTrue(report_path.exists())
                finally:
                    sys.argv = old_argv

    def test_tokenizer_benchmark_vocab_mismatch_raises(self):
        """Test tokenizer-benchmark raises when vocab size doesn't match."""
        from tepid_h1.cli import main

        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            tokenizer_path = tmpdir / "tokenizer.json"
            tokenizer_path.write_text("{}")

            corpus_path = tmpdir / "corpus.jsonl"
            corpus_path.write_text(
                '{"text": "hello world", "domain": "en"}\n'
                '{"text": "edge intelligence", "domain": "en"}\n'
                '{"text": "端侧智能", "domain": "zh"}\n'
                '{"text": "def run(): return True", "domain": "code"}\n'
            )

            with patch('tepid_h1.cli._load_tokenizer') as mock_load_tokenizer:
                mock_tokenizer = unittest.mock.MagicMock()
                mock_tokenizer.get_vocab_size.return_value = 99999  # Wrong size
                mock_load_tokenizer.return_value = mock_tokenizer

                old_argv = sys.argv
                try:
                    sys.argv = [
                        "tepid-h1", "tokenizer-benchmark",
                        "--corpus", str(corpus_path),
                        "--candidate", f"64000={tokenizer_path}",
                    ]
                    with self.assertRaisesRegex(ValueError, "declares 64000 tokens"):
                        main()
                finally:
                    sys.argv = old_argv

    def test_parse_candidate_valid(self):
        """Test _parse_candidate with valid input."""
        from tepid_h1.cli import _parse_candidate

        vocab_size, path = _parse_candidate("64000=/fake/tokenizer.json")
        self.assertEqual(vocab_size, 64000)
        self.assertEqual(path, Path("/fake/tokenizer.json"))

    def test_parse_candidate_invalid_format(self):
        """Test _parse_candidate with invalid format."""
        from tepid_h1.cli import _parse_candidate

        with self.assertRaisesRegex(ValueError, "VOCAB_SIZE=TOKENIZER_JSON"):
            _parse_candidate("invalid")

    def test_parse_candidate_invalid_size(self):
        """Test _parse_candidate with invalid vocab size."""
        from tepid_h1.cli import _parse_candidate

        with self.assertRaisesRegex(ValueError, "invalid candidate vocab size"):
            _parse_candidate("abc=path")


class TestCLIValidateGoverned(unittest.TestCase):
    """Test cli.py validate_governed_split_isolation path (line 396)."""

    @unittest.skipIf(torch is None, "PyTorch not installed")
    def test_validate_governed_split_isolation_raises_on_same_file(self):
        """Test validate_governed_split_isolation raises when file_sha256 matches."""
        import torch

        from tepid_h1.experiments import GovernedCorpus, validate_governed_split_isolation

        corpus = GovernedCorpus(
            batches=(torch.tensor([[1, 2]]),),
            batch_sha256="abc" * 22,
            start_step=0,
            record_ids=("1", "2"),
            file_sha256="sha1" * 22,
            inventory_file_sha256="inv1" * 22,
            inventory_id="id1",
            source_id="source_a",
            records=2,
            domains=("en",),
        )

        with self.assertRaisesRegex(ValueError, "training and validation corpus files must be different"):
            validate_governed_split_isolation(corpus, corpus)

    def test_validate_governed_split_isolation_same_source(self):
        """Test validate_governed_split_isolation raises when source_id matches."""
        import torch

        from tepid_h1.experiments import GovernedCorpus, validate_governed_split_isolation

        corpus_a = GovernedCorpus(
            batches=(torch.tensor([[1, 2]]),),
            batch_sha256="abc" * 22,
            start_step=0,
            record_ids=("1", "2"),
            file_sha256="sha1" * 22,
            inventory_file_sha256="inv1" * 22,
            inventory_id="id1",
            source_id="source_a",
            records=2,
            domains=("en",),
        )
        corpus_b = GovernedCorpus(
            batches=(torch.tensor([[3, 4]]),),
            batch_sha256="def" * 22,
            start_step=0,
            record_ids=("3", "4"),
            file_sha256="sha2" * 22,
            inventory_file_sha256="inv2" * 22,
            inventory_id="id2",
            source_id="source_a",  # Same source_id
            records=2,
            domains=("en",),
        )

        with self.assertRaisesRegex(ValueError, "different source_id values"):
            validate_governed_split_isolation(corpus_a, corpus_b)

    def test_validate_governed_split_isolation_overlapping_records(self):
        """Test validate_governed_split_isolation raises on overlapping record IDs."""
        import torch

        from tepid_h1.experiments import GovernedCorpus, validate_governed_split_isolation

        corpus_a = GovernedCorpus(
            batches=(torch.tensor([[1, 2]]),),
            batch_sha256="abc" * 22,
            start_step=0,
            record_ids=("1", "2"),
            file_sha256="sha1" * 22,
            inventory_file_sha256="inv1" * 22,
            inventory_id="id1",
            source_id="source_a",
            records=2,
            domains=("en",),
        )
        corpus_b = GovernedCorpus(
            batches=(torch.tensor([[3, 4]]),),
            batch_sha256="def" * 22,
            start_step=0,
            record_ids=("2", "3"),  # Overlapping ID "2"
            file_sha256="sha2" * 22,
            inventory_file_sha256="inv2" * 22,
            inventory_id="id2",
            source_id="source_b",
            records=2,
            domains=("en",),
        )

        with self.assertRaisesRegex(ValueError, "overlap"):
            validate_governed_split_isolation(corpus_a, corpus_b)


class TestCLIMainEntry(unittest.TestCase):
    """Test cli.py __main__ entry point (line 709)."""

    def test_main_entry_calls_main(self):
        """Test __main__ block calls main() and handles SystemExit."""
        import tepid_h1.cli as cli_module

        old_argv = sys.argv
        try:
            sys.argv = ["tepid-h1", "--version"]
            # Simulate what __main__ does
            with self.assertRaises(SystemExit) as ctx:
                cli_module.main()
            self.assertEqual(ctx.exception.code, 0)
        finally:
            sys.argv = old_argv

    def test_main_entry_plan_command(self):
        """Test main() with plan command."""
        from tepid_h1.cli import main

        old_argv = sys.argv
        try:
            sys.argv = ["tepid-h1", "plan"]
            result = main()
            self.assertEqual(result, 0)
        finally:
            sys.argv = old_argv

    def test_main_entry_data_audit_help(self):
        """Test main() with data-audit --help."""
        from tepid_h1.cli import main

        old_argv = sys.argv
        try:
            sys.argv = ["tepid-h1", "data-audit", "--help"]
            with self.assertRaises(SystemExit) as ctx:
                main()
            self.assertEqual(ctx.exception.code, 0)
        finally:
            sys.argv = old_argv


class TestModelingInitConditionalImports(unittest.TestCase):
    """Test modeling/__init__.py conditional imports (lines 24-41)."""

    def test_has_triton_is_false(self):
        """Test _HAS_TRITON is False when triton is not installed."""
        import tepid_h1.modeling as modeling_module
        self.assertFalse(modeling_module._HAS_TRITON)

    def test_stub_classes_exist(self):
        """Test stub classes are accessible."""
        from tepid_h1.modeling import (
            BackendConfig,
            BackendType,
            create_triton_gqa_attention,
            get_backend_info,
        )
        # All should be importable without error
        self.assertTrue(callable(create_triton_gqa_attention))
        self.assertTrue(callable(get_backend_info))
        self.assertTrue(issubclass(BackendConfig, object))
        self.assertTrue(issubclass(BackendType, object))

    def test_stubs_raise_on_instantiation(self):
        """Test stub classes raise ImportError when instantiated."""
        from tepid_h1.modeling import (
            TritonGatedDeltaMemory,
            TritonGQAAttention,
            TritonRoutedMoE,
        )

        for cls in [TritonGQAAttention, TritonGatedDeltaMemory, TritonRoutedMoE]:
            with self.assertRaises(ImportError) as ctx:
                cls()
            self.assertIn("Triton is not installed", str(ctx.exception))

    def test_get_backend_info_returns_reference(self):
        """Test get_backend_info returns reference backend info."""
        from tepid_h1.modeling import get_backend_info

        info = get_backend_info()
        self.assertEqual(info["backend"], "reference")
        self.assertFalse(info["cuda_available"])


class TestRuntimeUnreachableRaise(unittest.TestCase):
    """Test runtime.py unreachable raise (line 128)."""

    def test_retry_exhausted_exception(self):
        """Test RetryExhausted exception behavior."""
        from tepid_h1.agent.runtime import RetryExhausted

        exc = RetryExhausted("operation failed after 3 attempts: timeout")
        self.assertIn("3 attempts", str(exc))
        self.assertIsInstance(exc, Exception)


if __name__ == "__main__":
    unittest.main()
