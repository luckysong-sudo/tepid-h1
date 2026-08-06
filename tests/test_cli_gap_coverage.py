"""Tests for cli.py tokenizer-benchmark, train-smoke validation, and __main__ entry."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

try:
    import torch
except ImportError:
    torch = None

_PROJECT_ROOT = Path(__file__).resolve().parents[1]


class TestCLITokenizerBenchmark(unittest.TestCase):
    """Test cli.py tokenizer-benchmark command path (lines 261-289)."""

    @unittest.skipIf(torch is None, "PyTorch not installed")
    def test_tokenizer_benchmark_command(self):
        """Test tokenizer-benchmark command with valid inputs."""
        from tepid_h1.cli import build_parser

        parser = build_parser()
        with tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False) as corpus:
            corpus.write(b'{"text": "hello world", "domain": "en"}\n')
            corpus_path = Path(corpus.name)

        try:
            # Test that parser accepts the arguments
            args = parser.parse_args([
                "tokenizer-benchmark",
                "--corpus", str(corpus_path),
                "--candidate", "64000=/fake/path.json",
            ])
            self.assertEqual(args.command, "tokenizer-benchmark")
            self.assertEqual(args.corpus, corpus_path)
            self.assertEqual(len(args.candidate), 1)
        finally:
            corpus_path.unlink(missing_ok=True)

    def test_tokenizer_benchmark_requires_corpus(self):
        """Test tokenizer-benchmark requires --corpus argument."""
        from tepid_h1.cli import build_parser

        parser = build_parser()
        with self.assertRaises(SystemExit):
            parser.parse_args(["tokenizer-benchmark"])


class TestCLITrainSmokeValidation(unittest.TestCase):
    """Test cli.py train-smoke with validation_corpus path (line 396)."""

    @unittest.skipIf(torch is None, "PyTorch not installed")
    def test_train_smoke_validation_corpus(self):
        """Test train-smoke with validation_corpus argument."""
        from tepid_h1.cli import build_parser

        parser = build_parser()
        with tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False) as corpus:
            corpus.write(b'{"text": "hello", "domain": "en"}\n')
            corpus_path = Path(corpus.name)
        with tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False) as validation:
            validation.write(b'{"text": "world", "domain": "en"}\n')
            validation_path = Path(validation.name)

        try:
            args = parser.parse_args([
                "train-smoke",
                "--corpus", str(corpus_path),
                "--validation-corpus", str(validation_path),
            ])
            self.assertEqual(args.command, "train-smoke")
            self.assertIsNotNone(args.corpus)
            self.assertIsNotNone(args.validation_corpus)
        finally:
            corpus_path.unlink(missing_ok=True)
            validation_path.unlink(missing_ok=True)


class TestCLIUnsupportedCommand(unittest.TestCase):
    """Test cli.py unsupported command handling."""

    def test_unsupported_command_raises_system_exit(self):
        """Test that unsupported command raises SystemExit via argparse."""
        from tepid_h1.cli import build_parser

        parser = build_parser()
        with self.assertRaises(SystemExit):
            parser.parse_args(["unsupported-command"])


class TestCLIMainEntry(unittest.TestCase):
    """Test cli.py __main__ entry point (line 707)."""

    def test_main_callable(self):
        """Test main() function is callable."""
        from tepid_h1.cli import main

        self.assertTrue(callable(main))

    def test_main_entry_version(self):
        """Test main() with --version exits cleanly."""
        from tepid_h1.cli import main

        old_argv = sys.argv
        try:
            sys.argv = ["tepid-h1", "--version"]
            with self.assertRaises(SystemExit) as ctx:
                main()
            self.assertEqual(ctx.exception.code, 0)
        finally:
            sys.argv = old_argv

    def test_main_entry_help(self):
        """Test main() with --help exits cleanly."""
        from tepid_h1.cli import main

        old_argv = sys.argv
        try:
            sys.argv = ["tepid-h1", "--help"]
            with self.assertRaises(SystemExit) as ctx:
                main()
            self.assertEqual(ctx.exception.code, 0)
        finally:
            sys.argv = old_argv


class TestCLIMoEBalanceReport(unittest.TestCase):
    """Test cli.py moe-balance-report command (line 622)."""

    @unittest.skipIf(torch is None, "PyTorch not installed")
    def test_moe_balance_report_command(self):
        """Test moe-balance-report command with valid inputs."""
        from tepid_h1.cli import build_parser

        parser = build_parser()
        args = parser.parse_args([
            "moe-balance-report",
            "--report", "/tmp/moe_report.json",
        ])
        self.assertEqual(args.command, "moe-balance-report")


class TestCLIWritePayload(unittest.TestCase):
    """Test cli.py _write_payload function."""

    def test_write_payload_to_file(self):
        """Test _write_payload writes to file."""
        from tepid_h1.cli import _write_payload

        payload = {"test": "data", "schema_version": 1}

        with tempfile.NamedTemporaryFile(suffix=".json", delete=False, mode="w") as f:
            report_path = Path(f.name)

        try:
            _write_payload(payload, report_path)
            content = report_path.read_text(encoding="utf-8")
            self.assertIn("test", content)
            self.assertIn("data", content)
        finally:
            report_path.unlink(missing_ok=True)

    def test_write_payload_stdout(self):
        """Test _write_payload prints to stdout when no report path."""
        from tepid_h1.cli import _write_payload

        payload = {"test": "data"}
        # Should not raise
        _write_payload(payload, None)


if __name__ == "__main__":
    unittest.main()
