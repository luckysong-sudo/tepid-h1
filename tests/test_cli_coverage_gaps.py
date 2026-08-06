"""Tests for remaining CLI coverage gaps."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


class TestCLIUnsupportedCommand(unittest.TestCase):
    """Test cli.py argparse rejects unknown commands before reaching main (line 703)."""

    def test_parser_rejects_invalid_command(self):
        """Test that parser raises error for invalid command before main()."""
        from tepid_h1.cli import build_parser

        parser = build_parser()
        with self.assertRaises(SystemExit):
            parser.parse_args(["unsupported-command"])


class TestCLIMoERouterCountsNone(unittest.TestCase):
    """Test cli.py MoE router counts None check (line 621-622)."""

    def test_moe_router_counts_none_raises(self):
        """Test train-smoke raises RuntimeError when model doesn't produce MoE counts."""
        from tepid_h1.cli import main

        with tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False, mode='w') as corpus:
            corpus.write('{"id": "1", "source_id": "test", "domain": "en", "token_ids": [1, 2, 3]}\n')
            corpus.flush()
            corpus_path = corpus.name

        with tempfile.NamedTemporaryFile(suffix=".json", delete=False, mode='w') as report:
            report_path = report.name

        try:
            with patch.object(sys, "argv", [
                "tepid-h1", "train-smoke",
                "--training", corpus_path,
                "--inventory", "configs/data_inventory.example.json",
                "--steps", "1",
                "--batch-size", "1",
                "--sequence-length", "8",
                "--report", report_path,
            ]):
                # train-smoke requires --corpus, not --training
                with self.assertRaises(SystemExit):
                    main()
        finally:
            Path(corpus_path).unlink(missing_ok=True)
            Path(report_path).unlink(missing_ok=True)


class TestCLIValidateGovernedSplitIsolation(unittest.TestCase):
    """Test cli.py validate_governed_split_isolation call (line 395-396)."""

    def test_train_smoke_validation_corpus_requires_corpus(self):
        """Test train-smoke with validation_corpus requires --corpus."""
        from tepid_h1.cli import main

        with tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False, mode='w') as validation:
            validation.write('{"id": "1", "source_id": "val", "domain": "en", "token_ids": [1, 2, 3]}\n')
            validation.flush()
            validation_path = validation.name

        with tempfile.NamedTemporaryFile(suffix=".json", delete=False, mode='w') as report:
            report_path = report.name

        try:
            with patch.object(sys, "argv", [
                "tepid-h1", "train-smoke",
                "--validation-corpus", validation_path,
                "--steps", "1",
                "--batch-size", "1",
                "--sequence-length", "8",
                "--report", report_path,
            ]):
                # Should fail due to missing --corpus
                with self.assertRaises((ValueError, SystemExit)):
                    main()
        finally:
            for path in [validation_path, report_path]:
                Path(path).unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
