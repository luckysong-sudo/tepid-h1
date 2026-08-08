"""Test cli.py line 396 coverage - validate_governed_split_isolation call."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

from tepid_h1.cli import main
from tepid_h1.data.decontamination import file_sha256


class TestCliLine396Coverage(unittest.TestCase):
    """Test that line 396 (validate_governed_split_isolation) is covered."""

    def test_train_smoke_with_both_corpora_triggers_validation(self):
        """Test train-smoke with valid corpora and inventory covers line 396."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            corpus_path = tmpdir / "training.jsonl"
            inventory_path = tmpdir / "inventory.json"
            validation_path = tmpdir / "validation.jsonl"
            report_path = tmpdir / "report.json"

            # Create corpora with enough token_ids for sequence_length=8
            corpus_path.write_text(
                '{"id": "1", "source_id": "train", "domain": "en", '
                '"token_ids": [1, 2, 3, 4, 5, 6, 7, 8]}\n'
            )
            validation_path.write_text(
                '{"id": "2", "source_id": "val", "domain": "en", '
                '"token_ids": [9, 10, 11, 12, 13, 14, 15, 16]}\n'
            )

            # Get actual SHA-256 hashes
            corpus_hash = file_sha256(corpus_path)
            validation_hash = file_sha256(validation_path)

            # Create valid inventory
            inventory_path.write_text(
                json.dumps({
                    "schema_version": 1,
                    "inventory_id": "test-inv",
                    "owner": "test-owner",
                    "generated_at": "2026-01-01T00:00:00Z",
                    "sources": [
                        {
                            "id": "train",
                            "name": "Train",
                            "uri": "repo://train",
                            "snapshot": "v1",
                            "sha256": corpus_hash,
                            "license_id": "MIT",
                            "license_category": "permissive",
                            "commercial_use": True,
                            "rights_evidence": "contract",
                            "languages": ["en"],
                            "domains": ["general"],
                            "estimated_tokens": 1000,
                            "pii_status": "absent",
                            "quality_status": "accepted",
                        },
                        {
                            "id": "val",
                            "name": "Val",
                            "uri": "repo://val",
                            "snapshot": "v1",
                            "sha256": validation_hash,
                            "license_id": "MIT",
                            "license_category": "permissive",
                            "commercial_use": True,
                            "rights_evidence": "contract",
                            "languages": ["en"],
                            "domains": ["general"],
                            "estimated_tokens": 500,
                            "pii_status": "absent",
                            "quality_status": "accepted",
                        },
                    ],
                    "repository_decontamination": {
                        "status": "complete",
                        "method": "hash comparison",
                        "benchmark_sets": ["heldout"],
                        "report_uri": "docs/decontamination.md",
                        "completed_at": "2026-01-01T00:00:00Z",
                    },
                })
            )

            old_argv = sys.argv
            try:
                sys.argv = [
                    "tepid-h1",
                    "train-smoke",
                    "--corpus",
                    str(corpus_path),
                    "--validation-corpus",
                    str(validation_path),
                    "--inventory",
                    str(inventory_path),
                    "--steps",
                    "1",
                    "--batch-size",
                    "1",
                    "--sequence-length",
                    "8",
                    "--report",
                    str(report_path),
                ]
                result = main()
                self.assertEqual(result, 0)
                self.assertTrue(report_path.exists())
            finally:
                sys.argv = old_argv


if __name__ == "__main__":
    unittest.main()
