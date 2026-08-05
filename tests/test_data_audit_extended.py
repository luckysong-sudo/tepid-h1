"""Additional coverage tests for data audit module."""
from __future__ import annotations

import unittest

from tepid_h1.data import audit_inventory
from tepid_h1.data.audit import load_inventory


def valid_inventory() -> dict:
    return {
        "schema_version": 1,
        "inventory_id": "test",
        "owner": "data",
        "generated_at": "2026-07-29T00:00:00Z",
        "sources": [
            {
                "id": "source-1",
                "name": "fixture",
                "uri": "repo://fixture",
                "snapshot": "v1",
                "sha256": "a" * 64,
                "license_id": "CC0-1.0",
                "license_category": "public_domain",
                "commercial_use": True,
                "rights_evidence": "evidence.md",
                "languages": ["zh", "en"],
                "domains": ["text"],
                "estimated_tokens": 123,
                "pii_status": "absent",
                "quality_status": "accepted",
            }
        ],
        "repository_decontamination": {
            "status": "complete",
            "method": "exact and near duplicate",
            "report_uri": "report.md",
            "completed_at": "2026-07-29T00:00:00Z",
            "benchmark_sets": ["heldout"],
        },
    }


class DataAuditExtendedTests(unittest.TestCase):
    """Extended tests for data audit."""

    def test_invalid_schema_version(self):
        inventory = valid_inventory()
        inventory["schema_version"] = 2
        report = audit_inventory(inventory)
        self.assertFalse(report.passed)
        codes = {f.code for f in report.findings}
        self.assertIn("schema_version", codes)

    def test_missing_required_fields(self):
        inventory = valid_inventory()
        del inventory["owner"]
        report = audit_inventory(inventory)
        self.assertFalse(report.passed)
        codes = {f.code for f in report.findings}
        self.assertIn("required_field", codes)

    def test_duplicate_source_ids(self):
        inventory = valid_inventory()
        inventory["sources"].append(dict(inventory["sources"][0]))
        report = audit_inventory(inventory)
        self.assertFalse(report.passed)
        codes = {f.code for f in report.findings}
        self.assertIn("duplicate_source_id", codes)

    def test_unknown_license_category(self):
        inventory = valid_inventory()
        inventory["sources"][0]["license_category"] = "unknown"
        report = audit_inventory(inventory)
        self.assertFalse(report.passed)
        self.assertEqual(report.approved_source_count, 0)

    def test_present_pii(self):
        inventory = valid_inventory()
        inventory["sources"][0]["pii_status"] = "present"
        report = audit_inventory(inventory)
        self.assertFalse(report.passed)
        codes = {f.code for f in report.findings}
        self.assertIn("pii_not_cleared", codes)

    def test_unapproved_license(self):
        inventory = valid_inventory()
        inventory["sources"][0]["license_category"] = "restricted"
        report = audit_inventory(inventory)
        self.assertFalse(report.passed)
        codes = {f.code for f in report.findings}
        self.assertIn("license_not_approved", codes)

    def test_missing_decontamination(self):
        inventory = valid_inventory()
        del inventory["repository_decontamination"]
        report = audit_inventory(inventory)
        self.assertFalse(report.passed)

    def test_decontamination_incomplete(self):
        inventory = valid_inventory()
        inventory["repository_decontamination"]["status"] = "planned"
        report = audit_inventory(inventory)
        self.assertFalse(report.passed)
        codes = {f.code for f in report.findings}
        self.assertIn("decontamination_status", codes)

    def test_empty_benchmark_sets(self):
        inventory = valid_inventory()
        inventory["repository_decontamination"]["benchmark_sets"] = []
        report = audit_inventory(inventory)
        self.assertFalse(report.passed)
        codes = {f.code for f in report.findings}
        self.assertIn("benchmark_sets", codes)

    def test_quality_status_not_accepted(self):
        inventory = valid_inventory()
        inventory["sources"][0]["quality_status"] = "rejected"
        report = audit_inventory(inventory)
        self.assertFalse(report.passed)
        codes = {f.code for f in report.findings}
        self.assertIn("quality_status", codes)

    def test_multiple_sources_all_approved(self):
        inventory = valid_inventory()
        inventory["sources"].append({
            "id": "source-2",
            "name": "fixture2",
            "uri": "repo://fixture2",
            "snapshot": "v1",
            "sha256": "b" * 64,
            "license_id": "MIT",
            "license_category": "permissive",
            "commercial_use": True,
            "rights_evidence": "evidence2.md",
            "languages": ["en"],
            "domains": ["code"],
            "estimated_tokens": 200,
            "pii_status": "absent",
            "quality_status": "accepted",
        })
        report = audit_inventory(inventory)
        self.assertTrue(report.passed)
        self.assertEqual(report.approved_source_count, 2)
        self.assertEqual(report.estimated_tokens, 323)

    def test_mixed_source_approval(self):
        inventory = valid_inventory()
        bad_source = dict(inventory["sources"][0])
        bad_source["id"] = "source-bad"
        bad_source["license_category"] = "prohibited"
        inventory["sources"].append(bad_source)
        report = audit_inventory(inventory)
        self.assertFalse(report.passed)
        self.assertEqual(report.approved_source_count, 1)

    def test_load_inventory_with_path_string(self):
        import json
        import tempfile
        from pathlib import Path

        content = json.dumps(valid_inventory())
        with tempfile.NamedTemporaryFile(suffix=".json", mode="w", delete=False) as f:
            f.write(content)
            temp_path = f.name

        try:
            loaded = load_inventory(temp_path)
            self.assertEqual(loaded["inventory_id"], "test")
        finally:
            Path(temp_path).unlink(missing_ok=True)

    def test_load_inventory_invalid_root(self):
        import tempfile
        from pathlib import Path

        with tempfile.NamedTemporaryFile(suffix=".json", mode="w", delete=False) as f:
            f.write("[1, 2, 3]")
            temp_path = f.name

        try:
            with self.assertRaises(TypeError):
                load_inventory(temp_path)
        finally:
            Path(temp_path).unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
