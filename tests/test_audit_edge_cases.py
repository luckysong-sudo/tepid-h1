"""Tests for audit edge cases."""

import json
import tempfile
import unittest
from pathlib import Path

from tepid_h1.data.audit import audit_inventory, load_inventory


class TestAuditEdgeCases(unittest.TestCase):
    """Tests for audit edge cases."""

    def test_license_category_not_in_allowed(self):
        """Test license_category not in ALLOWED_LICENSE_CATEGORIES."""
        inventory = {
            "schema_version": 1,
            "inventory_id": "test",
            "owner": "owner",
            "generated_at": "2026-01-01T00:00:00Z",
            "sources": [
                {
                    "id": "src1",
                    "name": "Source 1",
                    "uri": "repo://src1",
                    "snapshot": "v1",
                    "sha256": "a" * 64,
                    "license_id": "MIT",
                    "license_category": "unknown_category",
                    "commercial_use": True,
                    "rights_evidence": "contract",
                    "languages": ["zh"],
                    "domains": ["general"],
                    "estimated_tokens": 1000,
                    "pii_status": "absent",
                    "quality_status": "accepted",
                }
            ],
            "repository_decontamination": {
                "status": "complete",
                "method": "hash comparison",
                "benchmark_sets": ["heldout"],
                "report_uri": "docs/decontamination.md",
                "completed_at": "2026-01-01T00:00:00Z",
            },
        }
        report = audit_inventory(inventory)
        self.assertFalse(report.passed)
        codes = {f.code for f in report.findings}
        self.assertIn("license_category", codes)

    def test_pii_status_present_blocks(self):
        """Test that pii_status='present' blocks inclusion."""
        inventory = {
            "schema_version": 1,
            "inventory_id": "test",
            "owner": "owner",
            "generated_at": "2026-01-01T00:00:00Z",
            "sources": [
                {
                    "id": "src1",
                    "name": "Source 1",
                    "uri": "repo://src1",
                    "snapshot": "v1",
                    "sha256": "a" * 64,
                    "license_id": "MIT",
                    "license_category": "permissive",
                    "commercial_use": True,
                    "rights_evidence": "contract",
                    "languages": ["zh"],
                    "domains": ["general"],
                    "estimated_tokens": 1000,
                    "pii_status": "present",
                    "quality_status": "accepted",
                }
            ],
            "repository_decontamination": {
                "status": "complete",
                "method": "hash comparison",
                "benchmark_sets": ["heldout"],
                "report_uri": "docs/decontamination.md",
                "completed_at": "2026-01-01T00:00:00Z",
            },
        }
        report = audit_inventory(inventory)
        self.assertFalse(report.passed)
        codes = {f.code for f in report.findings}
        self.assertIn("pii_not_cleared", codes)

    def test_pii_status_removed_without_report(self):
        """Test that pii_status='removed' requires pii_report."""
        inventory = {
            "schema_version": 1,
            "inventory_id": "test",
            "owner": "owner",
            "generated_at": "2026-01-01T00:00:00Z",
            "sources": [
                {
                    "id": "src1",
                    "name": "Source 1",
                    "uri": "repo://src1",
                    "snapshot": "v1",
                    "sha256": "a" * 64,
                    "license_id": "MIT",
                    "license_category": "permissive",
                    "commercial_use": True,
                    "rights_evidence": "contract",
                    "languages": ["zh"],
                    "domains": ["general"],
                    "estimated_tokens": 1000,
                    "pii_status": "removed",
                    # Missing pii_report
                    "quality_status": "accepted",
                }
            ],
            "repository_decontamination": {
                "status": "complete",
                "method": "hash comparison",
                "benchmark_sets": ["heldout"],
                "report_uri": "docs/decontamination.md",
                "completed_at": "2026-01-01T00:00:00Z",
            },
        }
        report = audit_inventory(inventory)
        self.assertFalse(report.passed)
        codes = {f.code for f in report.findings}
        self.assertIn("pii_report", codes)

    def test_decontamination_status_not_complete(self):
        """Test decontamination status validation."""
        inventory = {
            "schema_version": 1,
            "inventory_id": "test",
            "owner": "owner",
            "generated_at": "2026-01-01T00:00:00Z",
            "sources": [
                {
                    "id": "src1",
                    "name": "Source 1",
                    "uri": "repo://src1",
                    "snapshot": "v1",
                    "sha256": "a" * 64,
                    "license_id": "MIT",
                    "license_category": "permissive",
                    "commercial_use": True,
                    "rights_evidence": "contract",
                    "languages": ["zh"],
                    "domains": ["general"],
                    "estimated_tokens": 1000,
                    "pii_status": "absent",
                    "quality_status": "accepted",
                }
            ],
            "repository_decontamination": {
                "status": "in_progress",  # Not complete
                "method": "hash comparison",
                "benchmark_sets": ["heldout"],
                "report_uri": "docs/decontamination.md",
                "completed_at": "2026-01-01T00:00:00Z",
            },
        }
        report = audit_inventory(inventory)
        self.assertFalse(report.passed)
        codes = {f.code for f in report.findings}
        self.assertIn("decontamination_status", codes)

    def test_decontamination_missing_fields(self):
        """Test decontamination missing required fields."""
        inventory = {
            "schema_version": 1,
            "inventory_id": "test",
            "owner": "owner",
            "generated_at": "2026-01-01T00:00:00Z",
            "sources": [
                {
                    "id": "src1",
                    "name": "Source 1",
                    "uri": "repo://src1",
                    "snapshot": "v1",
                    "sha256": "a" * 64,
                    "license_id": "MIT",
                    "license_category": "permissive",
                    "commercial_use": True,
                    "rights_evidence": "contract",
                    "languages": ["zh"],
                    "domains": ["general"],
                    "estimated_tokens": 1000,
                    "pii_status": "absent",
                    "quality_status": "accepted",
                }
            ],
            "repository_decontamination": {
                "status": "complete",
                # Missing method, report_uri, completed_at
                "benchmark_sets": ["heldout"],
            },
        }
        report = audit_inventory(inventory)
        self.assertFalse(report.passed)
        codes = {f.code for f in report.findings}
        self.assertIn("decontamination_field", codes)

    def test_load_inventory_from_file(self):
        """Test loading inventory from a JSON file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "inventory.json"
            path.write_text(json.dumps({
                "schema_version": 1,
                "inventory_id": "test",
                "owner": "owner",
                "generated_at": "2026-01-01T00:00:00Z",
                "sources": [],
                "repository_decontamination": {
                    "status": "complete",
                    "method": "hash",
                    "benchmark_sets": ["heldout"],
                    "report_uri": "docs/decontamination.md",
                    "completed_at": "2026-01-01T00:00:00Z",
                },
            }))
            inventory = load_inventory(path)
            self.assertEqual(inventory["schema_version"], 1)


if __name__ == "__main__":
    unittest.main()
