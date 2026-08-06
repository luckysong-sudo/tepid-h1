"""Tests for data audit pii_status edge cases."""
import unittest

from tepid_h1.data.audit import audit_inventory


class TestDataAuditPiiStatusEdgeCases(unittest.TestCase):
    """Tests for data audit PII status edge cases."""

    def _make_inventory(self, pii_status="absent"):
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
                    "languages": ["en"],
                    "domains": ["text"],
                    "estimated_tokens": 123,
                    "pii_status": pii_status,
                    "quality_status": "accepted",
                }
            ],
            "repository_decontamination": {
                "status": "complete",
                "method": "exact",
                "report_uri": "report.md",
                "completed_at": "2026-07-29T00:00:00Z",
                "benchmark_sets": ["heldout"],
            },
        }

    def test_pii_status_not_in_allowed_values(self):
        """Test that invalid pii_status raises error."""
        inventory = self._make_inventory(pii_status="invalid_status")
        report = audit_inventory(inventory)
        codes = [finding.code for finding in report.findings if finding.severity == "error"]
        self.assertIn("pii_status", codes)

    def test_pii_status_present_blocks_inclusion(self):
        """Test that pii_status='present' blocks inclusion."""
        inventory = self._make_inventory(pii_status="present")
        report = audit_inventory(inventory)
        codes = [finding.code for finding in report.findings if finding.severity == "error"]
        self.assertIn("pii_not_cleared", codes)

    def test_pii_status_unassessed_blocks_inclusion(self):
        """Test that pii_status='unassessed' blocks inclusion."""
        inventory = self._make_inventory(pii_status="unassessed")
        report = audit_inventory(inventory)
        codes = [finding.code for finding in report.findings if finding.severity == "error"]
        self.assertIn("pii_not_cleared", codes)

    def test_pii_status_removed_without_report_blocks(self):
        """Test that pii_status='removed' without pii_report blocks."""
        inventory = self._make_inventory(pii_status="removed")
        report = audit_inventory(inventory)
        codes = [finding.code for finding in report.findings if finding.severity == "error"]
        self.assertIn("pii_report", codes)

    def test_pii_status_removed_with_report_passes(self):
        """Test that pii_status='removed' with pii_report passes."""
        inventory = self._make_inventory(pii_status="removed")
        inventory["sources"][0]["pii_report"] = "pii_report.md"
        report = audit_inventory(inventory)
        # Should not have pii_not_cleared or pii_report errors
        error_codes = [finding.code for finding in report.findings if finding.severity == "error"]
        self.assertNotIn("pii_not_cleared", error_codes)
        self.assertNotIn("pii_report", error_codes)

    def test_pii_status_absent_passes(self):
        """Test that pii_status='absent' passes."""
        inventory = self._make_inventory(pii_status="absent")
        report = audit_inventory(inventory)
        error_codes = [finding.code for finding in report.findings if finding.severity == "error"]
        self.assertNotIn("pii_not_cleared", error_codes)
        self.assertNotIn("pii_report", error_codes)
