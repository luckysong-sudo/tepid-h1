import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tepid_h1.qualification import (
    REQUIRED_STORAGE_DRILLS,
    StorageFaultQualificationConfig,
    run_storage_fault_qualification,
)


class StorageFaultQualificationTests(unittest.TestCase):
    def test_config_rejects_ambiguous_storage_identity(self) -> None:
        with self.assertRaisesRegex(ValueError, "storage_label"):
            StorageFaultQualificationConfig(storage_label="")
        with self.assertRaisesRegex(ValueError, "environment_scope"):
            StorageFaultQualificationConfig(
                storage_label="test",
                environment_scope="production",
            )

    def test_all_host_fault_drills_pass_and_workspace_is_removed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            parent = Path(directory)
            report = run_storage_fault_qualification(
                StorageFaultQualificationConfig(storage_label="host-test"),
                work_root=parent / "run",
                archive_work_root=parent / "archive",
            )

            self.assertTrue(report["passed"])
            self.assertEqual(report["passed_drill_count"], len(REQUIRED_STORAGE_DRILLS))
            self.assertEqual(set(report["checks"]), set(REQUIRED_STORAGE_DRILLS))
            self.assertTrue(all(check["passed"] for check in report["checks"].values()))
            self.assertFalse(report["environment"]["target_storage_evidence"])
            self.assertTrue(report["storage"]["cleanup_passed"])
            self.assertFalse(report["storage"]["workspace_retained"])
            self.assertEqual(list((parent / "run").iterdir()), [])
            self.assertEqual(list((parent / "archive").iterdir()), [])

    def test_keep_artifacts_reports_both_isolated_workspaces(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            report = run_storage_fault_qualification(
                StorageFaultQualificationConfig(
                    storage_label="retained-test",
                    keep_artifacts=True,
                ),
                work_root=Path(directory) / "run",
                archive_work_root=Path(directory) / "archive",
            )

            storage = report["storage"]
            self.assertTrue(report["passed"])
            self.assertTrue(storage["workspace_retained"])
            self.assertTrue(Path(storage["run_workspace"]).is_dir())
            self.assertTrue(Path(storage["archive_workspace"]).is_dir())

    def test_cli_writes_machine_readable_host_evidence(self) -> None:
        from tepid_h1.cli import main

        with tempfile.TemporaryDirectory() as directory:
            report_path = Path(directory) / "storage-drills.json"
            argv = [
                "tepid-h1",
                "m1-storage-drill",
                "--storage-label",
                "cli-host-test",
                "--report",
                str(report_path),
            ]
            with patch("sys.argv", argv), patch("builtins.print"):
                result = main()

            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(result, 0)
            self.assertEqual(report["stage"], "M1_storage_fault_qualification")
            self.assertEqual(report["passed_drill_count"], len(REQUIRED_STORAGE_DRILLS))


if __name__ == "__main__":
    unittest.main()
