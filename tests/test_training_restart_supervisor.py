import json
import sys
import tempfile
import unittest
from pathlib import Path

from tepid_h1.distributed.supervisor import (
    TrainingRestartSupervisorConfig,
    run_training_restart_supervisor,
)

_ATTEMPT_SCRIPT = r"""
import json
import os
import sys
from pathlib import Path

root = Path(sys.argv[1])
state = root / "state"
attempt = int(state.read_text()) + 1 if state.exists() else 1
state.write_text(str(attempt))
report = root / "training.json"
temporary = root / "training.partial"
checkpoint = root / "checkpoints" / f"step-{attempt:08d}"
checkpoint.mkdir(parents=True, exist_ok=True)
safety = {
    "atomic_progress_report": True,
    "cross_rank_loss_finite_vote": True,
    "cross_rank_gradient_finite_vote": True,
    "optimizer_step_after_global_finite_vote": True,
    "coordinated_preemption_checkpoint": True,
    "automatic_verified_checkpoint_selection": True,
    "checkpoint_storage_admission_before_write": True,
}
if attempt == 1:
    payload = {
        "schema_version": 1,
        "stage": "M1_350m_distributed_smoke",
        "status": "preempted_runtime_smoke",
        "safety": safety,
        "preemption": {
            "requested": True,
            "checkpoint_published": True,
            "resume_required": True,
        },
        "checkpoints": [str(checkpoint)],
    }
    returncode = 1
else:
    payload = {
        "schema_version": 1,
        "stage": "M1_350m_distributed_smoke",
        "status": "completed_runtime_smoke",
        "safety": safety,
        "checkpoints": [str(checkpoint)],
    }
    returncode = 0
temporary.write_text(json.dumps(payload))
os.replace(temporary, report)
raise SystemExit(returncode)
"""


class TrainingRestartSupervisorTests(unittest.TestCase):
    def test_verified_preemption_restarts_then_completes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            request = root / "preempt.request"
            request.touch()
            report = run_training_restart_supervisor(
                [
                    sys.executable,
                    "-c",
                    _ATTEMPT_SCRIPT,
                    str(root),
                    "m1-train",
                    "--auto-resume",
                    "--report",
                    str(root / "training.json"),
                    "--run-directory",
                    str(root),
                    "--preemption-file",
                    str(request),
                ],
                training_report_path=root / "training.json",
                report_path=root / "supervisor.json",
                attempt_report_directory=root / "attempts",
                preemption_file=request,
                config=TrainingRestartSupervisorConfig(
                    max_preemption_restarts=1,
                    restart_backoff_seconds=0,
                ),
            )

            self.assertEqual(report["status"], "completed")
            self.assertTrue(report["passed"])
            self.assertEqual(report["attempt_count"], 2)
            self.assertEqual(report["preemption_restarts_performed"], 1)
            self.assertEqual(
                report["attempts"][0]["decision"],
                "restart_verified_preemption",
            )
            self.assertFalse(request.exists())
            self.assertEqual(len(list((root / "attempts").glob("attempt-*.json"))), 2)
            self.assertFalse(list(root.glob(".supervisor.json.*.partial")))

    def test_non_preemption_failure_stops_without_restart(self) -> None:
        code = (
            "import json,sys; "
            "open(sys.argv[1], 'w').write(json.dumps({'status':'failed_runtime_smoke'})); "
            "raise SystemExit(2)"
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            report = run_training_restart_supervisor(
                [
                    sys.executable,
                    "-c",
                    code,
                    str(root / "training.json"),
                    "m1-train",
                    "--auto-resume",
                    "--report",
                    str(root / "training.json"),
                    "--run-directory",
                    str(root),
                ],
                training_report_path=root / "training.json",
                report_path=root / "supervisor.json",
                attempt_report_directory=root / "attempts",
                config=TrainingRestartSupervisorConfig(restart_backoff_seconds=0),
            )

        self.assertEqual(report["status"], "failed")
        self.assertEqual(report["attempt_count"], 1)
        self.assertEqual(report["preemption_restarts_performed"], 0)
        self.assertEqual(
            report["attempts"][0]["decision"],
            "stop_non_preemption_failure",
        )

    def test_restart_budget_is_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            report = run_training_restart_supervisor(
                [
                    sys.executable,
                    "-c",
                    _ATTEMPT_SCRIPT,
                    str(root),
                    "m1-train",
                    "--auto-resume",
                    "--report",
                    str(root / "training.json"),
                    "--run-directory",
                    str(root),
                ],
                training_report_path=root / "training.json",
                report_path=root / "supervisor.json",
                attempt_report_directory=root / "attempts",
                config=TrainingRestartSupervisorConfig(
                    max_preemption_restarts=0,
                    restart_backoff_seconds=0,
                ),
            )

        self.assertEqual(report["status"], "restart_budget_exhausted")
        self.assertEqual(report["preemption_restarts_performed"], 0)

    def test_stale_training_report_cannot_authorize_restart(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            training_report = root / "training.json"
            training_report.write_text(json.dumps({"status": "completed_runtime_smoke"}))
            report = run_training_restart_supervisor(
                [
                    sys.executable,
                    "-c",
                    "raise SystemExit(1)",
                    "m1-train",
                    "--auto-resume",
                    "--report",
                    str(training_report),
                    "--run-directory",
                    str(root),
                ],
                training_report_path=training_report,
                report_path=root / "supervisor.json",
                attempt_report_directory=root / "attempts",
                config=TrainingRestartSupervisorConfig(restart_backoff_seconds=0),
            )

        self.assertEqual(report["status"], "failed")
        self.assertEqual(
            report["attempts"][0]["decision"],
            "stop_invalid_or_stale_report",
        )

    def test_preemption_request_symlink_cannot_be_deleted(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "request-target"
            target.touch()
            request = root / "preempt.request"
            request.symlink_to(target)
            report = run_training_restart_supervisor(
                [
                    sys.executable,
                    "-c",
                    _ATTEMPT_SCRIPT,
                    str(root),
                    "m1-train",
                    "--auto-resume",
                    "--report",
                    str(root / "training.json"),
                    "--run-directory",
                    str(root),
                    "--preemption-file",
                    str(request),
                ],
                training_report_path=root / "training.json",
                report_path=root / "supervisor.json",
                attempt_report_directory=root / "attempts",
                preemption_file=request,
                config=TrainingRestartSupervisorConfig(restart_backoff_seconds=0),
            )
            target_preserved = target.is_file()

        self.assertEqual(report["status"], "failed")
        self.assertEqual(
            report["attempts"][0]["decision"],
            "stop_preemption_request_cleanup_error",
        )
        self.assertTrue(target_preserved)

    def test_preemption_request_must_be_inside_run_directory(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run_directory = root / "run"
            request = root / "outside.request"
            with self.assertRaisesRegex(ValueError, "inside the run directory"):
                run_training_restart_supervisor(
                    [
                        sys.executable,
                        "-c",
                        "raise SystemExit(0)",
                        "m1-train",
                        "--auto-resume",
                        "--report",
                        str(root / "training.json"),
                        "--run-directory",
                        str(run_directory),
                        "--preemption-file",
                        str(request),
                    ],
                    training_report_path=root / "training.json",
                    report_path=root / "supervisor.json",
                    attempt_report_directory=root / "attempts",
                    preemption_file=request,
                )


if __name__ == "__main__":
    unittest.main()
