import json
import os
import signal
import subprocess
import sys
import tempfile
import unittest
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from tepid_h1.storage import (
    M1SoakSupervisorConfig,
    run_m1_soak_supervisor,
)
from tepid_h1.storage.soak import (
    _capture_process_identity,
    _joint_soak_lock,
    _payload_sha256,
    _storage_command,
    _training_workload_sha256,
)
from tepid_h1.storage.supervisor import sample_training_heartbeat

_TRAINING_PROCESS = r"""
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

root = Path(sys.argv[1])
mode = sys.argv[2]
training_report = root / "training.json"
supervisor_report = root / "training-supervisor.json"

def publish(path, payload):
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(payload), encoding="utf-8")
    os.replace(temporary, path)

if mode == "no-heartbeat":
    time.sleep(30)
    raise SystemExit(0)
if mode == "early-exit":
    raise SystemExit(2)

safety = {
    "atomic_progress_report": True,
    "cross_rank_loss_finite_vote": True,
    "cross_rank_gradient_finite_vote": True,
    "optimizer_step_after_global_finite_vote": True,
    "coordinated_preemption_checkpoint": True,
    "automatic_verified_checkpoint_selection": True,
    "checkpoint_storage_admission_before_write": True,
}
heartbeat = {
    "schema_version": 1,
    "stage": "M1_350m_distributed_smoke",
    "status": "running",
    "runtime_executed": True,
    "generated_at": datetime.now(timezone.utc).isoformat(),
    "config": {
        "architecture": "hybrid",
        "delta_backend": "fla-gdn2",
        "model_variant": "350m",
        "strategy": "fsdp",
        "dtype": "bfloat16",
        "sequence_length": 512,
        "micro_batch_size": 1,
        "gradient_accumulation_steps": 8,
        "total_steps": 100,
        "checkpoint_every_steps": 10,
        "storage_gc_every_steps": 10,
        "qualification_id": "joint-soak-test",
        "code_revision": "0123456789abcdef",
    },
    "distributed": {
        "backend": "nccl",
        "world_size": 2,
        "device": "cuda:0",
        "multi_process_evidence": True,
    },
    "data": {"manifest_content_sha256": "b" * 64},
    "progress": {"current_global_step": 1},
    "safety": safety,
}
publish(training_report, heartbeat)
if mode == "hang":
    time.sleep(30)
    raise SystemExit(0)
if mode == "training-failure":
    time.sleep(0.15)
    publish(training_report, {**heartbeat, "status": "failed_runtime_smoke"})
    publish(
        supervisor_report,
        {
            "schema_version": 1,
            "stage": "M1_training_restart_supervisor",
            "status": "failed",
            "passed": False,
        },
    )
    raise SystemExit(2)

if mode == "invalid-json":
    time.sleep(0.3)
    publish(
        training_report,
        {
            **heartbeat,
            "status": "completed_runtime_smoke",
            "generated_at": datetime.now(timezone.utc).isoformat(),
        },
    )
    supervisor_report.write_text("{", encoding="utf-8")
    raise SystemExit(0)

time.sleep(0.3)
publish(
    training_report,
    {
        **heartbeat,
        "status": "completed_runtime_smoke",
        "generated_at": datetime.now(timezone.utc).isoformat(),
    },
)
publish(
    supervisor_report,
    {
        "schema_version": 1,
        "stage": "M1_training_restart_supervisor",
        "status": "completed",
        "passed": True,
    },
)
"""

_STORAGE_PROCESS = r"""
import json
import os
import sys
import time
from pathlib import Path

report = Path(sys.argv[1])
mode = sys.argv[2]
if mode == "hang":
    time.sleep(30)
    raise SystemExit(0)
temporary = report.with_suffix(".partial")
temporary.write_text(
    json.dumps(
        {
            "schema_version": 1,
            "stage": "M1_storage_supervisor",
            "status": "completed",
            "qualification_passed": False,
        }
    ),
    encoding="utf-8",
)
os.replace(temporary, report)
"""


class M1SoakSupervisorTests(unittest.TestCase):
    def _command(
        self,
        root: Path,
        mode: str = "success",
        *,
        attempt_directory: str = "attempts",
    ) -> list[str]:
        training_report = root / "training.json"
        supervisor_report = root / "training-supervisor.json"
        preemption_file = root / "preemption.request"
        return [
            sys.executable,
            "-c",
            _TRAINING_PROCESS,
            str(root),
            mode,
            "m1-train-supervise",
            "--training-report",
            str(training_report),
            "--report",
            str(supervisor_report),
            "--attempt-report-directory",
            str(root / attempt_directory),
            "--preemption-file",
            str(preemption_file),
            "--",
            "m1-train",
            "--auto-resume",
            "--report",
            str(training_report),
            "--run-directory",
            str(root),
            "--architecture",
            "hybrid",
            "--delta-backend",
            "fla-gdn2",
            "--qualification-id",
            "joint-soak-test",
            "--code-revision",
            "0123456789abcdef",
            "--peak-flops-per-device",
            "312000000000000",
            "--model-variant",
            "350m",
            "--strategy",
            "fsdp",
            "--backend",
            "nccl",
            "--dtype",
            "bfloat16",
            "--steps",
            "100",
            "--total-steps",
            "100",
            "--sequence-length",
            "512",
            "--micro-batch-size",
            "1",
            "--gradient-accumulation-steps",
            "8",
            "--checkpoint-every-steps",
            "10",
            "--storage-gc-every-steps",
            "10",
            "--preemption-file",
            str(preemption_file),
        ]

    def _config(self, *, duration_seconds: float = 5) -> M1SoakSupervisorConfig:
        return M1SoakSupervisorConfig(
            duration_seconds=duration_seconds,
            poll_interval_seconds=1,
            training_heartbeat_timeout_seconds=5,
            training_ready_timeout_seconds=2,
            monitor_interval_seconds=0.02,
            coincident_exit_grace_seconds=2,
            post_storage_training_timeout_seconds=2,
            shutdown_grace_seconds=0.2,
            archive_namespace="joint-test",
        )

    def _running_training_payload(self) -> dict:
        return {
            "schema_version": 1,
            "stage": "M1_350m_distributed_smoke",
            "status": "running",
            "runtime_executed": True,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "config": {
                "architecture": "hybrid",
                "delta_backend": "fla-gdn2",
                "model_variant": "350m",
                "strategy": "fsdp",
                "dtype": "bfloat16",
                "sequence_length": 512,
                "micro_batch_size": 1,
                "gradient_accumulation_steps": 8,
                "total_steps": 100,
                "checkpoint_every_steps": 10,
                "storage_gc_every_steps": 10,
                "qualification_id": "joint-soak-test",
                "code_revision": "0123456789abcdef",
            },
            "distributed": {
                "backend": "nccl",
                "world_size": 2,
                "device": "cuda:0",
                "multi_process_evidence": True,
            },
            "data": {"manifest_content_sha256": "b" * 64},
            "progress": {"current_global_step": 1},
            "safety": {
                "atomic_progress_report": True,
                "cross_rank_loss_finite_vote": True,
                "cross_rank_gradient_finite_vote": True,
                "optimizer_step_after_global_finite_vote": True,
                "coordinated_preemption_checkpoint": True,
                "automatic_verified_checkpoint_selection": True,
                "checkpoint_storage_admission_before_write": True,
            },
        }

    def _process_identity(self, process: subprocess.Popen[bytes]) -> dict:
        return {
            **_capture_process_identity(process.pid),
            "returncode": None,
            "process_group_isolated": True,
        }

    def _write_resume_sources(
        self,
        root: Path,
        *,
        command: list[str],
        config: M1SoakSupervisorConfig,
        training_identity: dict,
        storage_identity: dict,
    ) -> bytes:
        root.mkdir(parents=True, exist_ok=True)
        archive = root.parent / f"{root.name}-archive"
        training_report = root / "training.json"
        training_report.write_text(
            json.dumps(self._running_training_payload()),
            encoding="utf-8",
        )
        ready = sample_training_heartbeat(
            training_report,
            timeout_seconds=5,
            previous=None,
        )
        storage_report = root / "storage.json"
        storage_report.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "stage": "M1_storage_supervisor",
                    "status": "running",
                    "run_root": str(root.resolve()),
                    "archive_root": str(archive.resolve()),
                    "namespace": config.archive_namespace,
                    "heartbeat_report_path": str(storage_report.resolve()),
                    "training_report_path": str(training_report.resolve()),
                    "training_heartbeat_timeout_seconds": 5,
                    "requested_duration_seconds": config.duration_seconds,
                    "poll_interval_seconds": 1,
                    "apply_cleanup": True,
                    "purge_expired_trash": True,
                    "elapsed_seconds": 1.0,
                    "cycles": [{"training_heartbeat": ready}],
                    "continuity": {
                        "schema_version": 1,
                        "session_count": 1,
                        "resumed": False,
                        "qualification_eligible": True,
                        "prior_report_sha256s": [],
                        "prior_session_statuses": [],
                        "accumulated_elapsed_at_session_start": 0.0,
                        "session_started_at": 1.0,
                        "unobserved_time_counted": False,
                    },
                    "qualification_passed": False,
                }
            ),
            encoding="utf-8",
        )
        (root / "training-supervisor.json").write_text(
            json.dumps({"status": "running"}),
            encoding="utf-8",
        )
        joint_report = root / "joint.json"
        joint_report.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "stage": "M1_joint_training_storage_soak",
                    "status": "running",
                    "passed": False,
                    "qualification_required": False,
                    "qualification_passed": False,
                    "config": asdict(config),
                    "run_root": str(root.resolve()),
                    "archive_root": str(archive.resolve()),
                    "paths": {
                        "training_report": str(training_report.resolve()),
                        "training_supervisor_report": str(
                            (root / "training-supervisor.json").resolve()
                        ),
                        "storage_report": str(storage_report.resolve()),
                        "joint_report": str(joint_report.resolve()),
                    },
                    "training_command": command,
                    "training_command_sha256": _payload_sha256(command),
                    "training_workload_sha256": _training_workload_sha256(command),
                    "training_ready_heartbeat": ready,
                    "events": [
                        {"event": "starting_training"},
                        {"event": "training_heartbeat_ready"},
                        {"event": "storage_supervisor_started"},
                    ],
                    "processes": {
                        "training": training_identity,
                        "storage": storage_identity,
                    },
                    "terminations": [],
                    "safety": {
                        "training_ready_before_storage_start": True,
                        "single_archive_owner": True,
                        "peer_failure_stops_process_group": True,
                        "bounded_training_readiness": True,
                        "bounded_post_storage_training_wait": True,
                        "atomic_joint_heartbeat": True,
                        "crash_resume_fails_closed": True,
                        "orphan_process_groups_rejected": True,
                        "unobserved_time_excluded": True,
                    },
                    "continuity": {
                        "schema_version": 1,
                        "session_count": 1,
                        "resumed": False,
                        "qualification_eligible": True,
                        "prior_report_sha256s": [],
                        "prior_session_statuses": [],
                        "prior_storage_report_sha256s": [],
                        "recovery_checks": [],
                        "unobserved_time_counted": False,
                    },
                }
            ),
            encoding="utf-8",
        )
        return joint_report.read_bytes()

    def _run(
        self,
        root: Path,
        *,
        mode: str = "success",
        duration_seconds: float = 0,
        ready_timeout: float = 2,
        completion_timeout: float = 2,
        coincident_grace: float = 2,
    ) -> dict:
        storage_mode = "hang" if duration_seconds > 0 else "success"
        storage_command = [
            sys.executable,
            "-c",
            _STORAGE_PROCESS,
            str(root / "storage.json"),
            storage_mode,
        ]
        with patch(
            "tepid_h1.storage.soak._storage_command",
            return_value=storage_command,
        ):
            return run_m1_soak_supervisor(
                self._command(root, mode),
                run_root=root,
                archive_root=root.parent / f"{root.name}-archive",
                training_report_path=root / "training.json",
                training_supervisor_report_path=root / "training-supervisor.json",
                storage_report_path=root / "storage.json",
                report_path=root / "joint.json",
                config=M1SoakSupervisorConfig(
                    duration_seconds=duration_seconds,
                    poll_interval_seconds=1,
                    training_heartbeat_timeout_seconds=5,
                    training_ready_timeout_seconds=ready_timeout,
                    monitor_interval_seconds=0.02,
                    coincident_exit_grace_seconds=coincident_grace,
                    post_storage_training_timeout_seconds=completion_timeout,
                    shutdown_grace_seconds=0.2,
                    archive_namespace="joint-test",
                ),
            )

    def test_real_child_processes_complete_and_bind_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "run"
            report = self._run(root)

            persisted = json.loads((root / "joint.json").read_text(encoding="utf-8"))
            self.assertEqual(report["status"], "completed")
            self.assertTrue(report["passed"])
            self.assertFalse(report["qualification_required"])
            self.assertFalse(report["qualification_passed"])
            self.assertEqual(persisted["processes"]["training"]["returncode"], 0)
            self.assertEqual(persisted["processes"]["storage"]["returncode"], 0)
            self.assertFalse(persisted["terminations"])
            self.assertEqual(persisted["continuity"]["session_count"], 1)
            self.assertFalse(persisted["continuity"]["resumed"])
            self.assertEqual(
                persisted["processes"]["training"]["process_group_id"],
                persisted["processes"]["training"]["pid"],
            )
            self.assertEqual(
                persisted["training_ready_heartbeat"]["contract"]["architecture"],
                "hybrid",
            )
            self.assertTrue(
                persisted["evidence"]["training_report_payload_sha256"]
            )
            self.assertTrue(persisted["evidence"]["storage_report_payload_sha256"])

    def test_training_readiness_timeout_terminates_the_process_group(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "run"
            report = self._run(root, mode="no-heartbeat", ready_timeout=0.1)

            self.assertEqual(report["status"], "training_readiness_timeout")
            self.assertFalse(report["passed"])
            self.assertEqual(report["terminations"][0]["process"], "training")
            self.assertIsNotNone(report["terminations"][0]["returncode"])
            self.assertFalse((root / "storage.json").exists())

    def test_training_failure_stops_the_storage_peer(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "run"
            report = self._run(
                root,
                mode="training-failure",
                duration_seconds=5,
                coincident_grace=0.05,
            )

            self.assertEqual(report["status"], "training_exited_before_storage")
            self.assertFalse(report["passed"])
            self.assertTrue(
                any(item["process"] == "storage" for item in report["terminations"])
            )
            self.assertIsNotNone(report["processes"]["storage"]["returncode"])

    def test_post_storage_timeout_stops_training(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "run"
            report = self._run(
                root,
                mode="hang",
                completion_timeout=0.1,
            )

            self.assertEqual(report["status"], "training_completion_timeout")
            self.assertFalse(report["passed"])
            self.assertEqual(report["terminations"][0]["process"], "training")

    def test_invalid_child_json_publishes_failed_joint_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "run"
            report = self._run(root, mode="invalid-json")

            persisted = json.loads((root / "joint.json").read_text(encoding="utf-8"))
            self.assertEqual(report["status"], "invalid_child_evidence")
            self.assertFalse(report["passed"])
            self.assertEqual(persisted["error"]["type"], "JSONDecodeError")

    def test_command_validation_rejects_a_second_archive_owner(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "run"
            command = self._command(root)
            command.extend(("--archive-root", str(root.parent / "other-archive")))
            with self.assertRaisesRegex(ValueError, "only archive owner"):
                run_m1_soak_supervisor(
                    command,
                    run_root=root,
                    archive_root=root.parent / "archive",
                    training_report_path=root / "training.json",
                    training_supervisor_report_path=root / "training-supervisor.json",
                    storage_report_path=root / "storage.json",
                    report_path=root / "joint.json",
                    config=M1SoakSupervisorConfig(duration_seconds=0),
                )

    def test_cli_forwards_joint_supervisor_contract(self) -> None:
        from tepid_h1.cli import main

        payload = {
            "passed": True,
            "qualification_required": False,
            "qualification_passed": False,
        }
        argv = [
            "tepid-h1",
            "m1-soak-supervise",
            "--root",
            "/tmp/joint-run",
            "--archive-root",
            "/tmp/joint-archive",
            "--training-report",
            "/tmp/joint-run/training.json",
            "--training-supervisor-report",
            "/tmp/joint-run/training-supervisor.json",
            "--storage-report",
            "/tmp/joint-run/storage.json",
            "--report",
            "/tmp/joint-run/joint.json",
            "--duration-seconds",
            "2",
            "--training-ready-timeout-seconds",
            "3",
            "--resume",
            "--",
            "m1-train-supervise",
            "--",
            "m1-train",
        ]
        with patch("sys.argv", argv), patch(
            "tepid_h1.storage.run_m1_soak_supervisor",
            return_value=payload,
        ) as supervisor, patch("builtins.print"):
            result = main()

        self.assertEqual(result, 0)
        self.assertEqual(
            supervisor.call_args.kwargs["config"].training_ready_timeout_seconds,
            3.0,
        )
        self.assertEqual(
            supervisor.call_args.args[0],
            ["m1-train-supervise", "--", "m1-train"],
        )
        self.assertTrue(supervisor.call_args.kwargs["resume"])

    def test_resume_binds_prior_reports_after_process_groups_stop(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "run"
            config = self._config()
            prior_command = self._command(
                root,
                attempt_directory="attempts-session-1",
            )
            processes = [
                subprocess.Popen(
                    [sys.executable, "-c", "import time; time.sleep(30)"],
                    start_new_session=True,
                )
                for _ in range(2)
            ]
            identities = [self._process_identity(process) for process in processes]
            for process in processes:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=2)
            prior_bytes = self._write_resume_sources(
                root,
                command=prior_command,
                config=config,
                training_identity=identities[0],
                storage_identity=identities[1],
            )
            storage_command = [
                sys.executable,
                "-c",
                _STORAGE_PROCESS,
                str(root / "storage.json"),
                "success",
            ]
            with patch(
                "tepid_h1.storage.soak._storage_command",
                return_value=storage_command,
            ):
                report = run_m1_soak_supervisor(
                    self._command(
                        root,
                        attempt_directory="attempts-session-2",
                    ),
                    run_root=root,
                    archive_root=root.parent / f"{root.name}-archive",
                    training_report_path=root / "training.json",
                    training_supervisor_report_path=(
                        root / "training-supervisor.json"
                    ),
                    storage_report_path=root / "storage.json",
                    report_path=root / "joint.json",
                    config=config,
                    resume=True,
                )

            continuity = report["continuity"]
            self.assertEqual(report["status"], "completed")
            self.assertEqual(continuity["session_count"], 2)
            self.assertTrue(continuity["resumed"])
            self.assertEqual(continuity["prior_session_statuses"], ["running"])
            self.assertEqual(len(continuity["prior_report_sha256s"]), 1)
            self.assertEqual(len(continuity["prior_storage_report_sha256s"]), 1)
            self.assertTrue(
                continuity["recovery_checks"][0]["prior_process_groups_stopped"]
            )
            self.assertNotEqual((root / "joint.json").read_bytes(), prior_bytes)

    def test_resume_rejects_live_orphan_group_without_overwriting_report(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "run"
            config = self._config()
            processes = [
                subprocess.Popen(
                    [sys.executable, "-c", "import time; time.sleep(30)"],
                    start_new_session=True,
                )
                for _ in range(2)
            ]
            try:
                identities = [self._process_identity(process) for process in processes]
                prior_bytes = self._write_resume_sources(
                    root,
                    command=self._command(
                        root,
                        attempt_directory="attempts-session-1",
                    ),
                    config=config,
                    training_identity=identities[0],
                    storage_identity=identities[1],
                )
                with self.assertRaisesRegex(RuntimeError, "still active"):
                    run_m1_soak_supervisor(
                        self._command(
                            root,
                            attempt_directory="attempts-session-2",
                        ),
                        run_root=root,
                        archive_root=root.parent / f"{root.name}-archive",
                        training_report_path=root / "training.json",
                        training_supervisor_report_path=(
                            root / "training-supervisor.json"
                        ),
                        storage_report_path=root / "storage.json",
                        report_path=root / "joint.json",
                        config=config,
                        resume=True,
                    )
                self.assertEqual((root / "joint.json").read_bytes(), prior_bytes)
            finally:
                for process in processes:
                    if process.poll() is None:
                        os.killpg(process.pid, signal.SIGTERM)
                    process.wait(timeout=2)

    def test_storage_resume_child_command_is_explicit(self) -> None:
        root = Path("/tmp/joint-resume-command/run")
        command = _storage_command(
            self._config(),
            run_root=root,
            archive_root=root.parent / "archive",
            training_report_path=root / "training.json",
            storage_report_path=root / "storage.json",
            resume=True,
        )

        self.assertEqual(command[-1], "--resume")

    def test_run_root_allows_only_one_joint_supervisor(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "run"
            root.mkdir()
            with _joint_soak_lock(root), self.assertRaisesRegex(
                RuntimeError,
                "another joint soak supervisor",
            ):
                self._run(root)

    def test_qualification_config_bounds_heartbeat_polling(self) -> None:
        with self.assertRaisesRegex(ValueError, "cannot exceed 300"):
            M1SoakSupervisorConfig(
                duration_seconds=86_400,
                training_heartbeat_timeout_seconds=301,
            )
        with self.assertRaisesRegex(ValueError, "poll interval"):
            M1SoakSupervisorConfig(
                duration_seconds=86_400,
                poll_interval_seconds=301,
                training_heartbeat_timeout_seconds=300,
            )


if __name__ == "__main__":
    unittest.main()
