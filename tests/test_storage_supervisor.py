import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from tepid_h1.storage import (
    DiskSnapshot,
    StorageLifecycleManager,
    StoragePolicy,
    run_storage_supervisor,
)
from tepid_h1.storage.supervisor import _storage_supervisor_lock


class FakeClock:
    def __init__(self) -> None:
        self.current = 0.0

    def monotonic(self) -> float:
        return self.current

    def sleep(self, seconds: float) -> None:
        self.current += seconds


class CrashAfterSleeps(FakeClock):
    def __init__(self, allowed_sleeps: int) -> None:
        super().__init__()
        self.allowed_sleeps = allowed_sleeps

    def sleep(self, seconds: float) -> None:
        if self.allowed_sleeps <= 0:
            raise RuntimeError("simulated supervisor process loss")
        self.allowed_sleeps -= 1
        super().sleep(seconds)


class StorageSupervisorTests(unittest.TestCase):
    def _policy(self) -> StoragePolicy:
        return StoragePolicy(
            target_fraction=0.5,
            soft_fraction=0.6,
            high_fraction=0.7,
            critical_fraction=0.8,
            hard_fraction=0.9,
            retain_recent_checkpoints=1,
            trash_grace_seconds=0,
        )

    def _register_group(self, manager: StorageLifecycleManager, step: int) -> None:
        checkpoint = manager.root / "checkpoints" / f"step-{step:08d}"
        checkpoint.mkdir(parents=True)
        for name in ("bundle-manifest.json", "rank-00000.distcp"):
            path = checkpoint / name
            path.write_bytes(f"{step}:{name}".encode())
            manager.register(
                f"step-{step:08d}:{name}",
                path,
                kind="checkpoint",
                recoverable=True,
                checkpoint_step=step,
                checkpoint_group=f"step-{step:08d}",
                created_at=float(step),
            )

    def _write_training_heartbeat(
        self,
        path: Path,
        *,
        step: int,
        generated_at: str | None = None,
        qualification_id: str = "m1-storage-soak-test",
    ) -> None:
        payload = {
            "schema_version": 1,
            "stage": "M1_350m_distributed_smoke",
            "status": "running",
            "runtime_executed": True,
            "generated_at": generated_at or datetime.now(timezone.utc).isoformat(),
            "config": {
                "architecture": "hybrid",
                "delta_backend": "fla-gdn2",
                "model_variant": "350m",
                "strategy": "fsdp",
                "dtype": "bfloat16",
                "sequence_length": 512,
                "micro_batch_size": 1,
                "gradient_accumulation_steps": 8,
                "total_steps": 1000,
                "checkpoint_every_steps": 10,
                "storage_gc_every_steps": 10,
                "qualification_id": qualification_id,
                "code_revision": "0123456789abcdef",
            },
            "distributed": {
                "backend": "nccl",
                "world_size": 2,
                "device": "cuda:0",
                "multi_process_evidence": True,
            },
            "data": {"manifest_content_sha256": "b" * 64},
            "progress": {"current_global_step": step},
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
        path.write_text(json.dumps(payload), encoding="utf-8")

    def test_duration_and_cycle_budget_are_bounded(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for duration in (float("nan"), float("inf"), -1.0):
                with self.subTest(duration=duration), self.assertRaisesRegex(
                    ValueError,
                    "duration_seconds",
                ):
                    run_storage_supervisor(
                        root / "run",
                        root / "archive",
                        duration_seconds=duration,
                    )
            with self.assertRaisesRegex(ValueError, "10000 cycles"):
                run_storage_supervisor(
                    root / "run",
                    root / "archive",
                    duration_seconds=86_400,
                    poll_interval_seconds=1,
                )

    def test_full_duration_requires_a_bounded_training_heartbeat(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(ValueError, "requires training_report_path"):
                run_storage_supervisor(
                    root / "run",
                    root / "archive",
                    duration_seconds=86_400,
                    poll_interval_seconds=300,
                )
            training_report = root / "training-report.json"
            self._write_training_heartbeat(training_report, step=1)
            with self.assertRaisesRegex(ValueError, "cannot exceed 300 seconds"):
                run_storage_supervisor(
                    root / "run-timeout",
                    root / "archive-timeout",
                    duration_seconds=86_400,
                    poll_interval_seconds=86_400,
                    training_report_path=training_report,
                    training_heartbeat_timeout_seconds=301,
                )
            with self.assertRaisesRegex(ValueError, "poll_interval_seconds cannot exceed"):
                run_storage_supervisor(
                    root / "run-poll",
                    root / "archive-poll",
                    duration_seconds=86_400,
                    poll_interval_seconds=301,
                    training_report_path=training_report,
                )

    def test_stale_training_heartbeat_fails_before_storage_mutation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            training_report = root / "training-report.json"
            self._write_training_heartbeat(
                training_report,
                step=1,
                generated_at="1970-01-01T00:00:00+00:00",
            )
            report = run_storage_supervisor(
                root / "run",
                root / "archive",
                duration_seconds=0,
                training_report_path=training_report,
            )

            self.assertEqual(report["status"], "failed")
            self.assertEqual(report["cycle_count"], 0)
            self.assertIn("stale", report["errors"][0]["message"])

    def test_one_cycle_archives_then_collects_old_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as run_directory, tempfile.TemporaryDirectory() as archive_directory:
            policy = self._policy()
            manager = StorageLifecycleManager(run_directory, policy=policy)
            self._register_group(manager, 1)
            self._register_group(manager, 2)

            report = run_storage_supervisor(
                run_directory,
                archive_directory,
                namespace="supervisor-test",
                duration_seconds=0,
                apply_cleanup=True,
                policy=policy,
                disk_snapshot_provider=lambda _: DiskSnapshot(
                    total_bytes=1000,
                    used_bytes=850,
                    free_bytes=150,
                ),
            )

            self.assertEqual(report["status"], "completed")
            self.assertEqual(report["cycle_count"], 1)
            self.assertFalse(report["qualification_passed"])
            self.assertEqual(
                report["archived_checkpoint_groups"],
                ["step-00000001", "step-00000002"],
            )
            self.assertTrue(
                all(
                    record.state == "trash"
                    for record in manager.artifacts(checkpoint_group="step-00000001")
                )
            )
            self.assertEqual(report["telemetry"]["archive_receipt_count"], 2)
            self.assertEqual(report["telemetry"]["archive_restore_probe_count"], 2)
            self.assertEqual(report["telemetry"]["trashed_artifact_count"], 2)
            self.assertGreater(report["telemetry"]["trashed_bytes"], 0)
            self.assertTrue(
                all(
                    record.state == "durable"
                    for record in manager.artifacts(checkpoint_group="step-00000002")
                )
            )

    def test_hard_watermark_requests_fail_closed_pause(self) -> None:
        with tempfile.TemporaryDirectory() as run_directory, tempfile.TemporaryDirectory() as archive_directory:
            report = run_storage_supervisor(
                run_directory,
                archive_directory,
                duration_seconds=0,
                policy=self._policy(),
                disk_snapshot_provider=lambda _: DiskSnapshot(
                    total_bytes=1000,
                    used_bytes=950,
                    free_bytes=50,
                ),
            )

            self.assertEqual(report["status"], "hard_watermark_pause_required")
            self.assertFalse(report["qualification_passed"])
            self.assertTrue(
                report["cycles"][0]["cleanup"]["plan"]["pause_required_after_plan"]
            )

    def test_bounded_loop_uses_poll_interval(self) -> None:
        with tempfile.TemporaryDirectory() as run_directory, tempfile.TemporaryDirectory() as archive_directory:
            clock = FakeClock()
            report = run_storage_supervisor(
                run_directory,
                archive_directory,
                duration_seconds=2,
                poll_interval_seconds=1,
                disk_snapshot_provider=lambda _: DiskSnapshot(
                    total_bytes=1000,
                    used_bytes=100,
                    free_bytes=900,
                ),
                monotonic=clock.monotonic,
                sleep=clock.sleep,
            )

            self.assertEqual(report["cycle_count"], 3)
            self.assertEqual(report["elapsed_seconds"], 2)
            self.assertFalse(report["qualification_passed"])

    def test_atomic_heartbeat_is_running_before_final_completion(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            clock = FakeClock()
            report_path = root / "storage-heartbeat.json"
            heartbeat_statuses: list[str] = []

            def inspect_then_sleep(seconds: float) -> None:
                heartbeat = json.loads(report_path.read_text(encoding="utf-8"))
                heartbeat_statuses.append(heartbeat["status"])
                clock.sleep(seconds)

            report = run_storage_supervisor(
                root / "run",
                root / "archive",
                duration_seconds=2,
                poll_interval_seconds=1,
                report_path=report_path,
                disk_snapshot_provider=lambda _: DiskSnapshot(
                    total_bytes=1000,
                    used_bytes=100,
                    free_bytes=900,
                ),
                monotonic=clock.monotonic,
                sleep=inspect_then_sleep,
            )

            persisted = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(heartbeat_statuses, ["running", "running"])
            self.assertEqual(report["status"], "completed")
            self.assertEqual(persisted["status"], "completed")
            self.assertEqual(persisted["cycle_count"], 3)

    def test_running_heartbeat_resumes_without_counting_downtime(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            report_path = root / "storage-heartbeat.json"
            first_clock = CrashAfterSleeps(allowed_sleeps=1)
            with self.assertRaisesRegex(RuntimeError, "simulated supervisor"):
                run_storage_supervisor(
                    root / "run",
                    root / "archive",
                    duration_seconds=2,
                    poll_interval_seconds=1,
                    report_path=report_path,
                    disk_snapshot_provider=lambda _: DiskSnapshot(
                        total_bytes=1000,
                        used_bytes=100,
                        free_bytes=900,
                    ),
                    monotonic=first_clock.monotonic,
                    sleep=first_clock.sleep,
                )
            interrupted = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(interrupted["status"], "running")
            self.assertEqual(interrupted["elapsed_seconds"], 1)
            self.assertEqual(interrupted["cycle_count"], 2)

            second_clock = FakeClock()
            resumed = run_storage_supervisor(
                root / "run",
                root / "archive",
                duration_seconds=2,
                poll_interval_seconds=1,
                report_path=report_path,
                resume=True,
                disk_snapshot_provider=lambda _: DiskSnapshot(
                    total_bytes=1000,
                    used_bytes=100,
                    free_bytes=900,
                ),
                monotonic=second_clock.monotonic,
                sleep=second_clock.sleep,
            )

            continuity = resumed["continuity"]
            self.assertEqual(resumed["status"], "completed")
            self.assertEqual(resumed["elapsed_seconds"], 2)
            self.assertEqual(resumed["cycle_count"], 4)
            self.assertEqual(continuity["session_count"], 2)
            self.assertEqual(continuity["prior_session_statuses"], ["running"])
            self.assertEqual(len(continuity["prior_report_sha256s"]), 1)
            self.assertTrue(continuity["qualification_eligible"])
            self.assertFalse(continuity["unobserved_time_counted"])

    def test_resumed_full_duration_can_qualify_with_continuous_heartbeats(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            policy = self._policy()
            manager = StorageLifecycleManager(root / "run", policy=policy)
            self._register_group(manager, 1)
            self._register_group(manager, 2)
            report_path = root / "storage-heartbeat.json"
            training_report = root / "training-report.json"
            self._write_training_heartbeat(training_report, step=1)
            first_clock = CrashAfterSleeps(allowed_sleeps=1)
            snapshots = iter(
                (
                    DiskSnapshot(total_bytes=1000, used_bytes=850, free_bytes=150),
                    DiskSnapshot(total_bytes=1000, used_bytes=500, free_bytes=500),
                )
            )
            first_step = 1

            def first_sleep(seconds: float) -> None:
                nonlocal first_step
                first_clock.sleep(seconds)
                first_step += 1
                self._write_training_heartbeat(training_report, step=first_step)

            with self.assertRaisesRegex(RuntimeError, "simulated supervisor"):
                run_storage_supervisor(
                    root / "run",
                    root / "archive",
                    duration_seconds=86_400,
                    poll_interval_seconds=300,
                    apply_cleanup=True,
                    purge_expired_trash=True,
                    report_path=report_path,
                    training_report_path=training_report,
                    policy=policy,
                    disk_snapshot_provider=lambda _: next(snapshots),
                    monotonic=first_clock.monotonic,
                    sleep=first_sleep,
                )

            second_clock = FakeClock()
            second_step = first_step

            def second_sleep(seconds: float) -> None:
                nonlocal second_step
                second_clock.sleep(seconds)
                second_step += 1
                self._write_training_heartbeat(training_report, step=second_step)

            resumed = run_storage_supervisor(
                root / "run",
                root / "archive",
                duration_seconds=86_400,
                poll_interval_seconds=300,
                apply_cleanup=True,
                purge_expired_trash=True,
                report_path=report_path,
                training_report_path=training_report,
                resume=True,
                policy=policy,
                disk_snapshot_provider=lambda _: DiskSnapshot(
                    total_bytes=1000,
                    used_bytes=500,
                    free_bytes=500,
                ),
                monotonic=second_clock.monotonic,
                sleep=second_sleep,
            )

            self.assertTrue(resumed["qualification_passed"])
            self.assertTrue(resumed["continuity"]["qualification_eligible"])
            self.assertEqual(resumed["telemetry"]["trashed_artifact_count"], 2)
            self.assertEqual(resumed["telemetry"]["purged_artifact_count"], 2)

    def test_resume_rejects_contract_drift_and_completed_reports(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            report_path = root / "storage-heartbeat.json"
            clock = CrashAfterSleeps(allowed_sleeps=0)
            with self.assertRaisesRegex(RuntimeError, "simulated supervisor"):
                run_storage_supervisor(
                    root / "run",
                    root / "archive",
                    duration_seconds=2,
                    poll_interval_seconds=1,
                    report_path=report_path,
                    disk_snapshot_provider=lambda _: DiskSnapshot(1000, 100, 900),
                    monotonic=clock.monotonic,
                    sleep=clock.sleep,
                )

            with self.assertRaisesRegex(ValueError, "requested_duration_seconds"):
                run_storage_supervisor(
                    root / "run",
                    root / "archive",
                    duration_seconds=3,
                    poll_interval_seconds=1,
                    report_path=report_path,
                    resume=True,
                )

            payload = json.loads(report_path.read_text(encoding="utf-8"))
            payload["status"] = "completed"
            report_path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "completed"):
                run_storage_supervisor(
                    root / "run",
                    root / "archive",
                    duration_seconds=2,
                    poll_interval_seconds=1,
                    report_path=report_path,
                    resume=True,
                )

    def test_fresh_report_and_concurrent_supervisor_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            report_path = root / "existing.json"
            report_path.write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(FileExistsError, "must not already exist"):
                run_storage_supervisor(
                    root / "run",
                    root / "archive",
                    duration_seconds=0,
                    report_path=report_path,
                )

            manager = StorageLifecycleManager(root / "locked-run")
            with _storage_supervisor_lock(manager), self.assertRaisesRegex(
                RuntimeError,
                "another storage supervisor",
            ):
                run_storage_supervisor(
                    root / "locked-run",
                    root / "locked-archive",
                    duration_seconds=0,
                )

    def test_full_duration_requires_real_archive_trash_and_purge_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            policy = self._policy()
            manager = StorageLifecycleManager(root / "run", policy=policy)
            self._register_group(manager, 1)
            self._register_group(manager, 2)
            clock = FakeClock()
            training_report = root / "training-report.json"
            self._write_training_heartbeat(training_report, step=1)
            training_step = 1

            def sleep_and_advance(seconds: float) -> None:
                nonlocal training_step
                clock.sleep(seconds)
                training_step += 1
                self._write_training_heartbeat(training_report, step=training_step)

            snapshots = iter(
                (
                    DiskSnapshot(total_bytes=1000, used_bytes=850, free_bytes=150),
                    DiskSnapshot(total_bytes=1000, used_bytes=500, free_bytes=500),
                )
            )

            def disk_snapshot(_: Path) -> DiskSnapshot:
                return next(
                    snapshots,
                    DiskSnapshot(total_bytes=1000, used_bytes=500, free_bytes=500),
                )

            report = run_storage_supervisor(
                root / "run",
                root / "archive",
                duration_seconds=86_400,
                poll_interval_seconds=300,
                apply_cleanup=True,
                purge_expired_trash=True,
                training_report_path=training_report,
                policy=policy,
                disk_snapshot_provider=disk_snapshot,
                monotonic=clock.monotonic,
                sleep=sleep_and_advance,
            )

            telemetry = report["telemetry"]
            self.assertTrue(report["qualification_passed"])
            self.assertEqual(report["cycle_count"], 289)
            self.assertEqual(telemetry["archive_receipt_count"], 2)
            self.assertEqual(telemetry["archive_restore_probe_count"], 2)
            self.assertEqual(telemetry["trashed_artifact_count"], 2)
            self.assertEqual(telemetry["purged_artifact_count"], 2)
            self.assertEqual(telemetry["training_heartbeat_sample_count"], 289)
            self.assertEqual(telemetry["training_heartbeat_unique_report_count"], 289)
            self.assertTrue(telemetry["training_step_advanced"])
            self.assertGreater(telemetry["archived_bytes"], 0)
            self.assertGreater(telemetry["trashed_bytes"], 0)
            self.assertGreater(telemetry["purged_bytes"], 0)
            self.assertEqual(
                telemetry["final_managed_storage"]["checkpoint_group_count_deleted"],
                1,
            )

    def test_cycle_failure_is_persisted_instead_of_losing_the_report(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manager = StorageLifecycleManager(root / "run", policy=self._policy())
            self._register_group(manager, 1)
            source = root / "run" / "checkpoints" / "step-00000001" / "rank-00000.distcp"
            source.write_bytes(b"mutated")
            report_path = root / "failed-supervisor.json"

            report = run_storage_supervisor(
                root / "run",
                root / "archive",
                duration_seconds=0,
                policy=self._policy(),
                report_path=report_path,
            )

            persisted = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(report["status"], "failed")
            self.assertFalse(report["qualification_passed"])
            self.assertEqual(report["cycle_count"], 0)
            self.assertEqual(persisted["errors"][0]["type"], "ValueError")
            self.assertIn("changed after registration", persisted["errors"][0]["message"])

    def test_cli_returns_failure_and_keeps_report_for_cycle_error(self) -> None:
        from tepid_h1.cli import main

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manager = StorageLifecycleManager(root / "run", policy=self._policy())
            self._register_group(manager, 1)
            source = root / "run" / "checkpoints" / "step-00000001" / "rank-00000.distcp"
            source.write_bytes(b"mutated")
            report_path = root / "cli-failed-supervisor.json"
            argv = [
                "tepid-h1",
                "storage-supervise",
                "--root",
                str(root / "run"),
                "--archive-root",
                str(root / "archive"),
                "--duration-seconds",
                "0",
                "--report",
                str(report_path),
            ]

            with patch("sys.argv", argv), patch("builtins.print"):
                result = main()

            persisted = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(result, 5)
            self.assertEqual(persisted["status"], "failed")

    def test_cli_rejects_unqualified_full_duration_report(self) -> None:
        from tepid_h1.cli import main

        payload = {
            "status": "completed",
            "qualification_seconds": 86_400,
            "qualification_passed": False,
        }
        argv = [
            "tepid-h1",
            "storage-supervise",
            "--root",
            "/tmp/tepid-supervisor-cli-run",
            "--archive-root",
            "/tmp/tepid-supervisor-cli-archive",
            "--duration-seconds",
            "86400",
        ]
        with patch("sys.argv", argv), patch(
            "tepid_h1.cli.run_storage_supervisor",
            return_value=payload,
        ), patch("builtins.print"):
            result = main()

        self.assertEqual(result, 5)

    def test_cli_forwards_explicit_resume(self) -> None:
        from tepid_h1.cli import main

        payload = {
            "status": "completed",
            "qualification_seconds": 86_400,
            "qualification_passed": False,
        }
        argv = [
            "tepid-h1",
            "storage-supervise",
            "--root",
            "/tmp/tepid-supervisor-resume-run",
            "--archive-root",
            "/tmp/tepid-supervisor-resume-archive",
            "--duration-seconds",
            "2",
            "--report",
            "/tmp/tepid-supervisor-resume.json",
            "--training-report",
            "/tmp/tepid-training-report.json",
            "--training-heartbeat-timeout-seconds",
            "120",
            "--resume",
        ]
        with patch("sys.argv", argv), patch(
            "tepid_h1.cli.run_storage_supervisor",
            return_value=payload,
        ) as supervisor, patch("builtins.print"):
            result = main()

        self.assertEqual(result, 0)
        self.assertTrue(supervisor.call_args.kwargs["resume"])
        self.assertEqual(
            supervisor.call_args.kwargs["training_report_path"],
            Path("/tmp/tepid-training-report.json"),
        )
        self.assertEqual(
            supervisor.call_args.kwargs["training_heartbeat_timeout_seconds"],
            120.0,
        )


if __name__ == "__main__":
    unittest.main()
