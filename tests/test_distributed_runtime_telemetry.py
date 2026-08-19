import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from tepid_h1.distributed import DistributedTrainingConfig
from tepid_h1.distributed.runtime import (
    DistributedContext,
    _acquire_distributed_run_lock,
    _all_ranks_true,
    _canonical_sha256,
    _checkpoint_storage_admission,
    _checkpoint_storage_reservation,
    _coordinated_preemption_request,
    _publish_runtime_progress,
    _runtime_progress_report,
    _training_telemetry,
)
from tepid_h1.storage import DiskSnapshot, StorageLifecycleManager, StoragePolicy


class DistributedRuntimeTelemetryTests(unittest.TestCase):
    def test_run_directory_lock_rejects_a_competing_primary(self) -> None:
        context = DistributedContext(0, 0, 1, "gloo", torch.device("cpu"))
        with tempfile.TemporaryDirectory() as directory, patch(
            "tepid_h1.distributed.runtime.dist.broadcast_object_list"
        ):
            first = _acquire_distributed_run_lock(context, directory)
            self.assertIsNotNone(first)
            try:
                with self.assertRaisesRegex(RuntimeError, "lock was not acquired"):
                    _acquire_distributed_run_lock(context, directory)
            finally:
                if first is not None:
                    first.close()

    def test_telemetry_includes_storage_overhead_memory_and_mfu_proxy(self) -> None:
        config = DistributedTrainingConfig(
            model_variant="smoke",
            strategy="ddp",
            backend="gloo",
            dtype="float32",
            steps=2,
            total_steps=2,
            warmup_steps=1,
            sequence_length=7,
            gradient_accumulation_steps=1,
            peak_flops_per_device=1e12,
        )
        metrics = [
            {"tokens_per_second": 100.0, "step_seconds": 1.0, "trained_tokens": 100},
            {"tokens_per_second": 120.0, "step_seconds": 1.2, "trained_tokens": 100},
        ]
        environment = {
            "topology": {"world_size": 2},
            "ranks": [
                {
                    "peak_memory_allocated_bytes": 100,
                    "peak_memory_reserved_bytes": 150,
                    "total_device_memory_bytes": 1000,
                },
                {
                    "peak_memory_allocated_bytes": 110,
                    "peak_memory_reserved_bytes": 180,
                    "total_device_memory_bytes": 1000,
                },
            ],
        }

        telemetry = _training_telemetry(
            config,
            metrics,
            environment=environment,
            checkpoint_events=[{"seconds": 0.2}],
            archive_events=[{"seconds": 0.3}],
            cleanup_events=[{"seconds": 0.1}],
            admission_events=[{"seconds": 0.05}],
            setup_elapsed_seconds=0.5,
            runtime_elapsed_seconds=4.0,
        )

        self.assertEqual(telemetry["total_trained_tokens"], 200)
        self.assertEqual(telemetry["effective_tokens_per_second"], 50.0)
        self.assertEqual(telemetry["steady_state_tokens_per_second"], 110.0)
        self.assertEqual(telemetry["peak_memory_reserved_bytes_per_rank_max"], 180)
        self.assertAlmostEqual(telemetry["peak_reserved_device_memory_fraction_max"], 0.18)
        self.assertAlmostEqual(telemetry["storage_overhead_fraction"], 0.1625)
        self.assertEqual(telemetry["checkpoint_admission_count"], 1)
        self.assertGreater(telemetry["model_flops_utilization_proxy"], 0)

    def test_checkpoint_reservation_is_conservative_and_can_be_overridden(self) -> None:
        automatic = _checkpoint_storage_reservation(
            DistributedTrainingConfig(
                model_variant="smoke",
                strategy="ddp",
                backend="gloo",
                dtype="float32",
                steps=1,
                total_steps=1,
                warmup_steps=0,
                sequence_length=7,
                gradient_accumulation_steps=1,
            )
        )
        explicit = _checkpoint_storage_reservation(
            DistributedTrainingConfig(checkpoint_reserve_bytes=123_456)
        )

        self.assertEqual(automatic["source"], "conservative_model_estimate")
        self.assertGreater(automatic["required_free_bytes"], 64 * 1024 * 1024)
        self.assertEqual(explicit["source"], "explicit")
        self.assertEqual(explicit["required_free_bytes"], 123_456)

    def test_checkpoint_admission_purges_expired_trash_before_write(self) -> None:
        policy = StoragePolicy(
            target_fraction=0.5,
            soft_fraction=0.6,
            high_fraction=0.7,
            critical_fraction=0.8,
            hard_fraction=0.9,
            cache_ttl_seconds=0,
            trash_grace_seconds=0,
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / "compile.cache"
            cache.write_bytes(b"x" * 400)
            manager = StorageLifecycleManager(root, policy=policy)
            manager.register("compile-cache", cache, kind="cache", created_at=0)
            snapshots = iter(
                (
                    DiskSnapshot(total_bytes=1000, used_bytes=500, free_bytes=100),
                    DiskSnapshot(total_bytes=1000, used_bytes=100, free_bytes=500),
                )
            )

            report = _checkpoint_storage_admission(
                root,
                reservation={"required_free_bytes": 300},
                policy=policy,
                disk_snapshot_provider=lambda _: next(snapshots),
            )

            self.assertTrue(report["admitted"])
            self.assertEqual(report["checkpoint_reserve_bytes"], 300)
            self.assertEqual(report["hard_watermark_free_floor_bytes"], 101)
            self.assertEqual(report["required_free_bytes"], 401)
            self.assertEqual(
                report["cleanup"]["trashed_artifact_ids"],
                ("compile-cache",),
            )
            self.assertEqual(report["purge_after"]["deleted_artifact_ids"], ["compile-cache"])
            self.assertEqual(manager.artifact("compile-cache").state, "deleted")

    def test_checkpoint_admission_rejects_insufficient_real_free_space(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            snapshot = DiskSnapshot(total_bytes=1000, used_bytes=950, free_bytes=50)
            report = _checkpoint_storage_admission(
                directory,
                reservation={"required_free_bytes": 200},
                disk_snapshot_provider=lambda _: snapshot,
            )

        self.assertFalse(report["admitted"])
        self.assertTrue(report["cleanup"]["plan"]["pause_required_after_plan"])
        self.assertEqual(len(report["reasons"]), 2)

    def test_hardware_signature_hash_is_canonical(self) -> None:
        self.assertEqual(
            _canonical_sha256({"b": 2, "a": 1}),
            _canonical_sha256({"a": 1, "b": 2}),
        )

    def test_finite_vote_fails_when_any_rank_reports_false(self) -> None:
        context = DistributedContext(0, 0, 2, "gloo", torch.device("cpu"))

        def remote_rank_fails(status: torch.Tensor, **_: object) -> None:
            status.zero_()

        with patch("tepid_h1.distributed.runtime.dist.all_reduce", remote_rank_fails):
            self.assertFalse(_all_ranks_true(context, True))

    def test_runtime_heartbeat_is_bounded_and_records_failure(self) -> None:
        config = DistributedTrainingConfig(
            model_variant="smoke",
            strategy="ddp",
            backend="gloo",
            dtype="float32",
            steps=2,
            total_steps=2,
            warmup_steps=1,
            sequence_length=7,
            gradient_accumulation_steps=1,
        )
        context = DistributedContext(0, 0, 1, "gloo", torch.device("cpu"))
        corpus = SimpleNamespace(
            manifest=SimpleNamespace(content_sha256="a" * 64),
            manifest_path=Path("/data/manifest.json"),
            sample_count=100,
        )
        cursor = SimpleNamespace(global_step=4)
        report = _runtime_progress_report(
            config,
            context,
            corpus,
            cursor,
            status="failed_runtime_smoke",
            starting_step=3,
            metrics=[{"step": 4, "loss": 1.0}],
            checkpoints=["step-00000004"],
            archive_reports=[{"large": "detail"}],
            cleanup_reports=[{"large": "detail"}],
            admission_reports=[{"large": "detail"}],
            elapsed_seconds=2.5,
            error=RuntimeError("non-finite gradient"),
        )

        self.assertEqual(report["status"], "failed_runtime_smoke")
        self.assertEqual(report["progress"]["current_global_step"], 4)
        self.assertEqual(report["progress"]["archive_count"], 1)
        self.assertNotIn("large", json.dumps(report))
        self.assertEqual(report["failure"]["type"], "RuntimeError")

    def test_runtime_heartbeat_publish_is_atomic(self) -> None:
        context = DistributedContext(0, 0, 1, "gloo", torch.device("cpu"))
        with tempfile.TemporaryDirectory() as directory:
            report_path = Path(directory) / "runtime.json"
            with patch("tepid_h1.distributed.runtime.dist.broadcast"):
                _publish_runtime_progress(context, report_path, {"status": "running"})

            self.assertEqual(
                json.loads(report_path.read_text(encoding="utf-8")),
                {"status": "running"},
            )
            self.assertFalse(list(report_path.parent.glob("*.partial")))

    def test_preemption_file_request_is_coordinated(self) -> None:
        context = DistributedContext(0, 0, 2, "gloo", torch.device("cpu"))
        with tempfile.TemporaryDirectory() as directory:
            request = Path(directory) / "preempt"
            request.touch()
            with patch("tepid_h1.distributed.runtime.dist.all_reduce"):
                code = _coordinated_preemption_request(
                    context,
                    local_signal_number=0,
                    preemption_file=request,
                )

        self.assertEqual(code, 1)

    def test_preemption_heartbeat_requires_resume_from_published_checkpoint(self) -> None:
        config = DistributedTrainingConfig(
            model_variant="smoke",
            strategy="ddp",
            backend="gloo",
            dtype="float32",
            steps=2,
            total_steps=2,
            warmup_steps=1,
            sequence_length=7,
            gradient_accumulation_steps=1,
        )
        context = DistributedContext(0, 0, 2, "gloo", torch.device("cpu"))
        report = _runtime_progress_report(
            config,
            context,
            None,
            SimpleNamespace(global_step=1),
            status="preempted_runtime_smoke",
            starting_step=0,
            metrics=[{"step": 1, "loss": 1.0}],
            checkpoints=["step-00000001"],
            archive_reports=[],
            cleanup_reports=[],
            admission_reports=[],
            elapsed_seconds=1.0,
            preemption_code=1,
        )

        self.assertEqual(report["preemption"]["trigger"], "request_file")
        self.assertTrue(report["preemption"]["checkpoint_published"])
        self.assertTrue(report["preemption"]["resume_required"])


if __name__ == "__main__":
    unittest.main()
