"""Isolated destructive fault drills for governed checkpoint storage."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from ..storage import (
    DiskSnapshot,
    FilesystemCheckpointArchive,
    M1SoakSupervisorConfig,
    StorageLifecycleManager,
    StoragePolicy,
    run_m1_soak_supervisor,
    run_storage_supervisor,
)
from ..storage.soak import _process_group_active

REQUIRED_STORAGE_DRILLS = (
    "archive_corruption_rejected",
    "source_mutation_rejected",
    "partial_checkpoint_group_protected",
    "competing_archiver_rejected",
    "stale_gc_plan_rejected",
    "hard_watermark_protected_pause",
    "local_loss_archive_restore",
    "archive_unavailable_fail_closed",
    "gc_restart_idempotent",
    "storage_supervisor_resume_continuity",
    "storage_supervisor_stale_training_heartbeat_rejected",
    "joint_soak_training_failure_stops_storage",
    "joint_soak_crash_resume_continuity",
)


@dataclass(frozen=True)
class StorageFaultQualificationConfig:
    storage_label: str
    environment_scope: str = "host"
    keep_artifacts: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.storage_label, str) or not self.storage_label.strip():
            raise ValueError("storage_label must be a non-empty string")
        if self.environment_scope not in {"host", "target"}:
            raise ValueError("environment_scope must be host or target")
        if not isinstance(self.keep_artifacts, bool):
            raise TypeError("keep_artifacts must be a boolean")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_storage_fault_qualification(
    config: StorageFaultQualificationConfig,
    *,
    work_root: str | Path | None = None,
    archive_work_root: str | Path | None = None,
) -> dict[str, Any]:
    """Run destructive drills only inside newly-created isolated workspaces."""
    started = time.perf_counter()
    run_workspace = _create_workspace(work_root, prefix="tepid-storage-drill-run-")
    try:
        archive_workspace = _create_workspace(
            archive_work_root,
            prefix="tepid-storage-drill-archive-",
        )
    except BaseException:
        shutil.rmtree(run_workspace, ignore_errors=True)
        raise

    run_device = os.stat(run_workspace).st_dev
    archive_device = os.stat(archive_workspace).st_dev
    checks: dict[str, dict[str, Any]] = {}
    drill_functions: dict[str, Callable[[Path, Path], dict[str, Any]]] = {
        "archive_corruption_rejected": _archive_corruption_rejected,
        "source_mutation_rejected": _source_mutation_rejected,
        "partial_checkpoint_group_protected": _partial_checkpoint_group_protected,
        "competing_archiver_rejected": _competing_archiver_rejected,
        "stale_gc_plan_rejected": _stale_gc_plan_rejected,
        "hard_watermark_protected_pause": _hard_watermark_protected_pause,
        "local_loss_archive_restore": _local_loss_archive_restore,
        "archive_unavailable_fail_closed": _archive_unavailable_fail_closed,
        "gc_restart_idempotent": _gc_restart_idempotent,
        "storage_supervisor_resume_continuity": _storage_supervisor_resume_continuity,
        "storage_supervisor_stale_training_heartbeat_rejected": (
            _storage_supervisor_stale_training_heartbeat_rejected
        ),
        "joint_soak_training_failure_stops_storage": (
            _joint_soak_training_failure_stops_storage
        ),
        "joint_soak_crash_resume_continuity": (
            _joint_soak_crash_resume_continuity
        ),
    }
    for name in REQUIRED_STORAGE_DRILLS:
        checks[name] = _run_drill(
            name,
            drill_functions[name],
            run_workspace,
            archive_workspace,
        )

    retained_run: str | None = str(run_workspace) if config.keep_artifacts else None
    retained_archive: str | None = str(archive_workspace) if config.keep_artifacts else None
    cleanup_errors: list[str] = []
    if not config.keep_artifacts:
        for workspace in (run_workspace, archive_workspace):
            try:
                shutil.rmtree(workspace)
            except OSError as error:
                cleanup_errors.append(f"{workspace}: {type(error).__name__}: {error}")
        if cleanup_errors:
            retained_run = str(run_workspace) if run_workspace.exists() else None
            retained_archive = str(archive_workspace) if archive_workspace.exists() else None

    checks_passed = all(check["passed"] is True for check in checks.values())
    cleanup_passed = not cleanup_errors
    passed = checks_passed and cleanup_passed
    separate_device = run_device != archive_device
    target_storage_evidence = config.environment_scope == "target" and separate_device
    return {
        "schema_version": 1,
        "stage": "M1_storage_fault_qualification",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "status": "passed" if passed else "failed",
        "passed": passed,
        "config": config.to_dict(),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "run_filesystem_device": run_device,
            "archive_filesystem_device": archive_device,
            "separate_filesystem_devices": separate_device,
            "target_storage_evidence": target_storage_evidence,
        },
        "checks": checks,
        "passed_drill_count": sum(check["passed"] is True for check in checks.values()),
        "required_drill_count": len(REQUIRED_STORAGE_DRILLS),
        "storage": {
            "cleanup_attempted": not config.keep_artifacts,
            "cleanup_passed": cleanup_passed,
            "workspace_retained": retained_run is not None or retained_archive is not None,
            "run_workspace": retained_run,
            "archive_workspace": retained_archive,
            "cleanup_errors": cleanup_errors,
        },
        "elapsed_seconds": time.perf_counter() - started,
        "limitations": [
            "Host scope validates implementation behavior but cannot qualify target durable storage.",
            "Target evidence requires separate scratch/archive filesystem devices and explicit scope.",
            "The 24-hour concurrent training and cleanup soak remains an independent gate.",
        ],
    }


def _run_drill(
    name: str,
    drill: Callable[[Path, Path], dict[str, Any]],
    run_workspace: Path,
    archive_workspace: Path,
) -> dict[str, Any]:
    try:
        observed = drill(run_workspace / name, archive_workspace / name)
        return {"passed": True, "observed": observed, "error": None}
    except (AssertionError, KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        return {
            "passed": False,
            "observed": {},
            "error": {"type": type(error).__name__, "message": str(error)},
        }


def _archive_corruption_rejected(run_root: Path, archive_root: Path) -> dict[str, Any]:
    manager, archive = _case(run_root, archive_root)
    _register_checkpoint_group(manager, step=1)
    receipt = archive.archive_checkpoint_group(manager, "step-00000001", now=10)
    archive_directory = _file_uri_path(receipt.archive_uri)
    object_path = archive_directory / receipt.objects[0].archive_relative_path
    object_path.write_bytes(b"intentionally-corrupted")
    verification_error = _expect_failure(
        lambda: archive.verify_checkpoint_group("step-00000001"),
        ValueError,
        message_contains="verification failed",
    )
    restore_destination = run_root / "restore-must-not-publish"
    restore_error = _expect_failure(
        lambda: archive.restore_checkpoint_group("step-00000001", restore_destination),
        ValueError,
        message_contains="verification failed",
    )
    _assert(not restore_destination.exists(), "corrupt archive published a restore destination")
    return {
        "verification_error": verification_error,
        "restore_error": restore_error,
        "restore_destination_published": restore_destination.exists(),
    }


def _source_mutation_rejected(run_root: Path, archive_root: Path) -> dict[str, Any]:
    manager, archive = _case(run_root, archive_root)
    contents = _register_checkpoint_group(manager, step=1)
    source = run_root / "checkpoints" / "step-00000001" / next(iter(contents))
    source.write_bytes(b"mutated-after-registration")
    error = _expect_failure(
        lambda: archive.archive_checkpoint_group(manager, "step-00000001"),
        ValueError,
        message_contains="changed after registration",
    )
    records = manager.artifacts(checkpoint_group="step-00000001")
    _assert(all(record.state == "complete" for record in records), "source group became durable")
    _assert(all(record.lease_owner is None for record in records), "archive lease was not released")
    _assert(not list(archive.namespace_root.glob("checkpoint-*")), "partial archive was published")
    return {"error": error, "group_states": sorted({record.state for record in records})}


def _partial_checkpoint_group_protected(run_root: Path, archive_root: Path) -> dict[str, Any]:
    manager, archive = _case(run_root, archive_root)
    checkpoint = run_root / "checkpoints" / "step-00000001"
    checkpoint.mkdir(parents=True)
    states = {"bundle-manifest.json": "complete", "rank-00000.distcp": "writing"}
    for name, state in states.items():
        path = checkpoint / name
        path.write_bytes(name.encode())
        manager.register(
            f"step-00000001:{name}",
            path,
            kind="checkpoint",
            state=state,
            recoverable=True,
            checkpoint_step=1,
            checkpoint_group="step-00000001",
            created_at=0,
        )
    error = _expect_failure(
        lambda: archive.archive_checkpoint_group(manager, "step-00000001"),
        ValueError,
        message_contains="not complete",
    )
    plan = manager.plan_cleanup(
        disk=DiskSnapshot(total_bytes=1000, used_bytes=950, free_bytes=50),
        now=7200,
    )
    _assert(not plan.selected_artifact_ids, "partial checkpoint member was selected by GC")
    _assert(all(path.exists() for path in checkpoint.iterdir()), "partial group file was removed")
    return {
        "archive_error": error,
        "selected_artifact_ids": list(plan.selected_artifact_ids),
        "pause_required": plan.pause_required_after_plan,
    }


def _competing_archiver_rejected(run_root: Path, archive_root: Path) -> dict[str, Any]:
    manager, archive = _case(run_root, archive_root)
    _register_checkpoint_group(manager, step=1)
    records = manager.artifacts(checkpoint_group="step-00000001")
    contested = records[0]
    manager.acquire_lease(contested.artifact_id, owner="archiver-a", ttl_seconds=100, now=10)
    error = _expect_failure(
        lambda: archive.archive_checkpoint_group(manager, "step-00000001", now=20),
        RuntimeError,
        message_contains="active lease",
    )
    after = manager.artifacts(checkpoint_group="step-00000001")
    owner_by_id = {record.artifact_id: record.lease_owner for record in after}
    _assert(owner_by_id[contested.artifact_id] == "archiver-a", "active lease was taken over")
    _assert(not list(archive.namespace_root.glob("checkpoint-*")), "competing archive published")
    manager.release_lease(contested.artifact_id, owner="archiver-a", now=21)
    return {"error": error, "contested_artifact_id": contested.artifact_id}


def _stale_gc_plan_rejected(run_root: Path, archive_root: Path) -> dict[str, Any]:
    manager, _ = _case(run_root, archive_root)
    cache = run_root / "cache.bin"
    cache.write_bytes(b"cache")
    manager.register("cache", cache, kind="cache", created_at=0)
    plan = manager.plan_cleanup(
        disk=DiskSnapshot(total_bytes=1000, used_bytes=700, free_bytes=300),
        now=20,
    )
    manager.set_pinned("cache", pinned=True, now=21)
    error = _expect_failure(
        lambda: manager.apply_cleanup(plan, dry_run=False),
        RuntimeError,
        message_contains="stale",
    )
    _assert(cache.exists(), "stale cleanup plan removed the artifact")
    _assert(manager.artifact("cache").pinned, "pin transition was lost")
    return {"error": error, "manifest_generation": plan.manifest_generation}


def _hard_watermark_protected_pause(run_root: Path, archive_root: Path) -> dict[str, Any]:
    manager, _ = _case(run_root, archive_root)
    _register_checkpoint_group(manager, step=1)
    pinned = run_root / "pinned.cache"
    leased = run_root / "leased.cache"
    unknown = run_root / "unknown-user-file.txt"
    for path in (pinned, leased, unknown):
        path.write_bytes(path.name.encode())
    manager.register("pinned", pinned, kind="cache", created_at=0)
    manager.register("leased", leased, kind="cache", created_at=0)
    manager.set_pinned("pinned", pinned=True, now=10)
    manager.acquire_lease("leased", owner="trainer", ttl_seconds=100, now=10)
    plan = manager.plan_cleanup(
        disk=DiskSnapshot(total_bytes=1000, used_bytes=950, free_bytes=50),
        now=20,
    )
    _assert(plan.pause_required_after_plan, "hard watermark did not request a pause")
    _assert(not plan.selected_artifact_ids, "protected artifact was selected at hard watermark")
    _assert(all(path.exists() for path in (pinned, leased, unknown)), "protected file was removed")
    return {
        "used_fraction": plan.disk.used_fraction,
        "pause_required": plan.pause_required_after_plan,
        "selected_artifact_ids": list(plan.selected_artifact_ids),
    }


def _local_loss_archive_restore(run_root: Path, archive_root: Path) -> dict[str, Any]:
    manager, archive = _case(run_root, archive_root)
    expected = _register_checkpoint_group(manager, step=1)
    _register_checkpoint_group(manager, step=2)
    first_receipt = archive.archive_checkpoint_group(manager, "step-00000001", now=10)
    archive.archive_checkpoint_group(manager, "step-00000002", now=11)
    plan = manager.plan_cleanup(
        disk=DiskSnapshot(total_bytes=1000, used_bytes=850, free_bytes=150),
        now=20,
    )
    first_ids = {
        record.artifact_id
        for record in manager.artifacts(checkpoint_group="step-00000001")
    }
    _assert(set(plan.selected_artifact_ids) == first_ids, "old checkpoint group not selected atomically")
    cleanup = manager.apply_cleanup(plan, dry_run=False)
    purge = manager.purge_trash(now=21)
    original = run_root / "checkpoints" / "step-00000001"
    original.rmdir()
    restored = archive.restore_checkpoint_group("step-00000001", original)
    actual = {
        path.relative_to(original).as_posix(): path.read_bytes()
        for path in original.rglob("*")
        if path.is_file()
    }
    _assert(actual == expected, "restored checkpoint bytes do not match the source")
    return {
        "archive_content_sha256": first_receipt.content_sha256,
        "restore_probe_passed": restored.restore_probe_passed,
        "trashed_artifact_ids": list(cleanup.trashed_artifact_ids),
        "purged_artifact_ids": purge["deleted_artifact_ids"],
        "restored_files": sorted(actual),
    }


def _archive_unavailable_fail_closed(run_root: Path, archive_root: Path) -> dict[str, Any]:
    manager, archive = _case(run_root, archive_root)
    _register_checkpoint_group(manager, step=1)
    archive.namespace_root.rmdir()
    archive.namespace_root.write_text("archive endpoint unavailable", encoding="utf-8")
    error = _expect_failure(
        lambda: archive.archive_checkpoint_group(manager, "step-00000001"),
        OSError,
    )
    records = manager.artifacts(checkpoint_group="step-00000001")
    _assert(all(record.state == "complete" for record in records), "local recovery group changed")
    _assert(all(record.lease_owner is None for record in records), "failed archive leaked a lease")
    _assert(
        all((run_root / record.relative_path).is_file() for record in records),
        "failed archive removed a local recovery file",
    )
    return {"error": error, "local_recovery_file_count": len(records)}


def _gc_restart_idempotent(run_root: Path, archive_root: Path) -> dict[str, Any]:
    manager, _ = _case(run_root, archive_root)
    cache = run_root / "restart.cache"
    cache.write_bytes(b"restart-safe")
    manager.register("restart-cache", cache, kind="cache", created_at=0)
    plan = manager.plan_cleanup(
        disk=DiskSnapshot(total_bytes=1000, used_bytes=700, free_bytes=300),
        now=20,
    )
    cleanup = manager.apply_cleanup(plan, dry_run=False)
    first_purge = manager.purge_trash(now=21)
    restarted = StorageLifecycleManager(run_root, policy=_policy())
    second_purge = restarted.purge_trash(now=22)
    record = restarted.artifact("restart-cache")
    _assert(record.state == "deleted", "deleted artifact was revived after GC restart")
    _assert(not second_purge["deleted_artifact_ids"], "GC restart repeated a deletion")
    return {
        "trashed_artifact_ids": list(cleanup.trashed_artifact_ids),
        "first_purge": first_purge,
        "second_purge": second_purge,
        "final_state": record.state,
    }


class _DrillClock:
    def __init__(self, *, allowed_sleeps: int | None = None) -> None:
        self.current = 0.0
        self.allowed_sleeps = allowed_sleeps

    def monotonic(self) -> float:
        return self.current

    def sleep(self, seconds: float) -> None:
        if self.allowed_sleeps is not None:
            if self.allowed_sleeps <= 0:
                raise RuntimeError("simulated storage supervisor process loss")
            self.allowed_sleeps -= 1
        self.current += seconds


def _storage_supervisor_resume_continuity(
    run_root: Path,
    archive_root: Path,
) -> dict[str, Any]:
    report_path = run_root / "storage-heartbeat.json"
    first_clock = _DrillClock(allowed_sleeps=1)
    interruption = _expect_failure(
        lambda: run_storage_supervisor(
            run_root,
            archive_root,
            namespace="resume-drill",
            duration_seconds=2,
            poll_interval_seconds=1,
            report_path=report_path,
            disk_snapshot_provider=lambda _: DiskSnapshot(1000, 100, 900),
            monotonic=first_clock.monotonic,
            sleep=first_clock.sleep,
        ),
        RuntimeError,
        message_contains="simulated storage supervisor process loss",
    )
    encoded_prior = report_path.read_bytes()
    prior = json.loads(encoded_prior)
    _assert(prior["status"] == "running", "interrupted heartbeat was not resumable")
    _assert(prior["elapsed_seconds"] == 1, "unobserved downtime entered the heartbeat")

    second_clock = _DrillClock()
    resumed = run_storage_supervisor(
        run_root,
        archive_root,
        namespace="resume-drill",
        duration_seconds=2,
        poll_interval_seconds=1,
        report_path=report_path,
        resume=True,
        disk_snapshot_provider=lambda _: DiskSnapshot(1000, 100, 900),
        monotonic=second_clock.monotonic,
        sleep=second_clock.sleep,
    )
    continuity = resumed["continuity"]
    expected_digest = hashlib.sha256(encoded_prior).hexdigest()
    _assert(resumed["status"] == "completed", "resumed supervisor did not complete")
    _assert(resumed["elapsed_seconds"] == 2, "resumed elapsed time is not conservative")
    _assert(continuity["qualification_eligible"] is True, "running resume lost eligibility")
    _assert(
        continuity["prior_report_sha256s"] == [expected_digest],
        "resumed report did not bind the interrupted heartbeat",
    )
    _assert(
        continuity["prior_session_statuses"] == ["running"],
        "resumed report did not preserve the prior status",
    )
    _assert(
        continuity["unobserved_time_counted"] is False,
        "supervisor downtime was counted toward qualification",
    )
    return {
        "interruption": interruption,
        "prior_report_sha256": expected_digest,
        "session_count": continuity["session_count"],
        "prior_session_statuses": continuity["prior_session_statuses"],
        "elapsed_seconds": resumed["elapsed_seconds"],
        "unobserved_time_counted": continuity["unobserved_time_counted"],
    }


def _storage_supervisor_stale_training_heartbeat_rejected(
    run_root: Path,
    archive_root: Path,
) -> dict[str, Any]:
    run_root.mkdir(parents=True)
    training_report_path = run_root / "training-report.json"
    training_report_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "stage": "M1_350m_distributed_smoke",
                "status": "running",
                "runtime_executed": True,
                "generated_at": "1970-01-01T00:00:00+00:00",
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
                    "qualification_id": "stale-heartbeat-drill",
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
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    report = run_storage_supervisor(
        run_root,
        archive_root,
        namespace="stale-heartbeat-drill",
        duration_seconds=0,
        training_report_path=training_report_path,
        disk_snapshot_provider=lambda _: DiskSnapshot(1000, 100, 900),
    )
    _assert(report["status"] == "failed", "stale training heartbeat was accepted")
    _assert(report["cycle_count"] == 0, "storage mutated before heartbeat rejection")
    errors = report["errors"]
    _assert(len(errors) == 1, "stale heartbeat did not produce one cycle error")
    _assert("stale" in errors[0]["message"], "stale heartbeat error was not explicit")
    return {
        "status": report["status"],
        "cycle_count": report["cycle_count"],
        "error": errors[0],
        "qualification_passed": report["qualification_passed"],
    }


def _joint_soak_training_failure_stops_storage(
    run_root: Path,
    archive_root: Path,
) -> dict[str, Any]:
    training_report = run_root / "training.json"
    training_supervisor_report = run_root / "training-supervisor.json"
    preemption_file = run_root / "preemption.request"
    child_script = """
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

report = Path(sys.argv[1])
temporary = report.with_suffix('.partial')
payload = {
    'schema_version': 1,
    'stage': 'M1_350m_distributed_smoke',
    'status': 'running',
    'runtime_executed': True,
    'generated_at': datetime.now(timezone.utc).isoformat(),
    'config': {
        'architecture': 'hybrid',
        'delta_backend': 'fla-gdn2',
        'model_variant': '350m',
        'strategy': 'fsdp',
        'dtype': 'bfloat16',
        'sequence_length': 512,
        'micro_batch_size': 1,
        'gradient_accumulation_steps': 8,
        'total_steps': 100,
        'checkpoint_every_steps': 10,
        'storage_gc_every_steps': 10,
        'qualification_id': 'joint-failure-drill',
        'code_revision': '0123456789abcdef',
    },
    'distributed': {
        'backend': 'nccl',
        'world_size': 2,
        'device': 'cuda:0',
        'multi_process_evidence': True,
    },
    'data': {'manifest_content_sha256': 'b' * 64},
    'progress': {'current_global_step': 1},
    'safety': {
        'atomic_progress_report': True,
        'cross_rank_loss_finite_vote': True,
        'cross_rank_gradient_finite_vote': True,
        'optimizer_step_after_global_finite_vote': True,
        'coordinated_preemption_checkpoint': True,
        'automatic_verified_checkpoint_selection': True,
        'checkpoint_storage_admission_before_write': True,
    },
}
temporary.write_text(json.dumps(payload), encoding='utf-8')
os.replace(temporary, report)
time.sleep(0.2)
raise SystemExit(2)
"""
    command = [
        sys.executable,
        "-c",
        child_script,
        str(training_report),
        "m1-train-supervise",
        "--training-report",
        str(training_report),
        "--report",
        str(training_supervisor_report),
        "--attempt-report-directory",
        str(run_root / "attempts"),
        "--preemption-file",
        str(preemption_file),
        "--",
        "m1-train",
        "--auto-resume",
        "--report",
        str(training_report),
        "--run-directory",
        str(run_root),
        "--architecture",
        "hybrid",
        "--delta-backend",
        "fla-gdn2",
        "--qualification-id",
        "joint-failure-drill",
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
    report = run_m1_soak_supervisor(
        command,
        run_root=run_root,
        archive_root=archive_root,
        training_report_path=training_report,
        training_supervisor_report_path=training_supervisor_report,
        storage_report_path=run_root / "storage.json",
        report_path=run_root / "joint.json",
        config=M1SoakSupervisorConfig(
            duration_seconds=5,
            poll_interval_seconds=1,
            training_heartbeat_timeout_seconds=5,
            training_ready_timeout_seconds=2,
            monitor_interval_seconds=0.02,
            coincident_exit_grace_seconds=0.05,
            post_storage_training_timeout_seconds=1,
            shutdown_grace_seconds=0.2,
            archive_namespace="joint-failure-drill",
        ),
    )
    _assert(
        report["status"] == "training_exited_before_storage",
        "training failure did not fail the joint soak",
    )
    storage_terminations = [
        item for item in report["terminations"] if item["process"] == "storage"
    ]
    _assert(len(storage_terminations) == 1, "storage peer was not terminated")
    _assert(
        storage_terminations[0]["returncode"] is not None,
        "storage peer remained alive after joint failure",
    )
    return {
        "status": report["status"],
        "training_returncode": report["processes"]["training"]["returncode"],
        "storage_termination": storage_terminations[0],
        "joint_report_published": (run_root / "joint.json").is_file(),
    }


def _joint_soak_crash_resume_continuity(
    run_root: Path,
    archive_root: Path,
) -> dict[str, Any]:
    training_report = run_root / "training.json"
    training_supervisor_report = run_root / "training-supervisor.json"
    storage_report = run_root / "storage.json"
    joint_report = run_root / "joint.json"
    preemption_file = run_root / "preemption.request"
    child_script = """
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

training_report = Path(sys.argv[1])
supervisor_report = Path(sys.argv[2])
safety = {
    'atomic_progress_report': True,
    'cross_rank_loss_finite_vote': True,
    'cross_rank_gradient_finite_vote': True,
    'optimizer_step_after_global_finite_vote': True,
    'coordinated_preemption_checkpoint': True,
    'automatic_verified_checkpoint_selection': True,
    'checkpoint_storage_admission_before_write': True,
}

def publish(path, payload):
    temporary = path.with_suffix(path.suffix + '.partial')
    temporary.write_text(json.dumps(payload), encoding='utf-8')
    os.replace(temporary, path)

def training_payload(status, step):
    return {
        'schema_version': 1,
        'stage': 'M1_350m_distributed_smoke',
        'status': status,
        'runtime_executed': True,
        'generated_at': datetime.now(timezone.utc).isoformat(),
        'config': {
            'architecture': 'hybrid',
            'delta_backend': 'fla-gdn2',
            'model_variant': '350m',
            'strategy': 'fsdp',
            'dtype': 'bfloat16',
            'sequence_length': 512,
            'micro_batch_size': 1,
            'gradient_accumulation_steps': 8,
            'total_steps': 100,
            'checkpoint_every_steps': 10,
            'storage_gc_every_steps': 10,
            'qualification_id': 'joint-resume-drill',
            'code_revision': '0123456789abcdef',
        },
        'distributed': {
            'backend': 'nccl',
            'world_size': 2,
            'device': 'cuda:0',
            'multi_process_evidence': True,
        },
        'data': {'manifest_content_sha256': 'b' * 64},
        'progress': {'current_global_step': step},
        'safety': safety,
    }

publish(
    supervisor_report,
    {
        'schema_version': 1,
        'stage': 'M1_training_restart_supervisor',
        'status': 'running',
        'passed': False,
    },
)
for step in range(1, 101):
    publish(training_report, training_payload('running', step))
    time.sleep(0.05)
publish(training_report, training_payload('completed_runtime_smoke', 100))
publish(
    supervisor_report,
    {
        'schema_version': 1,
        'stage': 'M1_training_restart_supervisor',
        'status': 'completed',
        'passed': True,
    },
)
"""

    def training_command(attempt_name: str) -> list[str]:
        return [
            sys.executable,
            "-c",
            child_script,
            str(training_report),
            str(training_supervisor_report),
            "m1-train-supervise",
            "--training-report",
            str(training_report),
            "--report",
            str(training_supervisor_report),
            "--attempt-report-directory",
            str(run_root / attempt_name),
            "--preemption-file",
            str(preemption_file),
            "--",
            "m1-train",
            "--auto-resume",
            "--report",
            str(training_report),
            "--run-directory",
            str(run_root),
            "--architecture",
            "hybrid",
            "--delta-backend",
            "fla-gdn2",
            "--qualification-id",
            "joint-resume-drill",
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

    config = M1SoakSupervisorConfig(
        duration_seconds=0.4,
        poll_interval_seconds=0.1,
        training_heartbeat_timeout_seconds=2,
        training_ready_timeout_seconds=2,
        monitor_interval_seconds=0.02,
        coincident_exit_grace_seconds=0.2,
        post_storage_training_timeout_seconds=3,
        shutdown_grace_seconds=0.2,
        archive_namespace="joint-resume-drill",
    )
    owner_command = [
        sys.executable,
        "-m",
        "tepid_h1.cli",
        "m1-soak-supervise",
        "--root",
        str(run_root),
        "--archive-root",
        str(archive_root),
        "--archive-namespace",
        config.archive_namespace,
        "--training-report",
        str(training_report),
        "--training-supervisor-report",
        str(training_supervisor_report),
        "--storage-report",
        str(storage_report),
        "--report",
        str(joint_report),
        "--duration-seconds",
        str(config.duration_seconds),
        "--poll-interval-seconds",
        str(config.poll_interval_seconds),
        "--training-heartbeat-timeout-seconds",
        str(config.training_heartbeat_timeout_seconds),
        "--training-ready-timeout-seconds",
        str(config.training_ready_timeout_seconds),
        "--monitor-interval-seconds",
        str(config.monitor_interval_seconds),
        "--coincident-exit-grace-seconds",
        str(config.coincident_exit_grace_seconds),
        "--post-storage-training-timeout-seconds",
        str(config.post_storage_training_timeout_seconds),
        "--shutdown-grace-seconds",
        str(config.shutdown_grace_seconds),
        "--",
        *training_command("attempts-session-1"),
    ]
    owner = subprocess.Popen(
        owner_command,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    prior_processes: list[dict[str, Any]] = []
    prior_joint_bytes = b""
    try:
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline:
            try:
                joint_payload = json.loads(joint_report.read_text(encoding="utf-8"))
                storage_payload = json.loads(storage_report.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                time.sleep(0.02)
                continue
            if (
                joint_payload.get("status") == "running"
                and storage_payload.get("status") == "running"
            ):
                prior_processes = list(joint_payload["processes"].values())
                prior_joint_bytes = joint_report.read_bytes()
                break
            time.sleep(0.02)
        _assert(bool(prior_processes), "joint owner did not publish running process evidence")
        owner.kill()
        owner.wait(timeout=2)

        rejection = _expect_failure(
            lambda: run_m1_soak_supervisor(
                training_command("attempts-session-2"),
                run_root=run_root,
                archive_root=archive_root,
                training_report_path=training_report,
                training_supervisor_report_path=training_supervisor_report,
                storage_report_path=storage_report,
                report_path=joint_report,
                config=config,
                resume=True,
            ),
            RuntimeError,
            message_contains="still active",
        )
        _assert(
            joint_report.read_bytes() == prior_joint_bytes,
            "rejected resume overwrote prior joint evidence",
        )

        for process in prior_processes:
            try:
                os.killpg(int(process["process_group_id"]), signal.SIGTERM)
            except ProcessLookupError:
                pass
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline and any(
            _process_group_active(process) for process in prior_processes
        ):
            time.sleep(0.02)
        _assert(
            not any(_process_group_active(process) for process in prior_processes),
            "prior process groups did not stop before recovery",
        )

        resumed = run_m1_soak_supervisor(
            training_command("attempts-session-2"),
            run_root=run_root,
            archive_root=archive_root,
            training_report_path=training_report,
            training_supervisor_report_path=training_supervisor_report,
            storage_report_path=storage_report,
            report_path=joint_report,
            config=config,
            resume=True,
        )
        continuity = resumed["continuity"]
        _assert(
            resumed["status"] == "completed",
            f"joint crash resume did not complete: {resumed['status']}: {resumed['error']}",
        )
        _assert(continuity["session_count"] == 2, "joint session count did not advance")
        _assert(continuity["qualification_eligible"] is True, "resume lost eligibility")
        _assert(
            len(continuity["prior_report_sha256s"]) == 1,
            "prior joint report SHA was not bound",
        )
        _assert(
            len(continuity["prior_storage_report_sha256s"]) == 1,
            "prior storage report SHA was not bound",
        )
        return {
            "live_orphan_rejection": rejection,
            "prior_report_preserved_on_rejection": True,
            "resumed_status": resumed["status"],
            "session_count": continuity["session_count"],
            "prior_joint_report_sha256": continuity["prior_report_sha256s"][0],
            "prior_storage_report_sha256": continuity[
                "prior_storage_report_sha256s"
            ][0],
            "prior_process_groups_stopped": continuity["recovery_checks"][0][
                "prior_process_groups_stopped"
            ],
        }
    finally:
        if owner.poll() is None:
            owner.kill()
            owner.wait(timeout=2)
        for process in prior_processes:
            try:
                os.killpg(int(process["process_group_id"]), signal.SIGKILL)
            except ProcessLookupError:
                pass


def _case(
    run_root: Path,
    archive_root: Path,
) -> tuple[StorageLifecycleManager, FilesystemCheckpointArchive]:
    run_root.mkdir(parents=True)
    archive_root.mkdir(parents=True)
    return (
        StorageLifecycleManager(run_root, policy=_policy()),
        FilesystemCheckpointArchive(archive_root, namespace="fault-drill"),
    )


def _policy() -> StoragePolicy:
    return StoragePolicy(
        target_fraction=0.50,
        soft_fraction=0.60,
        high_fraction=0.70,
        critical_fraction=0.80,
        hard_fraction=0.90,
        retain_recent_checkpoints=1,
        stale_writing_seconds=10,
        cache_ttl_seconds=10,
        diagnostic_ttl_seconds=10,
        trash_grace_seconds=0,
    )


def _register_checkpoint_group(manager: StorageLifecycleManager, *, step: int) -> dict[str, bytes]:
    group = f"step-{step:08d}"
    checkpoint = manager.root / "checkpoints" / group
    checkpoint.mkdir(parents=True)
    contents = {
        "bundle-manifest.json": f"bundle-{step}".encode(),
        ".metadata": f"metadata-{step}".encode(),
        "rank-00000.distcp": f"rank-{step}".encode(),
    }
    for name, content in contents.items():
        path = checkpoint / name
        path.write_bytes(content)
        manager.register(
            f"{group}:{name}",
            path,
            kind="checkpoint",
            recoverable=True,
            checkpoint_step=step,
            checkpoint_group=group,
            created_at=float(step),
        )
    return contents


def _expect_failure(
    action: Callable[[], Any],
    expected: type[BaseException],
    *,
    message_contains: str | None = None,
) -> dict[str, str]:
    try:
        action()
    except expected as error:
        message = str(error)
        if message_contains is not None and message_contains not in message:
            raise AssertionError(
                f"expected error containing {message_contains!r}, received {message!r}"
            ) from error
        return {"type": type(error).__name__, "message": message}
    raise AssertionError(f"expected {expected.__name__} was not raised")


def _file_uri_path(uri: str) -> Path:
    parsed = urlparse(uri)
    if parsed.scheme != "file" or parsed.netloc not in {"", "localhost"}:
        raise ValueError("archive receipt must contain a local file URI")
    return Path(unquote(parsed.path))


def _assert(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def _create_workspace(root_value: str | Path | None, *, prefix: str) -> Path:
    root: Path | None = None
    if root_value is not None:
        root = Path(root_value).expanduser().resolve()
        root.mkdir(parents=True, exist_ok=True)
        if root == Path(root.anchor) or len(root.parts) < 2:
            raise ValueError("qualification workspace root is too broad")
    return Path(tempfile.mkdtemp(prefix=prefix, dir=root))
