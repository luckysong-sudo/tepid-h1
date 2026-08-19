"""Long-running checkpoint archive and storage-GC supervisor."""
from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import stat
import statistics
import tempfile
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TextIO, TypeGuard

from .archive import FilesystemCheckpointArchive
from .lifecycle import ArtifactRecord, DiskSnapshot, StorageLifecycleManager, StoragePolicy

QUALIFICATION_SECONDS = 24 * 60 * 60
MAX_TRAINING_HEARTBEAT_AGE_SECONDS = 5 * 60
_MAX_RESUME_REPORT_BYTES = 64 * 1024 * 1024
_MAX_RESUME_SESSIONS = 100
_MAX_RECORDED_CYCLES = 10_000
_MAX_TRAINING_REPORT_BYTES = 64 * 1024 * 1024
_MAX_FUTURE_HEARTBEAT_SKEW_SECONDS = 60.0
_REQUIRED_TRAINING_SAFETY = (
    "atomic_progress_report",
    "cross_rank_loss_finite_vote",
    "cross_rank_gradient_finite_vote",
    "optimizer_step_after_global_finite_vote",
    "coordinated_preemption_checkpoint",
    "automatic_verified_checkpoint_selection",
    "checkpoint_storage_admission_before_write",
)


def run_storage_supervisor(
    run_root: str | Path,
    archive_root: str | Path,
    *,
    namespace: str = "m1",
    duration_seconds: float = QUALIFICATION_SECONDS,
    poll_interval_seconds: float = 60.0,
    apply_cleanup: bool = False,
    purge_expired_trash: bool = True,
    report_path: str | Path | None = None,
    training_report_path: str | Path | None = None,
    training_heartbeat_timeout_seconds: float = MAX_TRAINING_HEARTBEAT_AGE_SECONDS,
    resume: bool = False,
    policy: StoragePolicy | None = None,
    disk_snapshot_provider: Callable[[Path], DiskSnapshot] | None = None,
    monotonic: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Archive complete checkpoints and atomically report a bounded GC soak."""
    if (
        isinstance(duration_seconds, bool)
        or not isinstance(duration_seconds, (int, float))
        or not math.isfinite(duration_seconds)
        or duration_seconds < 0
    ):
        raise ValueError("duration_seconds must be finite and non-negative")
    if (
        isinstance(poll_interval_seconds, bool)
        or not isinstance(poll_interval_seconds, (int, float))
        or not math.isfinite(poll_interval_seconds)
        or poll_interval_seconds <= 0
    ):
        raise ValueError("poll_interval_seconds must be finite and positive")
    if (
        isinstance(training_heartbeat_timeout_seconds, bool)
        or not isinstance(training_heartbeat_timeout_seconds, (int, float))
        or not math.isfinite(training_heartbeat_timeout_seconds)
        or training_heartbeat_timeout_seconds <= 0
    ):
        raise ValueError("training_heartbeat_timeout_seconds must be finite and positive")
    if (
        duration_seconds >= QUALIFICATION_SECONDS
        and training_heartbeat_timeout_seconds > MAX_TRAINING_HEARTBEAT_AGE_SECONDS
    ):
        raise ValueError(
            "qualification training heartbeat timeout cannot exceed "
            f"{MAX_TRAINING_HEARTBEAT_AGE_SECONDS} seconds"
        )
    if (
        duration_seconds >= QUALIFICATION_SECONDS
        and poll_interval_seconds > training_heartbeat_timeout_seconds
    ):
        raise ValueError(
            "qualification poll_interval_seconds cannot exceed the training heartbeat timeout"
        )
    maximum_cycles = math.ceil(duration_seconds / poll_interval_seconds) + 1
    if maximum_cycles > _MAX_RECORDED_CYCLES:
        raise ValueError(
            f"storage supervisor configuration exceeds {_MAX_RECORDED_CYCLES} cycles"
        )
    if not isinstance(resume, bool):
        raise TypeError("resume must be boolean")
    manager = StorageLifecycleManager(run_root, policy=policy)
    archive = FilesystemCheckpointArchive(archive_root, namespace=namespace)
    archive.validate_storage_boundary(manager)
    snapshot_provider = disk_snapshot_provider or DiskSnapshot.from_path
    resolved_report_path = _validated_report_path(report_path, resume=resume)
    resolved_training_report_path = _validated_training_report_path(
        training_report_path,
        supervisor_report_path=resolved_report_path,
        qualification_required=duration_seconds >= QUALIFICATION_SECONDS,
    )
    with _storage_supervisor_lock(manager):
        return _run_storage_supervisor_loop(
            manager,
            archive,
            duration_seconds=duration_seconds,
            poll_interval_seconds=poll_interval_seconds,
            apply_cleanup=apply_cleanup,
            purge_expired_trash=purge_expired_trash,
            report_path=resolved_report_path,
            training_report_path=resolved_training_report_path,
            training_heartbeat_timeout_seconds=training_heartbeat_timeout_seconds,
            resume=resume,
            snapshot_provider=snapshot_provider,
            monotonic=monotonic,
            sleep=sleep,
        )


def _run_storage_supervisor_loop(
    manager: StorageLifecycleManager,
    archive: FilesystemCheckpointArchive,
    *,
    duration_seconds: float,
    poll_interval_seconds: float,
    apply_cleanup: bool,
    purge_expired_trash: bool,
    report_path: Path | None,
    training_report_path: Path | None,
    training_heartbeat_timeout_seconds: float,
    resume: bool,
    snapshot_provider: Callable[[Path], DiskSnapshot],
    monotonic: Callable[[], float],
    sleep: Callable[[float], None],
) -> dict[str, Any]:
    state = _initial_supervisor_state(
        manager,
        archive,
        duration_seconds=duration_seconds,
        poll_interval_seconds=poll_interval_seconds,
        apply_cleanup=apply_cleanup,
        purge_expired_trash=purge_expired_trash,
        report_path=report_path,
        training_report_path=training_report_path,
        training_heartbeat_timeout_seconds=training_heartbeat_timeout_seconds,
        resume=resume,
    )
    started_wall = state["started_wall"]
    started = monotonic()
    cycles = state["cycles"]
    archived_groups = state["archived_groups"]
    errors = state["errors"]
    elapsed_offset = state["elapsed_offset"]
    continuity = state["continuity"]

    while True:
        cycle_started_wall = time.time()
        cycle_started = monotonic()
        try:
            training_heartbeat = (
                None
                if training_report_path is None
                else sample_training_heartbeat(
                    training_report_path,
                    timeout_seconds=training_heartbeat_timeout_seconds,
                    previous=_latest_training_heartbeat(cycles),
                )
            )
            groups: dict[str, list[ArtifactRecord]] = {}
            for record in manager.artifacts(kind="checkpoint"):
                if record.checkpoint_group is not None:
                    groups.setdefault(record.checkpoint_group, []).append(record)

            archives: list[dict[str, Any]] = []
            for checkpoint_group, records in sorted(
                groups.items(),
                key=lambda item: _checkpoint_group_sort_key(item[1]),
            ):
                states = {record.state for record in records}
                if not states <= {"complete", "durable"} or "complete" not in states:
                    continue
                receipt = archive.archive_checkpoint_group(manager, checkpoint_group)
                latest_source_time = max(record.created_at for record in records)
                archives.append(
                    {
                        **receipt.to_dict(),
                        "archive_lag_seconds": max(
                            0.0,
                            receipt.created_at - latest_source_time,
                        ),
                    }
                )
                archived_groups.add(checkpoint_group)

            purge = (
                manager.purge_trash()
                if purge_expired_trash and apply_cleanup
                else {"schema_version": 1, "deleted_artifact_ids": [], "deleted_bytes": 0}
            )
            disk = snapshot_provider(manager.root)
            plan = manager.plan_cleanup(disk=disk)
            cleanup = manager.apply_cleanup(plan, dry_run=not apply_cleanup)
            cycles.append(
                {
                    "cycle": len(cycles) + 1,
                    "started_at": cycle_started_wall,
                    "completed_at": time.time(),
                    "cycle_seconds": max(0.0, monotonic() - cycle_started),
                    "disk": {
                        "total_bytes": disk.total_bytes,
                        "used_bytes": disk.used_bytes,
                        "free_bytes": disk.free_bytes,
                        "used_fraction": disk.used_fraction,
                    },
                    "archives": archives,
                    "purge": purge,
                    "cleanup": cleanup.to_dict(),
                    "managed_storage": _managed_storage_snapshot(manager),
                    "training_heartbeat": training_heartbeat,
                }
            )
        except (KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
            errors.append(
                {
                    "cycle": len(cycles) + 1,
                    "occurred_at": datetime.now(timezone.utc).isoformat(),
                    "type": type(error).__name__,
                    "message": str(error),
                }
            )
            report = _build_report(
                manager,
                archive,
                status="failed",
                started_wall=started_wall,
                elapsed_seconds=elapsed_offset + max(0.0, monotonic() - started),
                duration_seconds=duration_seconds,
                poll_interval_seconds=poll_interval_seconds,
                apply_cleanup=apply_cleanup,
                purge_expired_trash=purge_expired_trash,
                cycles=cycles,
                archived_groups=archived_groups,
                errors=errors,
                report_path=report_path,
                training_report_path=training_report_path,
                training_heartbeat_timeout_seconds=training_heartbeat_timeout_seconds,
                continuity=continuity,
            )
            _write_report(report, report_path)
            return report

        elapsed_seconds = elapsed_offset + max(0.0, monotonic() - started)
        if plan.pause_required_after_plan:
            status = "hard_watermark_pause_required"
        elif elapsed_seconds >= duration_seconds:
            status = "completed"
        else:
            status = "running"
        report = _build_report(
            manager,
            archive,
            status=status,
            started_wall=started_wall,
            elapsed_seconds=elapsed_seconds,
            duration_seconds=duration_seconds,
            poll_interval_seconds=poll_interval_seconds,
            apply_cleanup=apply_cleanup,
            purge_expired_trash=purge_expired_trash,
            cycles=cycles,
            archived_groups=archived_groups,
            errors=errors,
            report_path=report_path,
            training_report_path=training_report_path,
            training_heartbeat_timeout_seconds=training_heartbeat_timeout_seconds,
            continuity=continuity,
        )
        _write_report(report, report_path)
        if status != "running":
            return report
        sleep(min(poll_interval_seconds, duration_seconds - elapsed_seconds))


def _validated_report_path(
    report_path: str | Path | None,
    *,
    resume: bool,
) -> Path | None:
    if report_path is None:
        if resume:
            raise ValueError("resume requires report_path")
        return None
    requested = Path(report_path).expanduser().absolute()
    if requested.is_symlink():
        raise ValueError("storage supervisor report cannot be a symbolic link")
    if resume:
        if not requested.is_file():
            raise FileNotFoundError("resume report does not exist")
    elif requested.exists():
        raise FileExistsError("fresh storage supervisor report must not already exist")
    return requested.resolve(strict=resume)


def _validated_training_report_path(
    training_report_path: str | Path | None,
    *,
    supervisor_report_path: Path | None,
    qualification_required: bool,
) -> Path | None:
    if training_report_path is None:
        if qualification_required:
            raise ValueError("24-hour qualification requires training_report_path")
        return None
    requested = Path(training_report_path).expanduser().absolute()
    if requested.is_symlink() or not requested.is_file():
        raise ValueError("training report must be a regular non-symlink file")
    resolved = requested.resolve(strict=True)
    if supervisor_report_path is not None and resolved == supervisor_report_path:
        raise ValueError("training report and storage supervisor report must be different files")
    return resolved


def _latest_training_heartbeat(
    cycles: list[dict[str, Any]],
) -> dict[str, Any] | None:
    if not cycles:
        return None
    value = cycles[-1].get("training_heartbeat")
    return value if isinstance(value, dict) else None


def sample_training_heartbeat(
    path: Path,
    *,
    timeout_seconds: float,
    previous: dict[str, Any] | None,
) -> dict[str, Any]:
    encoded = _read_training_heartbeat_bytes(path)
    try:
        payload = json.loads(encoded)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("training heartbeat is not valid JSON") from error
    if not isinstance(payload, dict):
        raise TypeError("training heartbeat root must be an object")
    if (
        payload.get("schema_version") != 1
        or payload.get("stage") != "M1_350m_distributed_smoke"
        or payload.get("status") != "running"
        or payload.get("runtime_executed") is not True
    ):
        raise ValueError("training heartbeat is not an active M1 runtime report")

    generated_at = payload.get("generated_at")
    generated_timestamp = _utc_timestamp(generated_at)
    observed_timestamp = time.time()
    age_seconds = observed_timestamp - generated_timestamp
    if age_seconds < -_MAX_FUTURE_HEARTBEAT_SKEW_SECONDS:
        raise ValueError("training heartbeat timestamp is implausibly far in the future")
    if age_seconds > timeout_seconds:
        raise ValueError(
            f"training heartbeat is stale by {age_seconds:.3f} seconds "
            f"(limit {timeout_seconds:.3f})"
        )

    config = payload.get("config")
    distributed = payload.get("distributed")
    data = payload.get("data")
    progress = payload.get("progress")
    safety = payload.get("safety")
    if not all(
        isinstance(value, dict)
        for value in (config, distributed, data, progress, safety)
    ):
        raise ValueError("training heartbeat is missing governed runtime sections")
    assert isinstance(config, dict)
    assert isinstance(distributed, dict)
    assert isinstance(data, dict)
    assert isinstance(progress, dict)
    assert isinstance(safety, dict)
    current_step = progress.get("current_global_step")
    manifest_sha256 = data.get("manifest_content_sha256")
    architecture = config.get("architecture")
    delta_backend = config.get("delta_backend")
    target_eligible = (
        architecture in {"dense-baseline", "hybrid"}
        and (
            (architecture == "dense-baseline" and delta_backend == "eager")
            or (architecture == "hybrid" and delta_backend == "fla-gdn2")
        )
        and config.get("model_variant") == "350m"
        and config.get("strategy") == "fsdp"
        and config.get("dtype") == "bfloat16"
        and _positive_integer(config.get("sequence_length"))
        and int(config["sequence_length"]) >= 512
        and _positive_integer(config.get("micro_batch_size"))
        and _positive_integer(config.get("gradient_accumulation_steps"))
        and _positive_integer(config.get("total_steps"))
        and int(config["total_steps"]) >= 100
        and _positive_integer(config.get("checkpoint_every_steps"))
        and _positive_integer(config.get("storage_gc_every_steps"))
        and _non_empty_string(config.get("qualification_id"))
        and _non_empty_string(config.get("code_revision"))
        and distributed.get("backend") == "nccl"
        and _positive_integer(distributed.get("world_size"))
        and int(distributed["world_size"]) >= 2
        and distributed.get("multi_process_evidence") is True
        and isinstance(distributed.get("device"), str)
        and distributed["device"].startswith("cuda")
        and _sha256_string(manifest_sha256)
        and _non_negative_integer(current_step)
        and all(safety.get(field) is True for field in _REQUIRED_TRAINING_SAFETY)
    )
    if not target_eligible:
        raise ValueError("training heartbeat does not satisfy the target 350M runtime contract")
    if not _non_negative_integer(current_step):
        raise ValueError("training heartbeat global step is invalid")

    contract = {
        "architecture": architecture,
        "delta_backend": delta_backend,
        "model_variant": config.get("model_variant"),
        "strategy": config.get("strategy"),
        "dtype": config.get("dtype"),
        "sequence_length": config.get("sequence_length"),
        "micro_batch_size": config.get("micro_batch_size"),
        "gradient_accumulation_steps": config.get("gradient_accumulation_steps"),
        "total_steps": config.get("total_steps"),
        "checkpoint_every_steps": config.get("checkpoint_every_steps"),
        "storage_gc_every_steps": config.get("storage_gc_every_steps"),
        "qualification_id": config.get("qualification_id"),
        "code_revision": config.get("code_revision"),
        "backend": distributed.get("backend"),
        "world_size": distributed.get("world_size"),
        "device": distributed.get("device"),
        "manifest_content_sha256": manifest_sha256,
    }
    if previous is not None:
        if previous.get("contract") != contract:
            raise ValueError("training heartbeat contract changed during the storage soak")
        if not _non_negative_integer(previous.get("current_global_step")):
            raise ValueError("prior training heartbeat step is invalid")
        if current_step < int(previous["current_global_step"]):
            raise ValueError("training heartbeat global step regressed")
        if not _finite_non_negative(previous.get("generated_timestamp")):
            raise ValueError("prior training heartbeat timestamp is invalid")
        if generated_timestamp < float(previous["generated_timestamp"]):
            raise ValueError("training heartbeat timestamp regressed")

    return {
        "schema_version": 1,
        "report_sha256": hashlib.sha256(encoded).hexdigest(),
        "generated_at": generated_at,
        "generated_timestamp": generated_timestamp,
        "observed_at": datetime.fromtimestamp(
            observed_timestamp,
            tz=timezone.utc,
        ).isoformat(),
        "age_seconds": max(0.0, age_seconds),
        "status": "running",
        "runtime_executed": True,
        "current_global_step": current_step,
        "target_eligible": True,
        "contract": contract,
    }


def _read_training_heartbeat_bytes(path: Path) -> bytes:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(path, flags)
    try:
        file_stat = os.fstat(descriptor)
        if not stat.S_ISREG(file_stat.st_mode):
            raise ValueError("training heartbeat must remain a regular file")
        if file_stat.st_size <= 0 or file_stat.st_size > _MAX_TRAINING_REPORT_BYTES:
            raise ValueError("training heartbeat size is outside the allowed range")
        with os.fdopen(descriptor, "rb") as handle:
            descriptor = -1
            encoded = handle.read(_MAX_TRAINING_REPORT_BYTES + 1)
    finally:
        if descriptor >= 0:
            os.close(descriptor)
    if len(encoded) == 0 or len(encoded) > _MAX_TRAINING_REPORT_BYTES:
        raise ValueError("training heartbeat size is outside the allowed range")
    return encoded


def _utc_timestamp(value: Any) -> float:
    if not isinstance(value, str) or not value:
        raise ValueError("training heartbeat generated_at must be an ISO-8601 string")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as error:
        raise ValueError("training heartbeat generated_at is invalid") from error
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("training heartbeat generated_at must include a timezone")
    timestamp = parsed.timestamp()
    if not math.isfinite(timestamp) or timestamp < 0:
        raise ValueError("training heartbeat generated_at is outside the allowed range")
    return timestamp


@contextmanager
def _storage_supervisor_lock(
    manager: StorageLifecycleManager,
) -> Iterator[TextIO]:
    lock_path = manager.control / "storage-supervisor.lock"
    if lock_path.is_symlink():
        raise ValueError("storage supervisor lock cannot be a symbolic link")
    handle = lock_path.open("a+", encoding="utf-8")
    try:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("another storage supervisor owns the run root") from error
        handle.seek(0)
        handle.truncate()
        json.dump(
            {
                "pid": os.getpid(),
                "acquired_at": datetime.now(timezone.utc).isoformat(),
            },
            handle,
            sort_keys=True,
        )
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
        yield handle
    finally:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        handle.close()


def _initial_supervisor_state(
    manager: StorageLifecycleManager,
    archive: FilesystemCheckpointArchive,
    *,
    duration_seconds: float,
    poll_interval_seconds: float,
    apply_cleanup: bool,
    purge_expired_trash: bool,
    report_path: Path | None,
    training_report_path: Path | None,
    training_heartbeat_timeout_seconds: float,
    resume: bool,
) -> dict[str, Any]:
    now = time.time()
    if not resume:
        return {
            "started_wall": now,
            "elapsed_offset": 0.0,
            "cycles": [],
            "archived_groups": set(),
            "errors": [],
            "continuity": {
                "schema_version": 1,
                "session_count": 1,
                "resumed": False,
                "qualification_eligible": True,
                "prior_report_sha256s": [],
                "prior_session_statuses": [],
                "accumulated_elapsed_at_session_start": 0.0,
                "session_started_at": now,
                "unobserved_time_counted": False,
            },
        }
    if report_path is None:
        raise ValueError("resume requires report_path")
    payload, digest = _load_resume_report(report_path)
    _validate_resume_contract(
        payload,
        manager=manager,
        archive=archive,
        duration_seconds=duration_seconds,
        poll_interval_seconds=poll_interval_seconds,
        apply_cleanup=apply_cleanup,
        purge_expired_trash=purge_expired_trash,
        report_path=report_path,
        training_report_path=training_report_path,
        training_heartbeat_timeout_seconds=training_heartbeat_timeout_seconds,
    )
    remaining_cycles = (
        math.ceil(
            (duration_seconds - float(payload["elapsed_seconds"]))
            / poll_interval_seconds
        )
        + 1
    )
    if len(payload["cycles"]) + remaining_cycles > _MAX_RECORDED_CYCLES:
        raise ValueError("resumed storage supervisor would exceed the recorded cycle limit")
    previous_continuity = payload["continuity"]
    previous_session_count = previous_continuity["session_count"]
    prior_hashes = list(previous_continuity["prior_report_sha256s"])
    prior_statuses = list(previous_continuity["prior_session_statuses"])
    prior_hashes.append(digest)
    prior_statuses.append(payload["status"])
    return {
        "started_wall": float(payload["started_at"]),
        "elapsed_offset": float(payload["elapsed_seconds"]),
        "cycles": list(payload["cycles"]),
        "archived_groups": set(payload["archived_checkpoint_groups"]),
        "errors": list(payload["errors"]),
        "continuity": {
            "schema_version": 1,
            "session_count": previous_session_count + 1,
            "resumed": True,
            "qualification_eligible": (
                previous_continuity["qualification_eligible"] is True
                and payload["status"] == "running"
            ),
            "prior_report_sha256s": prior_hashes,
            "prior_session_statuses": prior_statuses,
            "accumulated_elapsed_at_session_start": float(payload["elapsed_seconds"]),
            "session_started_at": now,
            "unobserved_time_counted": False,
        },
    }


def _load_resume_report(path: Path) -> tuple[dict[str, Any], str]:
    if path.is_symlink() or not path.is_file():
        raise ValueError("resume report must be a regular non-symlink file")
    size = path.stat().st_size
    if size <= 0 or size > _MAX_RESUME_REPORT_BYTES:
        raise ValueError("resume report size is outside the allowed range")
    encoded = path.read_bytes()
    try:
        payload = json.loads(encoded)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("resume report is not valid JSON") from error
    if not isinstance(payload, dict):
        raise TypeError("resume report root must be an object")
    return payload, hashlib.sha256(encoded).hexdigest()


def _validate_resume_contract(
    payload: dict[str, Any],
    *,
    manager: StorageLifecycleManager,
    archive: FilesystemCheckpointArchive,
    duration_seconds: float,
    poll_interval_seconds: float,
    apply_cleanup: bool,
    purge_expired_trash: bool,
    report_path: Path,
    training_report_path: Path | None,
    training_heartbeat_timeout_seconds: float,
) -> None:
    if payload.get("schema_version") != 1 or payload.get("stage") != "M1_storage_supervisor":
        raise ValueError("resume report schema or stage does not match")
    status = payload.get("status")
    if status == "completed":
        raise ValueError("completed storage supervisor reports cannot be resumed")
    if status not in {"running", "failed", "hard_watermark_pause_required"}:
        raise ValueError("resume report status is not resumable")
    expected = {
        "run_root": str(manager.root),
        "archive_root": str(archive.root),
        "namespace": archive.namespace,
        "heartbeat_report_path": str(report_path),
        "training_report_path": (
            None if training_report_path is None else str(training_report_path)
        ),
        "training_heartbeat_timeout_seconds": training_heartbeat_timeout_seconds,
        "requested_duration_seconds": duration_seconds,
        "poll_interval_seconds": poll_interval_seconds,
        "apply_cleanup": apply_cleanup,
        "purge_expired_trash": purge_expired_trash,
        "storage_policy": asdict(manager.policy),
    }
    for field, value in expected.items():
        if payload.get(field) != value:
            raise ValueError(f"resume report {field} does not match the requested contract")
    if payload.get("qualification_passed") is not False:
        raise ValueError("resume source must not already be qualified")
    elapsed = payload.get("elapsed_seconds")
    started_at = payload.get("started_at")
    if not _finite_non_negative(elapsed) or not _finite_non_negative(started_at):
        raise ValueError("resume report timing is invalid")
    if float(elapsed) >= duration_seconds:
        raise ValueError("resume report already reached the requested duration")

    cycles = payload.get("cycles")
    errors = payload.get("errors")
    archived_groups = payload.get("archived_checkpoint_groups")
    continuity = payload.get("continuity")
    if not isinstance(cycles, list) or payload.get("cycle_count") != len(cycles):
        raise ValueError("resume report cycle count does not match")
    if len(cycles) > _MAX_RECORDED_CYCLES:
        raise ValueError("resume report exceeds the recorded cycle limit")
    if not all(
        _valid_resume_cycle(
            cycle,
            index,
            training_heartbeat_required=training_report_path is not None,
        )
        for index, cycle in enumerate(cycles, 1)
    ):
        raise ValueError("resume report contains an invalid cycle sequence")
    if not isinstance(errors, list) or not all(isinstance(item, dict) for item in errors):
        raise ValueError("resume report errors must be a list of objects")
    if not isinstance(archived_groups, list) or not all(
        isinstance(item, str) and item for item in archived_groups
    ):
        raise ValueError("resume report archived groups are invalid")
    if len(set(archived_groups)) != len(archived_groups):
        raise ValueError("resume report archived groups contain duplicates")
    if not _valid_resume_continuity(continuity):
        raise ValueError("resume report continuity metadata is invalid")


def _valid_resume_cycle(
    value: Any,
    expected_number: int,
    *,
    training_heartbeat_required: bool,
) -> bool:
    if not isinstance(value, dict) or value.get("cycle") != expected_number:
        return False
    disk = value.get("disk")
    training_heartbeat = value.get("training_heartbeat")
    return (
        isinstance(disk, dict)
        and _positive_integer(disk.get("total_bytes"))
        and _non_negative_integer(disk.get("used_bytes"))
        and _non_negative_integer(disk.get("free_bytes"))
        and _finite_non_negative(disk.get("used_fraction"))
        and isinstance(value.get("archives"), list)
        and isinstance(value.get("purge"), dict)
        and isinstance(value.get("cleanup"), dict)
        and isinstance(value.get("managed_storage"), dict)
        and (
            _valid_resume_training_heartbeat(training_heartbeat)
            if training_heartbeat_required
            else training_heartbeat is None
        )
    )


def _valid_resume_training_heartbeat(value: Any) -> bool:
    if not isinstance(value, dict):
        return False
    contract = value.get("contract")
    return (
        value.get("schema_version") == 1
        and _sha256_string(value.get("report_sha256"))
        and _non_empty_string(value.get("generated_at"))
        and _finite_non_negative(value.get("generated_timestamp"))
        and _non_empty_string(value.get("observed_at"))
        and _finite_non_negative(value.get("age_seconds"))
        and value.get("status") == "running"
        and value.get("runtime_executed") is True
        and _non_negative_integer(value.get("current_global_step"))
        and value.get("target_eligible") is True
        and isinstance(contract, dict)
        and set(contract)
        == {
            "architecture",
            "delta_backend",
            "model_variant",
            "strategy",
            "dtype",
            "sequence_length",
            "micro_batch_size",
            "gradient_accumulation_steps",
            "total_steps",
            "checkpoint_every_steps",
            "storage_gc_every_steps",
            "qualification_id",
            "code_revision",
            "backend",
            "world_size",
            "device",
            "manifest_content_sha256",
        }
        and contract.get("architecture") in {"dense-baseline", "hybrid"}
        and (
            (
                contract.get("architecture") == "dense-baseline"
                and contract.get("delta_backend") == "eager"
            )
            or (
                contract.get("architecture") == "hybrid"
                and contract.get("delta_backend") == "fla-gdn2"
            )
        )
        and contract.get("model_variant") == "350m"
        and contract.get("strategy") == "fsdp"
        and contract.get("dtype") == "bfloat16"
        and _positive_integer(contract.get("sequence_length"))
        and _positive_integer(contract.get("micro_batch_size"))
        and _positive_integer(contract.get("gradient_accumulation_steps"))
        and _positive_integer(contract.get("total_steps"))
        and _positive_integer(contract.get("checkpoint_every_steps"))
        and _positive_integer(contract.get("storage_gc_every_steps"))
        and _non_empty_string(contract.get("qualification_id"))
        and _non_empty_string(contract.get("code_revision"))
        and contract.get("backend") == "nccl"
        and _positive_integer(contract.get("world_size"))
        and isinstance(contract.get("device"), str)
        and contract["device"].startswith("cuda")
        and _sha256_string(contract.get("manifest_content_sha256"))
    )


def _valid_resume_continuity(value: Any) -> bool:
    if not isinstance(value, dict) or value.get("schema_version") != 1:
        return False
    session_count = value.get("session_count")
    hashes = value.get("prior_report_sha256s")
    statuses = value.get("prior_session_statuses")
    return (
        isinstance(session_count, int)
        and not isinstance(session_count, bool)
        and 1 <= session_count < _MAX_RESUME_SESSIONS
        and isinstance(value.get("resumed"), bool)
        and isinstance(value.get("qualification_eligible"), bool)
        and value.get("unobserved_time_counted") is False
        and _finite_non_negative(value.get("accumulated_elapsed_at_session_start"))
        and _finite_non_negative(value.get("session_started_at"))
        and isinstance(hashes, list)
        and len(hashes) == session_count - 1
        and all(
            isinstance(item, str)
            and len(item) == 64
            and all(character in "0123456789abcdef" for character in item)
            for item in hashes
        )
        and isinstance(statuses, list)
        and len(statuses) == session_count - 1
        and all(
            item in {"running", "failed", "hard_watermark_pause_required"}
            for item in statuses
        )
    )


def _finite_non_negative(value: Any) -> TypeGuard[int | float]:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        and float(value) >= 0
    )


def _positive_integer(value: Any) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _non_negative_integer(value: Any) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _non_empty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _sha256_string(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _build_report(
    manager: StorageLifecycleManager,
    archive: FilesystemCheckpointArchive,
    *,
    status: str,
    started_wall: float,
    elapsed_seconds: float,
    duration_seconds: float,
    poll_interval_seconds: float,
    apply_cleanup: bool,
    purge_expired_trash: bool,
    cycles: list[dict[str, Any]],
    archived_groups: set[str],
    errors: list[dict[str, Any]],
    report_path: Path | None,
    training_report_path: Path | None,
    training_heartbeat_timeout_seconds: float,
    continuity: dict[str, Any],
) -> dict[str, Any]:
    telemetry = _aggregate_telemetry(cycles)
    qualification_passed = (
        status == "completed"
        and elapsed_seconds >= QUALIFICATION_SECONDS
        and apply_cleanup
        and purge_expired_trash
        and bool(archived_groups)
        and telemetry["archive_receipt_count"] > 0
        and telemetry["archive_restore_probe_count"]
        == telemetry["archive_receipt_count"]
        and telemetry["trashed_artifact_count"] > 0
        and telemetry["trashed_bytes"] > 0
        and telemetry["purged_artifact_count"] > 0
        and telemetry["purged_bytes"] > 0
        and training_report_path is not None
        and training_heartbeat_timeout_seconds
        <= MAX_TRAINING_HEARTBEAT_AGE_SECONDS
        and telemetry["training_heartbeat_sample_count"] == len(cycles)
        and telemetry["training_heartbeat_unique_report_count"] >= 2
        and telemetry["training_step_advanced"] is True
        and telemetry["training_contract"] is not None
        and telemetry["maximum_training_heartbeat_age_seconds"]
        <= training_heartbeat_timeout_seconds
        and not errors
        and continuity["qualification_eligible"] is True
    )
    return {
        "schema_version": 1,
        "stage": "M1_storage_supervisor",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "run_root": str(manager.root),
        "archive_root": str(archive.root),
        "namespace": archive.namespace,
        "heartbeat_report_path": None if report_path is None else str(report_path),
        "training_report_path": (
            None if training_report_path is None else str(training_report_path)
        ),
        "training_heartbeat_timeout_seconds": training_heartbeat_timeout_seconds,
        "storage_policy": asdict(manager.policy),
        "started_at": started_wall,
        "elapsed_seconds": elapsed_seconds,
        "requested_duration_seconds": duration_seconds,
        "poll_interval_seconds": poll_interval_seconds,
        "apply_cleanup": apply_cleanup,
        "purge_expired_trash": purge_expired_trash,
        "cycle_count": len(cycles),
        "archived_checkpoint_groups": sorted(archived_groups),
        "cycles": cycles,
        "telemetry": telemetry,
        "errors": errors,
        "continuity": continuity,
        "qualification_seconds": QUALIFICATION_SECONDS,
        "maximum_qualification_training_heartbeat_age_seconds": (
            MAX_TRAINING_HEARTBEAT_AGE_SECONDS
        ),
        "maximum_recorded_cycles": _MAX_RECORDED_CYCLES,
        "qualification_passed": qualification_passed,
    }


def _aggregate_telemetry(cycles: list[dict[str, Any]]) -> dict[str, Any]:
    disks = [cycle["disk"] for cycle in cycles]
    archives = [receipt for cycle in cycles for receipt in cycle["archives"]]
    archive_lags = [float(receipt["archive_lag_seconds"]) for receipt in archives]
    trashed_artifact_count = sum(
        len(cycle["cleanup"]["trashed_artifact_ids"])
        for cycle in cycles
    )
    purged_artifact_count = sum(
        len(cycle["purge"]["deleted_artifact_ids"])
        for cycle in cycles
    )
    initial_used = None if not disks else disks[0]["used_bytes"]
    final_used = None if not disks else disks[-1]["used_bytes"]
    training_heartbeats = [
        heartbeat
        for cycle in cycles
        if isinstance((heartbeat := cycle.get("training_heartbeat")), dict)
    ]
    training_steps = [
        int(heartbeat["current_global_step"])
        for heartbeat in training_heartbeats
        if _non_negative_integer(heartbeat.get("current_global_step"))
    ]
    training_contracts = [heartbeat.get("contract") for heartbeat in training_heartbeats]
    training_contract = (
        training_contracts[0]
        if training_contracts
        and isinstance(training_contracts[0], dict)
        and all(contract == training_contracts[0] for contract in training_contracts)
        else None
    )
    return {
        "disk_sample_count": len(disks),
        "initial_disk_used_bytes": initial_used,
        "final_disk_used_bytes": final_used,
        "disk_used_bytes_delta": (
            None if initial_used is None or final_used is None else final_used - initial_used
        ),
        "peak_disk_used_bytes": None if not disks else max(item["used_bytes"] for item in disks),
        "minimum_disk_free_bytes": None if not disks else min(item["free_bytes"] for item in disks),
        "maximum_disk_used_fraction": (
            None if not disks else max(item["used_fraction"] for item in disks)
        ),
        "archive_receipt_count": len(archives),
        "archived_bytes": sum(int(receipt["total_bytes"]) for receipt in archives),
        "archive_restore_probe_count": sum(
            receipt.get("restore_probe_passed") is True for receipt in archives
        ),
        "reused_archive_receipt_count": sum(
            receipt.get("reused_existing") is True for receipt in archives
        ),
        "archive_lag_seconds_p50": (
            None if not archive_lags else statistics.median(archive_lags)
        ),
        "archive_lag_seconds_p95": (
            None if not archive_lags else _percentile(archive_lags, 0.95)
        ),
        "archive_lag_seconds_max": None if not archive_lags else max(archive_lags),
        "trashed_artifact_count": trashed_artifact_count,
        "trashed_bytes": sum(int(cycle["cleanup"]["trashed_bytes"]) for cycle in cycles),
        "purged_artifact_count": purged_artifact_count,
        "purged_bytes": sum(int(cycle["purge"]["deleted_bytes"]) for cycle in cycles),
        "training_heartbeat_sample_count": len(training_heartbeats),
        "training_heartbeat_unique_report_count": len(
            {
                heartbeat["report_sha256"]
                for heartbeat in training_heartbeats
                if _sha256_string(heartbeat.get("report_sha256"))
            }
        ),
        "minimum_training_global_step": (
            None if not training_steps else min(training_steps)
        ),
        "maximum_training_global_step": (
            None if not training_steps else max(training_steps)
        ),
        "training_step_advanced": (
            bool(training_steps) and max(training_steps) > min(training_steps)
        ),
        "maximum_training_heartbeat_age_seconds": (
            None
            if not training_heartbeats
            else max(float(heartbeat["age_seconds"]) for heartbeat in training_heartbeats)
        ),
        "training_contract": training_contract,
        "final_managed_storage": None if not cycles else cycles[-1]["managed_storage"],
    }


def _managed_storage_snapshot(manager: StorageLifecycleManager) -> dict[str, Any]:
    records = manager.artifacts()
    state_counts: dict[str, int] = {}
    state_bytes: dict[str, int] = {}
    checkpoint_groups: dict[str, set[str]] = {}
    for record in records:
        state_counts[record.state] = state_counts.get(record.state, 0) + 1
        state_bytes[record.state] = state_bytes.get(record.state, 0) + record.byte_count
        if record.kind == "checkpoint" and record.checkpoint_group is not None:
            checkpoint_groups.setdefault(record.checkpoint_group, set()).add(record.state)
    return {
        "artifact_count": len(records),
        "artifact_count_by_state": state_counts,
        "artifact_bytes_by_state": state_bytes,
        "checkpoint_group_count": len(checkpoint_groups),
        "checkpoint_group_count_with_local_recovery": sum(
            bool(states & {"complete", "durable"}) for states in checkpoint_groups.values()
        ),
        "checkpoint_group_count_in_trash": sum(
            "trash" in states for states in checkpoint_groups.values()
        ),
        "checkpoint_group_count_deleted": sum(
            states == {"deleted"} for states in checkpoint_groups.values()
        ),
    }


def _write_report(report: dict[str, Any], path: Path | None) -> None:
    if path is None:
        return
    if path.is_symlink():
        raise ValueError("storage supervisor report cannot be a symbolic link")
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".partial",
        dir=path.parent,
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False, sort_keys=True, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    except BaseException:
        Path(temporary_name).unlink(missing_ok=True)
        raise


def _percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * probability)))
    return ordered[index]


def _checkpoint_group_sort_key(records: list[ArtifactRecord]) -> tuple[int, float, str]:
    return (
        max(-1 if record.checkpoint_step is None else record.checkpoint_step for record in records),
        max(record.created_at for record in records),
        records[0].checkpoint_group or "",
    )
