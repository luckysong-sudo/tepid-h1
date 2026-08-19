"""Joint process supervision for target training and the storage soak."""
from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TextIO, TypeGuard

from .supervisor import QUALIFICATION_SECONDS, sample_training_heartbeat

_MAX_REPORT_BYTES = 64 * 1024 * 1024
_MAX_READY_TIMEOUT_SECONDS = 60 * 60
_MAX_POST_STORAGE_TIMEOUT_SECONDS = 2 * 60 * 60
_JOINT_HEARTBEAT_INTERVAL_SECONDS = 30.0


@dataclass(frozen=True)
class M1SoakSupervisorConfig:
    duration_seconds: float = QUALIFICATION_SECONDS
    poll_interval_seconds: float = 60.0
    training_heartbeat_timeout_seconds: float = 300.0
    training_ready_timeout_seconds: float = 600.0
    monitor_interval_seconds: float = 1.0
    coincident_exit_grace_seconds: float = 5.0
    post_storage_training_timeout_seconds: float = 30 * 60.0
    shutdown_grace_seconds: float = 30.0
    archive_namespace: str = "m1"

    def __post_init__(self) -> None:
        for name in (
            "duration_seconds",
            "poll_interval_seconds",
            "training_heartbeat_timeout_seconds",
            "training_ready_timeout_seconds",
            "monitor_interval_seconds",
            "coincident_exit_grace_seconds",
            "post_storage_training_timeout_seconds",
            "shutdown_grace_seconds",
        ):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError(f"{name} must be finite and non-negative")
        if self.poll_interval_seconds <= 0:
            raise ValueError("poll_interval_seconds must be positive")
        if self.training_heartbeat_timeout_seconds <= 0:
            raise ValueError("training_heartbeat_timeout_seconds must be positive")
        if self.monitor_interval_seconds <= 0:
            raise ValueError("monitor_interval_seconds must be positive")
        if self.training_ready_timeout_seconds > _MAX_READY_TIMEOUT_SECONDS:
            raise ValueError("training_ready_timeout_seconds exceeds the one-hour limit")
        if (
            self.post_storage_training_timeout_seconds
            > _MAX_POST_STORAGE_TIMEOUT_SECONDS
        ):
            raise ValueError(
                "post_storage_training_timeout_seconds exceeds the two-hour limit"
            )
        if not _safe_segment(self.archive_namespace):
            raise ValueError("archive_namespace must be a safe path segment")
        if self.duration_seconds >= QUALIFICATION_SECONDS:
            if self.training_heartbeat_timeout_seconds > 300:
                raise ValueError(
                    "qualification training heartbeat timeout cannot exceed 300 seconds"
                )
            if self.poll_interval_seconds > self.training_heartbeat_timeout_seconds:
                raise ValueError(
                    "qualification poll interval cannot exceed the heartbeat timeout"
                )


def run_m1_soak_supervisor(
    training_command: Sequence[str],
    *,
    run_root: str | Path,
    archive_root: str | Path,
    training_report_path: str | Path,
    training_supervisor_report_path: str | Path,
    storage_report_path: str | Path,
    report_path: str | Path,
    config: M1SoakSupervisorConfig | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    """Run target training and storage cleanup as one bounded failure domain."""
    resolved_run_root = _validated_root(run_root, name="run_root")
    resolved_run_root.mkdir(parents=True, exist_ok=True)
    with _joint_soak_lock(resolved_run_root):
        return _run_m1_soak_supervisor_unlocked(
            training_command,
            run_root=resolved_run_root,
            archive_root=archive_root,
            training_report_path=training_report_path,
            training_supervisor_report_path=training_supervisor_report_path,
            storage_report_path=storage_report_path,
            report_path=report_path,
            config=config,
            resume=resume,
        )


def _run_m1_soak_supervisor_unlocked(
    training_command: Sequence[str],
    *,
    run_root: str | Path,
    archive_root: str | Path,
    training_report_path: str | Path,
    training_supervisor_report_path: str | Path,
    storage_report_path: str | Path,
    report_path: str | Path,
    config: M1SoakSupervisorConfig | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    if not isinstance(resume, bool):
        raise TypeError("resume must be boolean")
    settings = config or M1SoakSupervisorConfig()
    run_directory = _validated_root(run_root, name="run_root")
    archive_directory = _validated_root(archive_root, name="archive_root")
    _validate_separate_trees(run_directory, archive_directory)
    training_report = _input_report_path(training_report_path)
    training_supervisor_report = _output_report_path(
        training_supervisor_report_path,
        resume=resume,
    )
    storage_report = _output_report_path(storage_report_path, resume=resume)
    joint_report = _output_report_path(report_path, resume=resume)
    report_paths = {
        training_report,
        training_supervisor_report,
        storage_report,
        joint_report,
    }
    if len(report_paths) != 4:
        raise ValueError("joint soak reports must use four distinct paths")

    command = _validate_training_command(
        training_command,
        run_root=run_directory,
        training_report_path=training_report,
        training_supervisor_report_path=training_supervisor_report,
    )
    training_workload_sha256 = _training_workload_sha256(command)
    continuity, resume_heartbeat = _initial_joint_continuity(
        resume=resume,
        command=command,
        training_workload_sha256=training_workload_sha256,
        config=settings,
        run_root=run_directory,
        archive_root=archive_directory,
        training_report_path=training_report,
        training_supervisor_report_path=training_supervisor_report,
        storage_report_path=storage_report,
        report_path=joint_report,
    )
    prior_training_digest = _optional_sha256(training_report)
    started = time.monotonic()
    events: list[dict[str, Any]] = []
    training_process: subprocess.Popen[bytes] | None = None
    storage_process: subprocess.Popen[bytes] | None = None
    training_process_identity: dict[str, Any] | None = None
    storage_process_identity: dict[str, Any] | None = None
    ready_heartbeat: dict[str, Any] | None = None
    terminations: list[dict[str, Any]] = []
    error: dict[str, str] | None = None
    status = "starting_training"
    interrupted_signal = 0
    previous_handlers: dict[int, Any] = {}

    def handle_signal(signal_number: int, _: object) -> None:
        nonlocal interrupted_signal
        if interrupted_signal == 0:
            interrupted_signal = signal_number

    if threading.current_thread() is threading.main_thread():
        for signal_number in (signal.SIGTERM, signal.SIGINT):
            previous_handlers[signal_number] = signal.getsignal(signal_number)
            signal.signal(signal_number, handle_signal)

    def publish() -> None:
        _atomic_write_json(
            joint_report,
            _build_report(
                command=command,
                training_workload_sha256=training_workload_sha256,
                config=settings,
                status=status,
                run_root=run_directory,
                archive_root=archive_directory,
                training_report_path=training_report,
                training_supervisor_report_path=training_supervisor_report,
                storage_report_path=storage_report,
                report_path=joint_report,
                elapsed_seconds=max(0.0, time.monotonic() - started),
                events=events,
                ready_heartbeat=ready_heartbeat,
                training_process=training_process,
                storage_process=storage_process,
                training_process_identity=training_process_identity,
                storage_process_identity=storage_process_identity,
                terminations=terminations,
                continuity=continuity,
                error=error,
            ),
        )

    try:
        _event(events, "starting_training", resumed=resume)
        publish()
        training_process = subprocess.Popen(command, start_new_session=True)
        training_process_identity = _capture_process_identity(training_process.pid)
        status = "waiting_training_heartbeat"
        _event(events, status, pid=training_process.pid)
        publish()
        ready_started = time.monotonic()
        last_heartbeat_error = "training report has not been published"
        while ready_heartbeat is None:
            if interrupted_signal:
                raise _SoakFailure(
                    "interrupted",
                    f"received signal {interrupted_signal} while waiting for training",
                )
            returncode = training_process.poll()
            if returncode is not None:
                raise _SoakFailure(
                    "training_exited_before_ready",
                    f"training supervisor exited with code {returncode} before readiness",
                )
            try:
                candidate = sample_training_heartbeat(
                    training_report,
                    timeout_seconds=settings.training_heartbeat_timeout_seconds,
                    previous=None,
                )
                if candidate["report_sha256"] == prior_training_digest:
                    raise ValueError("training heartbeat predates this joint supervisor launch")
                if resume_heartbeat is not None:
                    if candidate.get("contract") != resume_heartbeat.get("contract"):
                        raise ValueError("resumed training heartbeat contract changed")
                    if int(candidate["current_global_step"]) < int(
                        resume_heartbeat["current_global_step"]
                    ):
                        raise ValueError("resumed training heartbeat step regressed")
                ready_heartbeat = candidate
            except (KeyError, OSError, TypeError, ValueError) as heartbeat_error:
                last_heartbeat_error = f"{type(heartbeat_error).__name__}: {heartbeat_error}"
            if ready_heartbeat is not None:
                break
            if time.monotonic() - ready_started >= settings.training_ready_timeout_seconds:
                raise _SoakFailure(
                    "training_readiness_timeout",
                    f"training did not become ready: {last_heartbeat_error}",
                )
            time.sleep(settings.monitor_interval_seconds)

        _event(
            events,
            "training_heartbeat_ready",
            report_sha256=ready_heartbeat["report_sha256"],
            current_global_step=ready_heartbeat["current_global_step"],
        )
        storage_command = _storage_command(
            settings,
            run_root=run_directory,
            archive_root=archive_directory,
            training_report_path=training_report,
            storage_report_path=storage_report,
            resume=resume,
        )
        storage_process = subprocess.Popen(
            storage_command,
            start_new_session=True,
            stdout=subprocess.DEVNULL,
        )
        storage_process_identity = _capture_process_identity(storage_process.pid)
        status = "running"
        _event(events, "storage_supervisor_started", pid=storage_process.pid)
        publish()

        training_finished_at: float | None = None
        storage_finished_at: float | None = None
        next_heartbeat_at = time.monotonic() + min(
            _JOINT_HEARTBEAT_INTERVAL_SECONDS,
            settings.poll_interval_seconds,
        )
        while True:
            if interrupted_signal:
                raise _SoakFailure(
                    "interrupted",
                    f"received signal {interrupted_signal} during the soak",
                )
            training_returncode = training_process.poll()
            storage_returncode = storage_process.poll()
            now = time.monotonic()
            if now >= next_heartbeat_at:
                publish()
                next_heartbeat_at = now + min(
                    _JOINT_HEARTBEAT_INTERVAL_SECONDS,
                    settings.poll_interval_seconds,
                )
            if training_returncode is not None and training_finished_at is None:
                training_finished_at = now
                _event(
                    events,
                    "training_supervisor_exited",
                    returncode=training_returncode,
                )
            if storage_returncode is not None and storage_finished_at is None:
                storage_finished_at = now
                _event(
                    events,
                    "storage_supervisor_exited",
                    returncode=storage_returncode,
                )
            if training_returncode is not None and storage_returncode is not None:
                break
            if training_returncode is not None and storage_returncode is None:
                assert training_finished_at is not None
                if now - training_finished_at >= settings.coincident_exit_grace_seconds:
                    raise _SoakFailure(
                        "training_exited_before_storage",
                        "training supervisor exited before the storage soak completed",
                    )
            if storage_returncode is not None and storage_returncode != 0:
                raise _SoakFailure(
                    "storage_supervisor_failed",
                    f"storage supervisor exited with code {storage_returncode}",
                )
            if storage_returncode == 0 and training_returncode is None:
                assert storage_finished_at is not None
                status = "waiting_training_completion"
                if (
                    now - storage_finished_at
                    >= settings.post_storage_training_timeout_seconds
                ):
                    raise _SoakFailure(
                        "training_completion_timeout",
                        "training did not complete within the post-storage timeout",
                    )
            time.sleep(settings.monitor_interval_seconds)

        if training_process.returncode != 0:
            raise _SoakFailure(
                "training_supervisor_failed",
                f"training supervisor exited with code {training_process.returncode}",
            )
        if storage_process.returncode != 0:
            raise _SoakFailure(
                "storage_supervisor_failed",
                f"storage supervisor exited with code {storage_process.returncode}",
            )
        training_payload, _ = _load_report(training_supervisor_report)
        storage_payload, _ = _load_report(storage_report)
        final_training_payload, _ = _load_report(training_report)
        if (
            training_payload.get("stage") != "M1_training_restart_supervisor"
            or training_payload.get("status") != "completed"
            or training_payload.get("passed") is not True
        ):
            raise _SoakFailure(
                "invalid_training_supervisor_report",
                "training supervisor did not publish governed completion evidence",
            )
        qualification_required = settings.duration_seconds >= QUALIFICATION_SECONDS
        if (
            storage_payload.get("stage") != "M1_storage_supervisor"
            or storage_payload.get("status") != "completed"
            or (
                qualification_required
                and storage_payload.get("qualification_passed") is not True
            )
        ):
            raise _SoakFailure(
                "invalid_storage_supervisor_report",
                "storage supervisor did not publish governed completion evidence",
            )
        if final_training_payload.get("status") != "completed_runtime_smoke":
            raise _SoakFailure(
                "invalid_final_training_report",
                "training report did not reach completed_runtime_smoke",
            )
        status = "completed"
        _event(events, status)
    except (
        json.JSONDecodeError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
        _SoakFailure,
    ) as failure:
        if isinstance(failure, _SoakFailure):
            status = failure.status
            message = str(failure)
        elif isinstance(failure, OSError):
            status = "process_launch_error"
            message = f"{type(failure).__name__}: {failure}"
        else:
            status = "invalid_child_evidence"
            message = f"{type(failure).__name__}: {failure}"
        error = {"type": type(failure).__name__, "message": message}
        _event(events, status, error=message)
    finally:
        for process, name in (
            (storage_process, "storage"),
            (training_process, "training"),
        ):
            if process is not None and process.poll() is None:
                terminations.append(
                    _terminate_process_group(
                        process,
                        name=name,
                        grace_seconds=settings.shutdown_grace_seconds,
                    )
                )
        for restore_signal, previous in previous_handlers.items():
            signal.signal(restore_signal, previous)

    final_report = _build_report(
        command=command,
        training_workload_sha256=training_workload_sha256,
        config=settings,
        status=status,
        run_root=run_directory,
        archive_root=archive_directory,
        training_report_path=training_report,
        training_supervisor_report_path=training_supervisor_report,
        storage_report_path=storage_report,
        report_path=joint_report,
        elapsed_seconds=max(0.0, time.monotonic() - started),
        events=events,
        ready_heartbeat=ready_heartbeat,
        training_process=training_process,
        storage_process=storage_process,
        training_process_identity=training_process_identity,
        storage_process_identity=storage_process_identity,
        terminations=terminations,
        continuity=continuity,
        error=error,
    )
    _atomic_write_json(joint_report, final_report)
    return final_report


class _SoakFailure(RuntimeError):
    def __init__(self, status: str, message: str) -> None:
        super().__init__(message)
        self.status = status


def _validate_training_command(
    command: Sequence[str],
    *,
    run_root: Path,
    training_report_path: Path,
    training_supervisor_report_path: Path,
) -> list[str]:
    if isinstance(command, (str, bytes)) or not command:
        raise ValueError("training supervisor command must be a non-empty sequence")
    normalized = [str(argument) for argument in command]
    if any(not argument for argument in normalized):
        raise ValueError("training supervisor command arguments must be non-empty")
    if normalized.count("m1-train-supervise") != 1 or normalized.count("--") != 1:
        raise ValueError(
            "training command must contain one m1-train-supervise and one -- separator"
        )
    supervisor_index = normalized.index("m1-train-supervise")
    separator_index = normalized.index("--")
    if separator_index <= supervisor_index:
        raise ValueError("training command separator must follow m1-train-supervise")
    supervisor_args = normalized[supervisor_index + 1 : separator_index]
    child = normalized[separator_index + 1 :]
    if child.count("m1-train") != 1:
        raise ValueError("training supervisor child must contain exactly one m1-train")
    _require_path_option(supervisor_args, "--training-report", training_report_path)
    _require_path_option(supervisor_args, "--report", training_supervisor_report_path)
    attempt_report_directory = _required_path_option(
        supervisor_args,
        "--attempt-report-directory",
    )
    try:
        attempt_report_directory.resolve(strict=False).relative_to(
            run_root.resolve(strict=False)
        )
    except ValueError as failure:
        raise ValueError(
            "joint soak attempt report directory must be inside run_root"
        ) from failure
    _require_path_option(child, "--report", training_report_path)
    _require_path_option(child, "--run-directory", run_root)
    if "--auto-resume" not in child or "--resume-from" in child:
        raise ValueError("joint soak training must use --auto-resume without --resume-from")
    if "--archive-root" in child or any(
        argument.startswith("--archive-root=") for argument in child
    ):
        raise ValueError("joint storage supervisor must be the only archive owner")
    expected = {
        "--model-variant": "350m",
        "--strategy": "fsdp",
        "--backend": "nccl",
        "--dtype": "bfloat16",
    }
    for option, value in expected.items():
        if _single_option(child, option) != value:
            raise ValueError(f"joint soak training requires {option} {value}")
    architecture = _single_option(child, "--architecture")
    delta_backend = _single_option(child, "--delta-backend")
    if architecture not in {"hybrid", "dense-baseline"}:
        raise ValueError("joint soak training architecture must be explicit")
    if architecture == "hybrid" and delta_backend != "fla-gdn2":
        raise ValueError("Hybrid joint soak requires --delta-backend fla-gdn2")
    if architecture == "dense-baseline" and delta_backend not in {None, "eager"}:
        raise ValueError("Dense joint soak requires the eager backend")
    for option in ("--qualification-id", "--code-revision"):
        if not (_single_option(child, option) or "").strip():
            raise ValueError(f"joint soak training requires a non-empty {option}")
    peak_flops = _positive_float_option(child, "--peak-flops-per-device")
    if peak_flops <= 0:
        raise ValueError("joint soak training requires positive peak FLOPS")
    steps = _positive_int_option(child, "--steps")
    total_steps = _positive_int_option(child, "--total-steps")
    if steps != total_steps or total_steps < 100:
        raise ValueError("joint soak requires equal steps/total-steps of at least 100")
    if _positive_int_option(child, "--sequence-length") < 512:
        raise ValueError("joint soak requires sequence length of at least 512")
    for option in (
        "--micro-batch-size",
        "--gradient-accumulation-steps",
        "--checkpoint-every-steps",
        "--storage-gc-every-steps",
    ):
        _positive_int_option(child, option)
    supervisor_preemption = _single_option(supervisor_args, "--preemption-file")
    child_preemption = _single_option(child, "--preemption-file")
    if not supervisor_preemption or supervisor_preemption != child_preemption:
        raise ValueError("joint soak requires matching preemption-file paths")
    preemption_path = Path(supervisor_preemption).expanduser().absolute()
    try:
        preemption_path.resolve(strict=False).relative_to(run_root.resolve(strict=False))
    except ValueError as failure:
        raise ValueError("joint soak preemption file must be inside run_root") from failure
    return normalized


def _training_workload_sha256(command: list[str]) -> str:
    """Hash the immutable workload while excluding the per-session attempt path."""
    normalized: list[str] = []
    index = 0
    while index < len(command):
        argument = command[index]
        if argument == "--attempt-report-directory":
            if index + 1 >= len(command):
                raise ValueError("training command --attempt-report-directory has no value")
            normalized.extend((argument, "<session-attempt-report-directory>"))
            index += 2
            continue
        if argument.startswith("--attempt-report-directory="):
            normalized.append("--attempt-report-directory=<session-attempt-report-directory>")
        else:
            normalized.append(argument)
        index += 1
    return _payload_sha256(normalized)


def _initial_joint_continuity(
    *,
    resume: bool,
    command: list[str],
    training_workload_sha256: str,
    config: M1SoakSupervisorConfig,
    run_root: Path,
    archive_root: Path,
    training_report_path: Path,
    training_supervisor_report_path: Path,
    storage_report_path: Path,
    report_path: Path,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    if not resume:
        return (
            {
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
            None,
        )

    prior, prior_digest = _load_report(report_path)
    storage, storage_digest = _load_report(storage_report_path)
    expected_paths = {
        "training_report": str(training_report_path),
        "training_supervisor_report": str(training_supervisor_report_path),
        "storage_report": str(storage_report_path),
        "joint_report": str(report_path),
    }
    if (
        prior.get("schema_version") != 1
        or prior.get("stage") != "M1_joint_training_storage_soak"
        or prior.get("status") != "running"
        or prior.get("passed") is not False
        or prior.get("qualification_required")
        is not (config.duration_seconds >= QUALIFICATION_SECONDS)
        or prior.get("qualification_passed") is not False
    ):
        raise ValueError("joint resume source must be an incomplete running report")
    if (
        prior.get("config") != asdict(config)
        or prior.get("run_root") != str(run_root)
        or prior.get("archive_root") != str(archive_root)
        or prior.get("paths") != expected_paths
        or prior.get("training_workload_sha256") != training_workload_sha256
    ):
        raise ValueError("joint resume source does not match the requested contract")
    prior_command = prior.get("training_command")
    if not isinstance(prior_command, list) or not all(
        isinstance(item, str) for item in prior_command
    ):
        raise ValueError("joint resume source training command is invalid")
    _validate_training_command(
        prior_command,
        run_root=run_root,
        training_report_path=training_report_path,
        training_supervisor_report_path=training_supervisor_report_path,
    )
    if (
        prior.get("training_command_sha256") != _payload_sha256(prior_command)
        or _training_workload_sha256(prior_command) != training_workload_sha256
    ):
        raise ValueError("joint resume source training command hash is invalid")
    if _required_path_option(
        prior_command[: prior_command.index("--")],
        "--attempt-report-directory",
    ) == _required_path_option(
        command[: command.index("--")],
        "--attempt-report-directory",
    ):
        raise ValueError("joint resume requires a new attempt report directory")
    if prior.get("terminations") != []:
        raise ValueError("joint resume source contains peer terminations")
    if not _valid_running_joint_safety(prior):
        raise ValueError("joint resume source safety evidence is incomplete")

    prior_continuity = prior.get("continuity")
    if not _valid_joint_continuity(prior_continuity):
        raise ValueError("joint resume source continuity metadata is invalid")
    if prior_continuity["qualification_eligible"] is not True:
        raise ValueError("joint resume source is not qualification eligible")

    processes = prior.get("processes")
    if not isinstance(processes, dict):
        raise TypeError("joint resume source process evidence is missing")
    stopped_processes: list[dict[str, Any]] = []
    for name in ("training", "storage"):
        identity = processes.get(name)
        if not _valid_process_identity(identity) or identity.get("returncode") is not None:
            raise ValueError(f"joint resume source {name} process identity is invalid")
        if _process_group_active(identity):
            raise RuntimeError(
                f"prior {name} process group is still active; terminate it before resume"
            )
        stopped_processes.append(
            {
                "process": name,
                "pid": identity["pid"],
                "process_group_id": identity["process_group_id"],
                "boot_id": identity["boot_id"],
                "start_ticks": identity["start_ticks"],
                "stopped": True,
            }
        )

    _validate_storage_resume_source(
        storage,
        config=config,
        run_root=run_root,
        archive_root=archive_root,
        training_report_path=training_report_path,
        storage_report_path=storage_report_path,
    )
    ready = prior.get("training_ready_heartbeat")
    cycles = storage.get("cycles")
    if isinstance(cycles, list) and cycles and isinstance(cycles[-1], dict):
        latest = cycles[-1].get("training_heartbeat")
        if isinstance(latest, dict):
            ready = latest
    if (
        not isinstance(ready, dict)
        or not isinstance(ready.get("contract"), dict)
        or not _non_negative_integer(ready.get("current_global_step"))
    ):
        raise ValueError("joint resume source has no valid training heartbeat baseline")

    previous_hashes = list(prior_continuity["prior_report_sha256s"])
    previous_statuses = list(prior_continuity["prior_session_statuses"])
    previous_storage_hashes = list(
        prior_continuity["prior_storage_report_sha256s"]
    )
    recovery_checks = list(prior_continuity["recovery_checks"])
    previous_hashes.append(prior_digest)
    previous_statuses.append("running")
    previous_storage_hashes.append(storage_digest)
    recovery_checks.append(
        {
            "prior_joint_report_sha256": prior_digest,
            "prior_storage_report_sha256": storage_digest,
            "prior_process_groups_stopped": True,
            "storage_resume_requested": True,
            "unobserved_time_counted": False,
            "processes": stopped_processes,
        }
    )
    return (
        {
            "schema_version": 1,
            "session_count": int(prior_continuity["session_count"]) + 1,
            "resumed": True,
            "qualification_eligible": True,
            "prior_report_sha256s": previous_hashes,
            "prior_session_statuses": previous_statuses,
            "prior_storage_report_sha256s": previous_storage_hashes,
            "recovery_checks": recovery_checks,
            "unobserved_time_counted": False,
        },
        ready,
    )


def _validate_storage_resume_source(
    payload: dict[str, Any],
    *,
    config: M1SoakSupervisorConfig,
    run_root: Path,
    archive_root: Path,
    training_report_path: Path,
    storage_report_path: Path,
) -> None:
    expected = {
        "run_root": str(run_root),
        "archive_root": str(archive_root),
        "namespace": config.archive_namespace,
        "heartbeat_report_path": str(storage_report_path),
        "training_report_path": str(training_report_path),
        "training_heartbeat_timeout_seconds": (
            config.training_heartbeat_timeout_seconds
        ),
        "requested_duration_seconds": config.duration_seconds,
        "poll_interval_seconds": config.poll_interval_seconds,
        "apply_cleanup": True,
        "purge_expired_trash": True,
    }
    if (
        payload.get("schema_version") != 1
        or payload.get("stage") != "M1_storage_supervisor"
        or payload.get("status") != "running"
        or payload.get("qualification_passed") is not False
    ):
        raise ValueError("joint resume storage source must be incomplete and running")
    for field, expected_value in expected.items():
        if payload.get(field) != expected_value:
            raise ValueError(f"joint resume storage source {field} changed")
    continuity = payload.get("continuity")
    if (
        not isinstance(continuity, dict)
        or continuity.get("qualification_eligible") is not True
        or continuity.get("unobserved_time_counted") is not False
    ):
        raise ValueError("joint resume storage continuity is not qualification eligible")


def _valid_joint_continuity(value: Any) -> TypeGuard[dict[str, Any]]:
    if not isinstance(value, dict) or value.get("schema_version") != 1:
        return False
    session_count = value.get("session_count")
    hashes = value.get("prior_report_sha256s")
    statuses = value.get("prior_session_statuses")
    storage_hashes = value.get("prior_storage_report_sha256s")
    recovery_checks = value.get("recovery_checks")
    expected_prior = session_count - 1 if _positive_integer(session_count) else -1
    return (
        _positive_integer(session_count)
        and session_count <= 100
        and isinstance(value.get("resumed"), bool)
        and value.get("resumed") is (session_count > 1)
        and isinstance(value.get("qualification_eligible"), bool)
        and value.get("unobserved_time_counted") is False
        and isinstance(hashes, list)
        and len(hashes) == expected_prior
        and all(_sha256_string(item) for item in hashes)
        and isinstance(statuses, list)
        and len(statuses) == expected_prior
        and all(item == "running" for item in statuses)
        and isinstance(storage_hashes, list)
        and len(storage_hashes) == expected_prior
        and all(_sha256_string(item) for item in storage_hashes)
        and isinstance(recovery_checks, list)
        and len(recovery_checks) == expected_prior
        and all(
            _valid_recovery_check(item, hashes[index], storage_hashes[index])
            for index, item in enumerate(recovery_checks)
        )
    )


def _valid_running_joint_safety(value: dict[str, Any]) -> bool:
    safety = value.get("safety")
    ready = value.get("training_ready_heartbeat")
    events = value.get("events")
    if (
        not isinstance(safety, dict)
        or not isinstance(ready, dict)
        or not isinstance(events, list)
    ):
        return False
    required_safety = (
        "training_ready_before_storage_start",
        "single_archive_owner",
        "peer_failure_stops_process_group",
        "bounded_training_readiness",
        "bounded_post_storage_training_wait",
        "atomic_joint_heartbeat",
        "crash_resume_fails_closed",
        "orphan_process_groups_rejected",
        "unobserved_time_excluded",
    )
    event_names = [
        item.get("event") for item in events if isinstance(item, dict)
    ]
    try:
        starting = event_names.index("starting_training")
        heartbeat_ready = event_names.index("training_heartbeat_ready")
        storage_started = event_names.index("storage_supervisor_started")
    except ValueError:
        return False
    return (
        all(safety.get(field) is True for field in required_safety)
        and ready.get("target_eligible") is True
        and isinstance(ready.get("contract"), dict)
        and _non_negative_integer(ready.get("current_global_step"))
        and starting < heartbeat_ready < storage_started
    )


def _valid_recovery_check(
    value: Any,
    expected_joint_sha256: str,
    expected_storage_sha256: str,
) -> bool:
    if not isinstance(value, dict):
        return False
    processes = value.get("processes")
    if not isinstance(processes, list) or len(processes) != 2:
        return False
    names = {
        process.get("process")
        for process in processes
        if isinstance(process, dict)
    }
    return (
        value.get("prior_joint_report_sha256") == expected_joint_sha256
        and value.get("prior_storage_report_sha256") == expected_storage_sha256
        and value.get("prior_process_groups_stopped") is True
        and value.get("storage_resume_requested") is True
        and value.get("unobserved_time_counted") is False
        and names == {"training", "storage"}
        and all(
            isinstance(process, dict)
            and _positive_integer(process.get("pid"))
            and process.get("process_group_id") == process.get("pid")
            and isinstance(process.get("boot_id"), str)
            and bool(process["boot_id"])
            and _positive_integer(process.get("start_ticks"))
            and process.get("stopped") is True
            for process in processes
        )
    )


def _storage_command(
    config: M1SoakSupervisorConfig,
    *,
    run_root: Path,
    archive_root: Path,
    training_report_path: Path,
    storage_report_path: Path,
    resume: bool,
) -> list[str]:
    command = [
        sys.executable,
        "-m",
        "tepid_h1.cli",
        "storage-supervise",
        "--root",
        str(run_root),
        "--archive-root",
        str(archive_root),
        "--archive-namespace",
        config.archive_namespace,
        "--duration-seconds",
        str(config.duration_seconds),
        "--poll-interval-seconds",
        str(config.poll_interval_seconds),
        "--training-report",
        str(training_report_path),
        "--training-heartbeat-timeout-seconds",
        str(config.training_heartbeat_timeout_seconds),
        "--apply",
        "--purge-expired-trash",
        "--report",
        str(storage_report_path),
    ]
    if resume:
        command.append("--resume")
    return command


def _terminate_process_group(
    process: subprocess.Popen[bytes],
    *,
    name: str,
    grace_seconds: float,
) -> dict[str, Any]:
    signal_sent = "SIGTERM"
    forced = False
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=grace_seconds)
    except subprocess.TimeoutExpired:
        forced = True
        signal_sent = "SIGKILL"
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()
    return {
        "process": name,
        "pid": process.pid,
        "signal": signal_sent,
        "forced": forced,
        "returncode": process.returncode,
    }


def _build_report(
    *,
    command: list[str],
    training_workload_sha256: str,
    config: M1SoakSupervisorConfig,
    status: str,
    run_root: Path,
    archive_root: Path,
    training_report_path: Path,
    training_supervisor_report_path: Path,
    storage_report_path: Path,
    report_path: Path,
    elapsed_seconds: float,
    events: list[dict[str, Any]],
    ready_heartbeat: dict[str, Any] | None,
    training_process: subprocess.Popen[bytes] | None,
    storage_process: subprocess.Popen[bytes] | None,
    training_process_identity: dict[str, Any] | None,
    storage_process_identity: dict[str, Any] | None,
    terminations: list[dict[str, Any]],
    continuity: dict[str, Any],
    error: dict[str, str] | None,
) -> dict[str, Any]:
    training_payload, training_file_sha = _optional_report(training_report_path)
    supervisor_payload, supervisor_file_sha = _optional_report(
        training_supervisor_report_path
    )
    storage_payload, storage_file_sha = _optional_report(storage_report_path)
    qualification_required = config.duration_seconds >= QUALIFICATION_SECONDS
    qualification_passed = (
        status == "completed"
        and qualification_required
        and storage_payload is not None
        and storage_payload.get("qualification_passed") is True
        and training_payload is not None
        and training_payload.get("status") == "completed_runtime_smoke"
        and supervisor_payload is not None
        and supervisor_payload.get("status") == "completed"
        and not terminations
        and continuity.get("qualification_eligible") is True
    )
    return {
        "schema_version": 1,
        "stage": "M1_joint_training_storage_soak",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "passed": status == "completed",
        "qualification_required": qualification_required,
        "qualification_passed": qualification_passed,
        "elapsed_seconds": elapsed_seconds,
        "config": asdict(config),
        "run_root": str(run_root),
        "archive_root": str(archive_root),
        "training_command": command,
        "training_command_sha256": _payload_sha256(command),
        "training_workload_sha256": training_workload_sha256,
        "paths": {
            "training_report": str(training_report_path),
            "training_supervisor_report": str(training_supervisor_report_path),
            "storage_report": str(storage_report_path),
            "joint_report": str(report_path),
        },
        "processes": {
            "training": _process_state(training_process, training_process_identity),
            "storage": _process_state(storage_process, storage_process_identity),
        },
        "training_ready_heartbeat": ready_heartbeat,
        "events": list(events),
        "terminations": list(terminations),
        "continuity": continuity,
        "evidence": {
            "training_report_file_sha256": training_file_sha,
            "training_report_payload_sha256": _optional_payload_sha256(training_payload),
            "training_supervisor_report_file_sha256": supervisor_file_sha,
            "training_supervisor_report_payload_sha256": _optional_payload_sha256(
                supervisor_payload
            ),
            "storage_report_file_sha256": storage_file_sha,
            "storage_report_payload_sha256": _optional_payload_sha256(storage_payload),
        },
        "error": error,
        "safety": {
            "training_ready_before_storage_start": ready_heartbeat is not None,
            "single_archive_owner": True,
            "peer_failure_stops_process_group": True,
            "bounded_training_readiness": True,
            "bounded_post_storage_training_wait": True,
            "atomic_joint_heartbeat": True,
            "crash_resume_fails_closed": True,
            "orphan_process_groups_rejected": True,
            "unobserved_time_excluded": True,
        },
    }


def _process_state(
    process: subprocess.Popen[bytes] | None,
    identity: dict[str, Any] | None,
) -> dict[str, Any] | None:
    if process is None:
        return None
    return {
        **(identity or {"pid": process.pid}),
        "returncode": process.poll(),
        "process_group_isolated": True,
    }


def _capture_process_identity(pid: int) -> dict[str, Any]:
    state, process_group_id, start_ticks = _read_linux_process_stat(pid)
    if state == "Z":
        raise RuntimeError("new child process became a zombie before identity capture")
    if process_group_id != pid:
        raise RuntimeError("new child process did not create an isolated process group")
    return {
        "pid": pid,
        "process_group_id": process_group_id,
        "boot_id": _linux_boot_id(),
        "start_ticks": start_ticks,
    }


def _process_group_active(identity: dict[str, Any]) -> bool:
    if identity["boot_id"] != _linux_boot_id():
        return False
    expected_group = int(identity["process_group_id"])
    proc = Path("/proc")
    if not proc.is_dir():
        raise RuntimeError("joint resume requires Linux /proc process identity support")
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            state, process_group_id, _ = _read_linux_process_stat(int(entry.name))
        except (FileNotFoundError, ProcessLookupError, ValueError):
            continue
        if process_group_id == expected_group and state != "Z":
            return True
    return False


def _read_linux_process_stat(pid: int) -> tuple[str, int, int]:
    try:
        encoded = (Path("/proc") / str(pid) / "stat").read_text(encoding="utf-8")
    except FileNotFoundError as failure:
        raise ProcessLookupError(pid) from failure
    closing_parenthesis = encoded.rfind(")")
    fields = encoded[closing_parenthesis + 2 :].split()
    if closing_parenthesis < 0 or len(fields) < 20:
        raise ValueError("Linux process stat record is malformed")
    return fields[0], int(fields[2]), int(fields[19])


def _linux_boot_id() -> str:
    try:
        value = Path("/proc/sys/kernel/random/boot_id").read_text(
            encoding="ascii"
        ).strip()
    except OSError as failure:
        raise RuntimeError("joint resume requires Linux boot identity support") from failure
    if not value:
        raise RuntimeError("Linux boot identity is empty")
    return value


def _valid_process_identity(value: Any) -> TypeGuard[dict[str, Any]]:
    return (
        isinstance(value, dict)
        and _positive_integer(value.get("pid"))
        and value.get("process_group_id") == value.get("pid")
        and isinstance(value.get("boot_id"), str)
        and bool(value["boot_id"])
        and _positive_integer(value.get("start_ticks"))
        and value.get("process_group_isolated") is True
        and "returncode" in value
    )


def _event(events: list[dict[str, Any]], name: str, **fields: Any) -> None:
    events.append(
        {
            "event": name,
            "occurred_at": datetime.now(timezone.utc).isoformat(),
            **fields,
        }
    )


def _validated_root(value: str | Path, *, name: str) -> Path:
    path = Path(value).expanduser().absolute()
    if path == Path(path.anchor) or len(path.parts) < 3:
        raise ValueError(f"{name} is too broad")
    if path.is_symlink() or (path.exists() and not path.is_dir()):
        raise ValueError(f"{name} must be a non-symlink directory")
    return path.resolve(strict=False)


def _validate_separate_trees(run_root: Path, archive_root: Path) -> None:
    if run_root == archive_root or _below(run_root, archive_root) or _below(
        archive_root, run_root
    ):
        raise ValueError("run_root and archive_root must be separate directory trees")


def _below(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


def _output_report_path(value: str | Path, *, resume: bool) -> Path:
    path = Path(value).expanduser().absolute()
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise ValueError("joint soak report path must be a regular non-symlink file")
    if resume and not path.is_file():
        raise FileNotFoundError(f"joint soak resume report does not exist: {path}")
    if not resume and path.exists():
        raise FileExistsError(f"fresh joint soak report path already exists: {path}")
    if path.exists() and not 0 < path.stat().st_size <= _MAX_REPORT_BYTES:
        raise ValueError("joint soak resume report size is outside the allowed range")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path.resolve(strict=False)


def _input_report_path(value: str | Path) -> Path:
    path = Path(value).expanduser().absolute()
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise ValueError("training report path must be a regular non-symlink file")
    if path.exists() and path.stat().st_size > _MAX_REPORT_BYTES:
        raise ValueError("existing training report exceeds the joint supervisor size limit")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path.resolve(strict=False)


def _require_path_option(arguments: list[str], option: str, expected: Path) -> None:
    value = _single_option(arguments, option)
    if value is None or Path(value).expanduser().absolute() != expected:
        raise ValueError(f"training command {option} must match the joint supervisor")


def _required_path_option(arguments: list[str], option: str) -> Path:
    value = _single_option(arguments, option)
    if value is None:
        raise ValueError(f"training command requires {option}")
    path = Path(value).expanduser().absolute()
    if path.is_symlink():
        raise ValueError(f"training command {option} cannot be a symbolic link")
    return path.resolve(strict=False)


def _single_option(arguments: list[str], option: str) -> str | None:
    values: list[str] = []
    for index, argument in enumerate(arguments):
        if argument == option:
            if index + 1 >= len(arguments):
                raise ValueError(f"training command {option} has no value")
            values.append(arguments[index + 1])
        elif argument.startswith(f"{option}="):
            values.append(argument.split("=", 1)[1])
    if len(values) > 1:
        raise ValueError(f"training command contains repeated {option}")
    return values[0] if values else None


def _positive_int_option(arguments: list[str], option: str) -> int:
    value = _single_option(arguments, option)
    try:
        parsed = int(value) if value is not None else 0
    except ValueError as failure:
        raise ValueError(f"training command {option} must be an integer") from failure
    if parsed <= 0:
        raise ValueError(f"training command {option} must be positive")
    return parsed


def _positive_float_option(arguments: list[str], option: str) -> float:
    value = _single_option(arguments, option)
    try:
        parsed = float(value) if value is not None else 0.0
    except ValueError as failure:
        raise ValueError(f"training command {option} must be numeric") from failure
    if not math.isfinite(parsed) or parsed <= 0:
        raise ValueError(f"training command {option} must be positive")
    return parsed


def _safe_segment(value: Any) -> bool:
    return (
        isinstance(value, str)
        and bool(value)
        and value not in {".", ".."}
        and "/" not in value
        and "\\" not in value
    )


def _positive_integer(value: Any) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _non_negative_integer(value: Any) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _sha256_string(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _optional_report(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    try:
        return _load_report(path)
    except (json.JSONDecodeError, OSError, TypeError, ValueError):
        return None, None


def _load_report(path: Path) -> tuple[dict[str, Any], str]:
    if path.is_symlink() or not path.is_file():
        raise ValueError("evidence report must be a regular non-symlink file")
    size = path.stat().st_size
    if size <= 0 or size > _MAX_REPORT_BYTES:
        raise ValueError("evidence report size is outside the allowed range")
    encoded = path.read_bytes()
    payload = json.loads(encoded)
    if not isinstance(payload, dict):
        raise TypeError("evidence report root must be an object")
    return payload, hashlib.sha256(encoded).hexdigest()


def _optional_sha256(path: Path) -> str | None:
    try:
        if path.stat().st_size > _MAX_REPORT_BYTES:
            raise ValueError("report exceeds the joint supervisor size limit")
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


def _optional_payload_sha256(payload: dict[str, Any] | None) -> str | None:
    return None if payload is None else _payload_sha256(payload)


def _payload_sha256(payload: Any) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".partial",
        dir=path.parent,
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    except BaseException:
        Path(temporary_name).unlink(missing_ok=True)
        raise


@contextmanager
def _joint_soak_lock(run_root: Path) -> Iterator[TextIO]:
    control = run_root / ".tepid-storage"
    control.mkdir(parents=True, exist_ok=True)
    lock_path = control / "joint-soak.lock"
    if lock_path.is_symlink():
        raise ValueError("joint soak lock cannot be a symbolic link")
    handle: TextIO = lock_path.open("a+", encoding="utf-8")
    try:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as failure:
            raise RuntimeError("another joint soak supervisor owns the run root") from failure
        handle.seek(0)
        handle.truncate()
        json.dump(
            {"pid": os.getpid(), "acquired_at": datetime.now(timezone.utc).isoformat()},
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
