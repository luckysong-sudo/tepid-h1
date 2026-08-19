"""Bounded restart supervision for governed torchrun training commands."""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import tempfile
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_MAX_TRAINING_REPORT_BYTES = 64 * 1024 * 1024


@dataclass(frozen=True)
class TrainingRestartSupervisorConfig:
    max_preemption_restarts: int = 3
    restart_backoff_seconds: float = 5.0

    def __post_init__(self) -> None:
        if (
            isinstance(self.max_preemption_restarts, bool)
            or not isinstance(self.max_preemption_restarts, int)
            or not 0 <= self.max_preemption_restarts <= 100
        ):
            raise ValueError("max_preemption_restarts must be between zero and 100")
        if (
            isinstance(self.restart_backoff_seconds, bool)
            or not isinstance(self.restart_backoff_seconds, (int, float))
            or not math.isfinite(self.restart_backoff_seconds)
            or self.restart_backoff_seconds < 0
        ):
            raise ValueError("restart_backoff_seconds must be non-negative")


def run_training_restart_supervisor(
    command: Sequence[str],
    *,
    training_report_path: str | Path,
    report_path: str | Path,
    attempt_report_directory: str | Path,
    preemption_file: str | Path | None = None,
    config: TrainingRestartSupervisorConfig | None = None,
) -> dict[str, Any]:
    """Run and restart a training command only after verified planned preemption."""
    settings = config or TrainingRestartSupervisorConfig()
    normalized_command = _validate_command(command)
    training_report = Path(training_report_path).expanduser().absolute()
    supervisor_report = Path(report_path).expanduser().absolute()
    attempts_root = Path(attempt_report_directory).expanduser().absolute()
    if training_report == supervisor_report:
        raise ValueError("training and supervisor reports must use different paths")
    if training_report.is_symlink() or supervisor_report.is_symlink():
        raise ValueError("training and supervisor reports cannot be symbolic links")
    if attempts_root == Path(attempts_root.anchor) or len(attempts_root.parts) < 2:
        raise ValueError("attempt report directory is too broad")
    if attempts_root.is_symlink() or (
        attempts_root.exists() and not attempts_root.is_dir()
    ):
        raise ValueError("attempt report path must be a non-symlink directory")
    if attempts_root.exists() and any(attempts_root.iterdir()):
        raise ValueError("attempt report directory must be empty")
    attempts_root.mkdir(parents=True, exist_ok=True)
    request_file = (
        None if preemption_file is None else Path(preemption_file).expanduser().absolute()
    )
    _validate_bound_path(normalized_command, "--report", training_report, required=True)
    run_directory = _required_command_path(normalized_command, "--run-directory")
    _validate_bound_path(
        normalized_command,
        "--preemption-file",
        request_file,
        required=request_file is not None,
    )
    if request_file is not None:
        try:
            request_file.resolve(strict=False).relative_to(
                run_directory.resolve(strict=False)
            )
        except ValueError as error:
            raise ValueError("preemption request must be inside the run directory") from error
    started = time.monotonic()
    attempts: list[dict[str, Any]] = []
    restarts = 0
    status = "running"
    _publish_supervisor_report(
        supervisor_report,
        _build_report(
            normalized_command,
            settings,
            attempts=attempts,
            restarts=restarts,
            status=status,
            elapsed_seconds=0.0,
        ),
    )

    while True:
        previous_digest = _optional_file_sha256(training_report)
        attempt_started = time.monotonic()
        try:
            completed = subprocess.run(
                normalized_command,
                check=False,
            )
        except OSError as error:
            attempts.append(
                {
                    "attempt": len(attempts) + 1,
                    "launcher_returncode": None,
                    "elapsed_seconds": max(0.0, time.monotonic() - attempt_started),
                    "training_status": None,
                    "training_report_sha256": None,
                    "decision": "stop_launcher_error",
                    "error": f"{type(error).__name__}: {error}",
                }
            )
            status = "failed"
            break

        payload, digest, report_error = _load_fresh_training_report(
            training_report,
            previous_digest=previous_digest,
        )
        attempt_number = len(attempts) + 1
        snapshot_path: str | None = None
        snapshot_error: str | None = None
        if payload is not None:
            snapshot = attempts_root / f"attempt-{attempt_number:03d}.json"
            try:
                _atomic_write_json(snapshot, payload)
                snapshot_path = str(snapshot)
            except (OSError, TypeError, ValueError) as error:
                snapshot_error = f"{type(error).__name__}: {error}"
        training_status = payload.get("status") if payload is not None else None
        attempt = {
            "attempt": attempt_number,
            "launcher_returncode": completed.returncode,
            "elapsed_seconds": max(0.0, time.monotonic() - attempt_started),
            "training_status": training_status,
            "training_report_sha256": digest,
            "training_report_snapshot": snapshot_path,
            "decision": None,
            "error": report_error or snapshot_error,
        }
        attempts.append(attempt)

        if snapshot_error is not None:
            attempt["decision"] = "stop_attempt_evidence_publish_error"
            status = "failed"
            break
        if payload is None:
            attempt["decision"] = "stop_invalid_or_stale_report"
            status = "failed"
            break
        if (
            completed.returncode == 0
            and training_status == "completed_runtime_smoke"
            and _governed_training_report(payload)
        ):
            attempt["decision"] = "complete"
            status = "completed"
            break
        if not _verified_preemption(payload) or completed.returncode == 0:
            attempt["decision"] = "stop_non_preemption_failure"
            status = "failed"
            break
        if restarts >= settings.max_preemption_restarts:
            attempt["decision"] = "stop_restart_budget_exhausted"
            status = "restart_budget_exhausted"
            break

        checkpoint = _preemption_checkpoint(payload, run_directory=run_directory)
        if checkpoint is None:
            attempt["decision"] = "stop_missing_recovery_checkpoint"
            status = "failed"
            break
        attempt["recovery_checkpoint"] = checkpoint
        try:
            _clear_preemption_request(request_file)
        except (OSError, TypeError, ValueError) as error:
            attempt["decision"] = "stop_preemption_request_cleanup_error"
            attempt["error"] = f"{type(error).__name__}: {error}"
            status = "failed"
            break
        restarts += 1
        attempt["decision"] = "restart_verified_preemption"
        status = "restarting"
        _publish_supervisor_report(
            supervisor_report,
            _build_report(
                normalized_command,
                settings,
                attempts=attempts,
                restarts=restarts,
                status=status,
                elapsed_seconds=max(0.0, time.monotonic() - started),
            ),
        )
        if settings.restart_backoff_seconds > 0:
            time.sleep(settings.restart_backoff_seconds)
        status = "running"

    report = _build_report(
        normalized_command,
        settings,
        attempts=attempts,
        restarts=restarts,
        status=status,
        elapsed_seconds=max(0.0, time.monotonic() - started),
    )
    _publish_supervisor_report(supervisor_report, report)
    return report


def _validate_command(command: Sequence[str]) -> list[str]:
    if isinstance(command, (str, bytes)) or not command:
        raise ValueError("training command must be a non-empty argument sequence")
    normalized = [str(argument) for argument in command]
    if any(not argument for argument in normalized):
        raise ValueError("training command arguments must be non-empty")
    if "m1-train" not in normalized or "--auto-resume" not in normalized:
        raise ValueError("supervised command must run m1-train with --auto-resume")
    if "--resume-from" in normalized:
        raise ValueError("supervised command cannot use --resume-from")
    return normalized


def _validate_bound_path(
    command: list[str],
    option: str,
    expected: Path | None,
    *,
    required: bool,
) -> None:
    values: list[str] = []
    for index, argument in enumerate(command):
        if argument == option:
            if index + 1 >= len(command):
                raise ValueError(f"supervised command {option} has no value")
            values.append(command[index + 1])
        elif argument.startswith(f"{option}="):
            values.append(argument.split("=", 1)[1])
    if required and len(values) != 1:
        raise ValueError(f"supervised command must contain exactly one {option}")
    if not required and values:
        raise ValueError(f"supervisor must explicitly configure child {option}")
    if values and expected is not None and Path(values[0]).expanduser().absolute() != expected:
        raise ValueError(f"supervisor and child {option} paths must match")


def _required_command_path(command: list[str], option: str) -> Path:
    values: list[str] = []
    for index, argument in enumerate(command):
        if argument == option and index + 1 < len(command):
            values.append(command[index + 1])
        elif argument.startswith(f"{option}="):
            values.append(argument.split("=", 1)[1])
    if len(values) != 1:
        raise ValueError(f"supervised command must contain exactly one {option}")
    path = Path(values[0]).expanduser().absolute()
    if path.is_symlink():
        raise ValueError(f"supervised command {option} cannot be a symbolic link")
    return path


def _load_fresh_training_report(
    path: Path,
    *,
    previous_digest: str | None,
) -> tuple[dict[str, Any] | None, str | None, str | None]:
    try:
        if path.stat().st_size > _MAX_TRAINING_REPORT_BYTES:
            raise ValueError("training report exceeds the supervisor size limit")
        digest = _file_sha256(path)
        if digest == previous_digest:
            raise ValueError("training report was not replaced by this attempt")
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise TypeError("training report must contain a JSON object")
        return payload, digest, None
    except (json.JSONDecodeError, OSError, TypeError, ValueError) as error:
        return None, None, f"{type(error).__name__}: {error}"


def _verified_preemption(payload: dict[str, Any]) -> bool:
    preemption = payload.get("preemption")
    return (
        _governed_training_report(payload)
        and payload.get("status") == "preempted_runtime_smoke"
        and isinstance(preemption, dict)
        and preemption.get("requested") is True
        and preemption.get("checkpoint_published") is True
        and preemption.get("resume_required") is True
    )


def _governed_training_report(payload: dict[str, Any]) -> bool:
    safety = payload.get("safety")
    required_safety = (
        "atomic_progress_report",
        "cross_rank_loss_finite_vote",
        "cross_rank_gradient_finite_vote",
        "optimizer_step_after_global_finite_vote",
        "coordinated_preemption_checkpoint",
        "automatic_verified_checkpoint_selection",
        "checkpoint_storage_admission_before_write",
    )
    return (
        payload.get("schema_version") == 1
        and payload.get("stage") == "M1_350m_distributed_smoke"
        and isinstance(safety, dict)
        and all(safety.get(field) is True for field in required_safety)
    )


def _preemption_checkpoint(
    payload: dict[str, Any],
    *,
    run_directory: Path,
) -> str | None:
    checkpoints = payload.get("checkpoints")
    if not isinstance(checkpoints, list) or not checkpoints:
        return None
    checkpoint = checkpoints[-1]
    if not isinstance(checkpoint, str):
        return None
    path = Path(checkpoint)
    if path.is_symlink() or not path.is_dir():
        return None
    resolved = path.resolve()
    checkpoint_root = (run_directory / "checkpoints").resolve()
    try:
        resolved.relative_to(checkpoint_root)
    except ValueError:
        return None
    return str(resolved)


def _clear_preemption_request(path: Path | None) -> None:
    if path is None:
        return
    if path.is_symlink():
        raise ValueError("preemption request must be a regular non-symlink file")
    if not path.exists():
        return
    if not path.is_file():
        raise ValueError("preemption request must be a regular non-symlink file")
    path.unlink()


def _build_report(
    command: list[str],
    config: TrainingRestartSupervisorConfig,
    *,
    attempts: list[dict[str, Any]],
    restarts: int,
    status: str,
    elapsed_seconds: float,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "stage": "M1_training_restart_supervisor",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "passed": status == "completed",
        "elapsed_seconds": elapsed_seconds,
        "config": asdict(config),
        "command": command,
        "attempt_count": len(attempts),
        "preemption_restarts_performed": restarts,
        "attempts": attempts,
        "safety": {
            "bounded_preemption_restarts": True,
            "restart_only_after_published_checkpoint": True,
            "non_preemption_failure_stops": True,
            "fresh_report_required_per_attempt": True,
            "atomic_supervisor_heartbeat": True,
        },
    }


def _publish_supervisor_report(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write_json(path, payload)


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


def _optional_file_sha256(path: Path) -> str | None:
    try:
        return _file_sha256(path)
    except OSError:
        return None


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
