"""Reproducible CPU host qualification for the M1 distributed training plane."""
from __future__ import annotations

import json
import math
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypeGuard, cast

import torch

from ..config import TepidH1Config
from ..data import write_token_manifest, write_token_shard
from ..evaluation.delta_backend import (
    DeltaBackendValidationConfig,
    validate_delta_backend,
)
from ..kernels import fla_gdn2_status
from ..modeling import (
    TepidH1CausalLM,
    TransformerBaselineCausalLM,
    TransformerBaselineConfig,
    baseline_parameter_estimate,
)
from ..sizing import hybrid_parameter_estimate, m1_350m_readiness_report
from ..storage import FilesystemCheckpointArchive

_ARCHITECTURES = ("hybrid", "dense-baseline")
_RECOVERY_FIELDS = ("step", "loss", "gradient_norm", "trained_tokens", "learning_rate")


@dataclass(frozen=True)
class M1HostQualificationConfig:
    """Bounded settings for a deterministic multi-process host qualification."""

    world_size: int = 2
    sequence_length: int = 7
    timeout_seconds: int = 300
    include_delta_inductor: bool = False
    keep_artifacts: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.world_size, bool) or not isinstance(self.world_size, int):
            raise TypeError("world_size must be an integer")
        if not 2 <= self.world_size <= 8:
            raise ValueError("world_size must be between 2 and 8")
        if isinstance(self.sequence_length, bool) or not isinstance(self.sequence_length, int):
            raise TypeError("sequence_length must be an integer")
        if not 2 <= self.sequence_length < TepidH1Config.smoke().max_position_embeddings:
            raise ValueError("sequence_length must be between 2 and 63")
        if isinstance(self.timeout_seconds, bool) or not isinstance(self.timeout_seconds, int):
            raise TypeError("timeout_seconds must be an integer")
        if not 30 <= self.timeout_seconds <= 3600:
            raise ValueError("timeout_seconds must be between 30 and 3600")
        if not isinstance(self.include_delta_inductor, bool):
            raise TypeError("include_delta_inductor must be a boolean")
        if not isinstance(self.keep_artifacts, bool):
            raise TypeError("keep_artifacts must be a boolean")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def m1_host_qualification_plan(config: M1HostQualificationConfig) -> dict[str, Any]:
    """Describe the bounded work without creating data or launching processes."""
    launches_per_architecture = 3
    return {
        "schema_version": 1,
        "stage": "M1_350m_host_qualification",
        "status": "dry_run",
        "config": config.to_dict(),
        "checks": {
            "m1_static_parameter_instantiation": True,
            "m1_width_delta_eager_parity": True,
            "m1_width_delta_inductor_parity": config.include_delta_inductor,
            "architectures": list(_ARCHITECTURES),
            "per_architecture": [
                "two-process coordinated preemption after one step",
                "checkpoint archive checksum and restore probe",
                "two-process automatic checkpoint discovery and resumed step",
                "two-process uninterrupted control",
                "exact deterministic metric comparison",
            ],
        },
        "torchrun": {
            "launches_per_architecture": launches_per_architecture,
            "total_launches": launches_per_architecture * len(_ARCHITECTURES),
            "processes_per_launch": config.world_size,
            "strategy": "ddp",
            "backend": "gloo",
            "dtype": "float32",
            "delta_backend": "eager",
        },
        "storage": {
            "temporary_workspace": True,
            "cleanup_on_success_or_failure": not config.keep_artifacts,
            "artifacts_retained": config.keep_artifacts,
        },
        "limitations": [
            "This qualifies the CPU host control plane, not CUDA kernels or FSDP.",
            "The model instantiated at M1 width is not trained during this bounded smoke.",
        ],
    }


def compare_recovery_metrics(
    interrupted_report: dict[str, Any],
    resumed_report: dict[str, Any],
    control_report: dict[str, Any],
) -> dict[str, Any]:
    """Compare deterministic metrics from split execution with a continuous control."""
    interrupted = _report_steps(interrupted_report, "interrupted")
    resumed = _report_steps(resumed_report, "resumed")
    control = _report_steps(control_report, "control")
    split = interrupted + resumed
    length_matches = len(split) == len(control)
    comparisons: list[dict[str, Any]] = []
    for index in range(min(len(split), len(control))):
        actual = split[index]
        expected = control[index]
        fields = {
            field: {
                "split": actual.get(field),
                "control": expected.get(field),
                "exact_match": actual.get(field) == expected.get(field),
            }
            for field in _RECOVERY_FIELDS
        }
        comparisons.append(
            {
                "index": index,
                "step": actual.get("step"),
                "passed": all(item["exact_match"] for item in fields.values()),
                "fields": fields,
            }
        )
    return {
        "schema_version": 1,
        "fields": list(_RECOVERY_FIELDS),
        "split_step_count": len(split),
        "control_step_count": len(control),
        "length_matches": length_matches,
        "comparisons": comparisons,
        "passed": length_matches and all(item["passed"] for item in comparisons),
    }


def run_m1_host_qualification(
    config: M1HostQualificationConfig,
    *,
    work_root: str | Path | None = None,
) -> dict[str, Any]:
    """Execute static, Delta and exact distributed-recovery host gates."""
    started = time.perf_counter()
    workspace = _create_workspace(work_root)
    report: dict[str, Any] = {
        "schema_version": 1,
        "stage": "M1_350m_host_qualification",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "config": config.to_dict(),
        "environment": _environment(),
        "production_delta_candidate": fla_gdn2_status().to_dict(),
        "static_validation": None,
        "delta_backends": {},
        "architectures": {},
        "errors": [],
    }
    try:
        manifest_path = _prepare_smoke_corpus(workspace)
        try:
            report["static_validation"] = _static_validation(config.world_size)
        except (OSError, RuntimeError, TypeError, ValueError) as error:
            report["errors"].append(_error_payload("static_validation", error))

        for backend in ("eager", "inductor"):
            if backend == "inductor" and not config.include_delta_inductor:
                continue
            try:
                delta = validate_delta_backend(
                    DeltaBackendValidationConfig(
                        backend=backend,
                        model_variant="350m",
                        device="cpu",
                        dtype="float32",
                        batch_size=1,
                        sequence_length=2,
                        iterations=1,
                        verify_gradients=True,
                    )
                )
                report["delta_backends"][backend] = {
                    "passed": delta["numerical_passed"]
                    and delta["qualification"]["m1_width_evidence"],
                    "report": delta,
                }
            except (OSError, RuntimeError, TypeError, ValueError) as error:
                report["delta_backends"][backend] = {
                    "passed": False,
                    "error": _error_payload(f"delta_{backend}", error),
                }

        for architecture in _ARCHITECTURES:
            try:
                report["architectures"][architecture] = _qualify_architecture(
                    config,
                    workspace=workspace,
                    manifest_path=manifest_path,
                    architecture=architecture,
                )
            except (OSError, RuntimeError, TypeError, ValueError) as error:
                report["architectures"][architecture] = {
                    "passed": False,
                    "error": _error_payload(f"architecture_{architecture}", error),
                }
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        report["errors"].append(_error_payload("qualification_setup", error))
    finally:
        retained_workspace: str | None = str(workspace) if config.keep_artifacts else None
        cleanup_error: str | None = None
        if not config.keep_artifacts:
            try:
                shutil.rmtree(workspace)
            except OSError as error:
                cleanup_error = f"{type(error).__name__}: {error}"
                retained_workspace = str(workspace)
        report["storage"] = {
            "workspace_retained": retained_workspace is not None,
            "workspace": retained_workspace,
            "cleanup_attempted": not config.keep_artifacts,
            "cleanup_passed": cleanup_error is None,
            "cleanup_error": cleanup_error,
        }

    static = report["static_validation"]
    delta_reports = report["delta_backends"]
    architectures = report["architectures"]
    passed = (
        isinstance(static, dict)
        and static.get("passed") is True
        and bool(delta_reports)
        and all(item.get("passed") is True for item in delta_reports.values())
        and set(architectures) == set(_ARCHITECTURES)
        and all(item.get("passed") is True for item in architectures.values())
        and not report["errors"]
        and report["storage"]["cleanup_passed"] is True
    )
    report["passed"] = passed
    report["status"] = "passed" if passed else "failed"
    report["elapsed_seconds"] = time.perf_counter() - started
    report["limitations"] = [
        "This is CPU DDP/Gloo control-plane evidence, not target CUDA/FSDP qualification.",
        "M1-width models are instantiated on the meta device; bounded training uses smoke shapes.",
        "Delta sequence length 512 and a target CUDA kernel remain open gates.",
    ]
    return report


def _static_validation(world_size: int) -> dict[str, Any]:
    model_config = TepidH1Config.m1_350m()
    baseline_config = TransformerBaselineConfig.active_parameter_matched(model_config)
    with torch.device("meta"):
        hybrid = TepidH1CausalLM(model_config)
        baseline = TransformerBaselineCausalLM(baseline_config)
    hybrid_actual = sum(parameter.numel() for parameter in hybrid.parameters())
    baseline_actual = sum(parameter.numel() for parameter in baseline.parameters())
    hybrid_expected = hybrid_parameter_estimate(model_config)["physical_parameters"]
    baseline_expected = baseline_parameter_estimate(baseline_config)["physical_parameters"]
    return {
        "sizing": m1_350m_readiness_report(
            world_size=world_size,
            training_tokens=10_000_000_000,
        ),
        "models": {
            "hybrid": {
                "device": "meta",
                "actual_parameters": hybrid_actual,
                "expected_parameters": hybrid_expected,
                "matched": hybrid_actual == hybrid_expected,
            },
            "dense-baseline": {
                "device": "meta",
                "actual_parameters": baseline_actual,
                "expected_parameters": baseline_expected,
                "matched": baseline_actual == baseline_expected,
            },
        },
        "passed": hybrid_actual == hybrid_expected and baseline_actual == baseline_expected,
    }


def _qualify_architecture(
    config: M1HostQualificationConfig,
    *,
    workspace: Path,
    manifest_path: Path,
    architecture: str,
) -> dict[str, Any]:
    architecture_root = workspace / architecture
    reports_root = architecture_root / "reports"
    archive_root = workspace / "archive"
    namespace = f"host-{architecture}"
    reports_root.mkdir(parents=True)

    supervised_run_directory = architecture_root / "supervised-run"
    stale_partial = supervised_run_directory / "checkpoints" / ".step-00000001.partial"
    stale_partial.mkdir(parents=True)
    stale_partial_file = stale_partial / "rank-00000.distcp"
    stale_partial_file.write_bytes(b"abandoned-checkpoint-fragment")
    stale_time = time.time() - 7_200
    os.utime(stale_partial_file, (stale_time, stale_time))

    preemption_file = supervised_run_directory / "preemption.request"
    preemption_file.touch()
    supervised_training_report_path = reports_root / "supervised-training.json"
    restart_supervisor_report_path = reports_root / "restart-supervisor.json"
    attempt_reports = reports_root / "restart-attempts"
    _run_supervised_training(
        config,
        manifest_path=manifest_path,
        run_directory=supervised_run_directory,
        training_report_path=supervised_training_report_path,
        supervisor_report_path=restart_supervisor_report_path,
        attempt_report_directory=attempt_reports,
        architecture=architecture,
        archive_root=archive_root,
        archive_namespace=namespace,
        preemption_file=preemption_file,
    )
    restart_supervisor = _load_json(restart_supervisor_report_path)
    interrupted_report = _load_json(attempt_reports / "attempt-001.json")
    resumed_report = _load_json(attempt_reports / "attempt-002.json")
    restart_attempts = restart_supervisor.get("attempts")
    restart_supervisor_passed = (
        restart_supervisor.get("status") == "completed"
        and restart_supervisor.get("passed") is True
        and restart_supervisor.get("attempt_count") == 2
        and restart_supervisor.get("preemption_restarts_performed") == 1
        and isinstance(restart_attempts, list)
        and len(restart_attempts) == 2
        and restart_attempts[0].get("decision") == "restart_verified_preemption"
        and restart_attempts[1].get("decision") == "complete"
        and not preemption_file.exists()
    )
    preemption = interrupted_report.get("preemption")
    if not isinstance(preemption, dict):
        raise TypeError("interrupted run must contain coordinated preemption evidence")
    preemption_passed = (
        interrupted_report.get("status") == "preempted_runtime_smoke"
        and preemption.get("requested") is True
        and preemption.get("trigger") == "request_file"
        and preemption.get("checkpoint_published") is True
        and preemption.get("resume_required") is True
    )
    archives = interrupted_report.get("checkpoint_archives")
    if not isinstance(archives, list) or len(archives) != 1:
        raise ValueError("interrupted run must publish exactly one checkpoint archive")

    checkpoint_group = "step-00000001"
    archive = FilesystemCheckpointArchive(archive_root, namespace=namespace)
    probe = archive.probe_checkpoint_restore(checkpoint_group)
    restored_checkpoint = architecture_root / "restored" / checkpoint_group
    restore = archive.restore_checkpoint_group(checkpoint_group, restored_checkpoint)
    automatic_recovery = resumed_report.get("recovery")
    initial_recovery = interrupted_report.get("recovery")
    if not isinstance(automatic_recovery, dict):
        raise TypeError("resumed run must contain automatic recovery evidence")
    if not isinstance(initial_recovery, dict):
        raise TypeError("initial run must contain fresh automatic recovery evidence")
    interrupted_cleanup = interrupted_report.get("storage_cleanup")
    interrupted_admission = interrupted_report.get("checkpoint_admission")
    cleanup_cycles = [
        item
        for collection in (interrupted_admission, interrupted_cleanup)
        if isinstance(collection, list)
        for item in collection
        if isinstance(item, dict)
    ]
    partial_cleanup_passed = (
        bool(cleanup_cycles)
        and any(
            str(artifact_id).startswith("abandoned-partial:")
            for cycle in cleanup_cycles
            for artifact_id in cycle.get("cleanup", {}).get(
                "trashed_artifact_ids",
                [],
            )
        )
    )
    abandoned_partials = initial_recovery.get("abandoned_partials")
    automatic_recovery_passed = (
        initial_recovery.get("mode") == "fresh"
        and automatic_recovery.get("mode") == "auto_resume"
        and automatic_recovery.get("checkpoint")
        == str((supervised_run_directory / "checkpoints" / checkpoint_group).resolve())
        and automatic_recovery.get("checkpoint_step") == 1
        and automatic_recovery.get("candidate_count") == 1
        and automatic_recovery.get("rejected_candidate_count") == 0
        and isinstance(abandoned_partials, dict)
        and abandoned_partials.get("moved_directory_count") == 1
        and abandoned_partials.get("newly_registered_file_count") == 1
        and partial_cleanup_passed
    )

    control_report_path = reports_root / "control.json"
    _run_training(
        config,
        manifest_path=manifest_path,
        run_directory=architecture_root / "control-run",
        report_path=control_report_path,
        architecture=architecture,
        steps=2,
    )
    control_report = _load_json(control_report_path)
    recovery = compare_recovery_metrics(interrupted_report, resumed_report, control_report)
    runtime_telemetry = _host_runtime_telemetry(
        config,
        interrupted=interrupted_report,
        resumed=resumed_report,
        control=control_report,
    )
    archive_passed = (
        archives[0].get("restore_probe_passed") is True
        and probe.restore_probe_passed
        and restore.restore_probe_passed
        and probe.content_sha256 == restore.content_sha256
    )
    return {
        "passed": (
            preemption_passed
            and automatic_recovery_passed
            and restart_supervisor_passed
            and archive_passed
            and recovery["passed"]
            and runtime_telemetry["passed"]
        ),
        "launches": 3,
        "distributed": {
            "world_size": config.world_size,
            "strategy": "ddp",
            "backend": "gloo",
            "dtype": "float32",
            "delta_backend": "eager",
        },
        "archive_restore": {
            "checkpoint_group": checkpoint_group,
            "content_sha256": restore.content_sha256,
            "object_count": len(restore.objects),
            "total_bytes": restore.total_bytes,
            "training_restore_probe_passed": archives[0].get("restore_probe_passed"),
            "independent_probe_passed": probe.restore_probe_passed,
            "restore_passed": restore.restore_probe_passed,
            "passed": archive_passed,
        },
        "preemption": {
            "status": interrupted_report.get("status"),
            "requested": preemption.get("requested"),
            "trigger": preemption.get("trigger"),
            "checkpoint_published": preemption.get("checkpoint_published"),
            "resume_required": preemption.get("resume_required"),
            "passed": preemption_passed,
        },
        "automatic_recovery": {
            **automatic_recovery,
            "initial_abandoned_partials": abandoned_partials,
            "partial_cleanup_passed": partial_cleanup_passed,
            "passed": automatic_recovery_passed,
        },
        "restart_supervisor": {
            "status": restart_supervisor.get("status"),
            "attempt_count": restart_supervisor.get("attempt_count"),
            "preemption_restarts_performed": restart_supervisor.get(
                "preemption_restarts_performed"
            ),
            "safety": restart_supervisor.get("safety"),
            "attempt_decisions": (
                [attempt.get("decision") for attempt in restart_attempts]
                if isinstance(restart_attempts, list)
                else []
            ),
            "passed": restart_supervisor_passed,
        },
        "exact_recovery": recovery,
        "runtime_telemetry": runtime_telemetry,
    }


def _host_runtime_telemetry(
    config: M1HostQualificationConfig,
    *,
    interrupted: dict[str, Any],
    resumed: dict[str, Any],
    control: dict[str, Any],
) -> dict[str, Any]:
    expected = {
        "interrupted": (interrupted, 1, 1),
        "resumed": (resumed, 1, 1),
        "control": (control, 2, 0),
    }
    reports: dict[str, dict[str, Any]] = {}
    for name, (report, step_count, archive_count) in expected.items():
        environment = report.get("environment")
        telemetry = report.get("telemetry")
        if not isinstance(environment, dict) or not isinstance(telemetry, dict):
            raise TypeError(f"{name} report is missing runtime environment or telemetry")
        topology = environment.get("topology")
        signature = environment.get("hardware_signature_sha256")
        if not isinstance(topology, dict):
            raise TypeError(f"{name} report is missing topology")
        admission_summary = _checkpoint_admission_summary(
            report.get("checkpoint_admission"),
            expected_count=step_count,
        )
        checks = {
            "rank_count": topology.get("rank_count") == config.world_size,
            "world_size": topology.get("world_size") == config.world_size,
            "cpu_rank_count": topology.get("cuda_rank_count") == 0,
            "not_target_hardware": environment.get("target_hardware_evidence") is False,
            "hardware_signature": (
                isinstance(signature, str)
                and len(signature) == 64
                and all(character in "0123456789abcdef" for character in signature)
            ),
            "step_count": telemetry.get("step_count") == step_count,
            "checkpoint_count": telemetry.get("checkpoint_count") == step_count,
            "checkpoint_admission_count": (
                telemetry.get("checkpoint_admission_count") == step_count
            ),
            "checkpoint_admission_records": admission_summary["passed"],
            "archive_count": telemetry.get("archive_count") == archive_count,
            "storage_cleanup_count": telemetry.get("storage_cleanup_count") == step_count,
            "effective_throughput": _positive_finite(
                telemetry.get("effective_tokens_per_second")
            ),
            "runtime_elapsed": _positive_finite(telemetry.get("runtime_elapsed_seconds")),
            "cpu_peak_memory": telemetry.get("peak_memory_reserved_bytes_per_rank_max") == 0,
            "mfu_unavailable": telemetry.get("model_flops_utilization_proxy") is None,
        }
        reports[name] = {
            "passed": all(checks.values()),
            "checks": checks,
            "hardware_signature_sha256": signature,
            "effective_tokens_per_second": telemetry.get("effective_tokens_per_second"),
            "runtime_elapsed_seconds": telemetry.get("runtime_elapsed_seconds"),
            "checkpoint_count": telemetry.get("checkpoint_count"),
            "checkpoint_admission_count": telemetry.get(
                "checkpoint_admission_count"
            ),
            "checkpoint_admission": admission_summary,
            "archive_count": telemetry.get("archive_count"),
            "storage_cleanup_count": telemetry.get("storage_cleanup_count"),
        }
    signatures = {
        item["hardware_signature_sha256"]
        for item in reports.values()
    }
    signatures_match = len(signatures) == 1
    return {
        "reports": reports,
        "hardware_signatures_match": signatures_match,
        "passed": signatures_match and all(item["passed"] for item in reports.values()),
    }


def _positive_finite(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        and float(value) > 0
    )


def _checkpoint_admission_summary(
    value: Any,
    *,
    expected_count: int,
) -> dict[str, Any]:
    records = value if isinstance(value, list) else []
    required_values: list[int] = []
    sources: set[str] = set()
    valid = len(records) == expected_count
    for item in records:
        if not isinstance(item, dict):
            valid = False
            continue
        disk_after = item.get("disk_after")
        reservation = item.get("reservation")
        reserve = item.get("checkpoint_reserve_bytes")
        hard_floor = item.get("hard_watermark_free_floor_bytes")
        required = item.get("required_free_bytes")
        hard_fraction = item.get("hard_fraction")
        if not isinstance(disk_after, dict) or not isinstance(reservation, dict):
            valid = False
            continue
        total = disk_after.get("total_bytes")
        used = disk_after.get("used_bytes")
        free = disk_after.get("free_bytes")
        item_valid = (
            item.get("schema_version") == 1
            and item.get("stage") == "M1_checkpoint_storage_admission"
            and item.get("admitted") is True
            and _non_boolean_int(reserve)
            and _non_boolean_int(hard_floor)
            and _non_boolean_int(required)
            and _non_boolean_int(total)
            and _non_boolean_int(used)
            and _non_boolean_int(free)
            and reserve > 0
            and hard_floor > 0
            and required == reserve + hard_floor
            and total > 0
            and 0 <= used <= total
            and required <= free <= total
            and _fraction(hard_fraction)
            and used / total < hard_fraction
        )
        valid = valid and item_valid
        if item_valid:
            required_values.append(cast(int, required))
            source = reservation.get("source")
            if isinstance(source, str):
                sources.add(source)
    return {
        "passed": valid,
        "record_count": len(records),
        "required_free_bytes_min": min(required_values) if required_values else None,
        "required_free_bytes_max": max(required_values) if required_values else None,
        "reservation_sources": sorted(sources),
    }


def _non_boolean_int(value: Any) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _fraction(value: Any) -> TypeGuard[int | float]:
    return _positive_finite(value) and float(value) < 1


def _run_supervised_training(
    config: M1HostQualificationConfig,
    *,
    manifest_path: Path,
    run_directory: Path,
    training_report_path: Path,
    supervisor_report_path: Path,
    attempt_report_directory: Path,
    architecture: str,
    archive_root: Path,
    archive_namespace: str,
    preemption_file: Path,
) -> None:
    training_command = _training_command(
        config,
        manifest_path=manifest_path,
        run_directory=run_directory,
        report_path=training_report_path,
        architecture=architecture,
        steps=2,
        archive_root=archive_root,
        archive_namespace=archive_namespace,
        preemption_file=preemption_file,
        auto_resume=True,
    )
    command = [
        sys.executable,
        "-m",
        "tepid_h1.cli",
        "m1-train-supervise",
        "--training-report",
        str(training_report_path),
        "--report",
        str(supervisor_report_path),
        "--attempt-report-directory",
        str(attempt_report_directory),
        "--preemption-file",
        str(preemption_file),
        "--max-preemption-restarts",
        "1",
        "--restart-backoff-seconds",
        "0",
        "--",
        *training_command,
    ]
    completed = _run_qualification_command(config, command)
    if completed.returncode != 0:
        output = completed.stderr or completed.stdout
        raise RuntimeError(
            "training restart supervisor exited with status "
            f"{completed.returncode}: {_output_tail(output)}"
        )
    required_reports = (
        training_report_path,
        supervisor_report_path,
        attempt_report_directory / "attempt-001.json",
        attempt_report_directory / "attempt-002.json",
    )
    if not all(path.is_file() for path in required_reports):
        raise RuntimeError("training restart supervisor did not publish all attempt reports")


def _run_training(
    config: M1HostQualificationConfig,
    *,
    manifest_path: Path,
    run_directory: Path,
    report_path: Path,
    architecture: str,
    steps: int,
    resume_from: Path | None = None,
    archive_root: Path | None = None,
    archive_namespace: str | None = None,
    preemption_file: Path | None = None,
    expect_preemption: bool = False,
    auto_resume: bool = False,
) -> None:
    command = _training_command(
        config,
        manifest_path=manifest_path,
        run_directory=run_directory,
        report_path=report_path,
        architecture=architecture,
        steps=steps,
        resume_from=resume_from,
        archive_root=archive_root,
        archive_namespace=archive_namespace,
        preemption_file=preemption_file,
        auto_resume=auto_resume,
    )
    completed = _run_qualification_command(config, command)
    if completed.returncode != 0 and not expect_preemption:
        output = completed.stderr or completed.stdout
        raise RuntimeError(
            f"torchrun exited with status {completed.returncode}: {_output_tail(output)}"
        )
    if not report_path.is_file():
        raise RuntimeError("torchrun completed without writing its primary-rank report")
    if expect_preemption and completed.returncode == 0:
        raise RuntimeError("torchrun preemption drill unexpectedly exited with status zero")


def _training_command(
    config: M1HostQualificationConfig,
    *,
    manifest_path: Path,
    run_directory: Path,
    report_path: Path,
    architecture: str,
    steps: int,
    resume_from: Path | None = None,
    archive_root: Path | None = None,
    archive_namespace: str | None = None,
    preemption_file: Path | None = None,
    auto_resume: bool = False,
) -> list[str]:
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        f"--nproc-per-node={config.world_size}",
        "-m",
        "tepid_h1.cli",
        "m1-train",
        "--manifest",
        str(manifest_path),
        "--run-directory",
        str(run_directory),
        "--report",
        str(report_path),
        "--architecture",
        architecture,
        "--model-variant",
        "smoke",
        "--strategy",
        "ddp",
        "--backend",
        "gloo",
        "--dtype",
        "float32",
        "--steps",
        str(steps),
        "--total-steps",
        "2",
        "--warmup-steps",
        "1",
        "--sequence-length",
        str(config.sequence_length),
        "--micro-batch-size",
        "1",
        "--gradient-accumulation-steps",
        "1",
        "--process-group-timeout-seconds",
        str(config.timeout_seconds),
        "--checkpoint-every-steps",
        "1",
        "--storage-gc-every-steps",
        "1",
    ]
    if resume_from is not None:
        command.extend(("--resume-from", str(resume_from)))
    if auto_resume:
        command.append("--auto-resume")
    if preemption_file is not None:
        command.extend(("--preemption-file", str(preemption_file)))
    if archive_root is not None:
        if archive_namespace is None:
            raise ValueError("archive_namespace is required with archive_root")
        command.extend(
            (
                "--archive-root",
                str(archive_root),
                "--archive-namespace",
                archive_namespace,
            )
        )
    return command


def _run_qualification_command(
    config: M1HostQualificationConfig,
    command: list[str],
) -> subprocess.CompletedProcess[str]:
    environment = os.environ.copy()
    environment["OMP_NUM_THREADS"] = "1"
    source_root = Path(__file__).resolve().parents[2]
    previous_pythonpath = environment.get("PYTHONPATH")
    environment["PYTHONPATH"] = (
        str(source_root)
        if not previous_pythonpath
        else f"{source_root}{os.pathsep}{previous_pythonpath}"
    )
    try:
        return subprocess.run(
            command,
            cwd=source_root.parent,
            env=environment,
            check=False,
            capture_output=True,
            text=True,
            timeout=config.timeout_seconds,
        )
    except subprocess.TimeoutExpired as error:
        output = error.stderr or error.stdout or ""
        if isinstance(output, bytes):
            output = output.decode(errors="replace")
        raise RuntimeError(
            f"qualification command timed out after {config.timeout_seconds} seconds: "
            f"{_output_tail(output)}"
        ) from error


def _prepare_smoke_corpus(workspace: Path) -> Path:
    data_root = workspace / "data"
    shard_path = data_root / "tokens-00000.bin"
    manifest_path = data_root / "manifest.json"
    model = TepidH1Config.smoke()
    tokens = [index % (model.vocab_size - 1) for index in range(512)]
    write_token_shard(
        [tokens],
        shard_path,
        vocab_size=model.vocab_size,
        eos_token_id=model.vocab_size - 1,
    )
    write_token_manifest(
        manifest_path,
        corpus_id="m1-host-qualification-v1",
        vocab_size=model.vocab_size,
        eos_token_id=model.vocab_size - 1,
        shard_paths=[shard_path],
    )
    return manifest_path


def _create_workspace(work_root: str | Path | None) -> Path:
    root: Path | None = None
    if work_root is not None:
        root = Path(work_root).expanduser().resolve()
        root.mkdir(parents=True, exist_ok=True)
        if root == Path(root.anchor) or len(root.parts) < 2:
            raise ValueError("work_root is too broad")
    return Path(tempfile.mkdtemp(prefix="tepid-m1-host-", dir=root))


def _report_steps(report: dict[str, Any], label: str) -> list[dict[str, Any]]:
    steps = report.get("steps")
    if not isinstance(steps, list) or not steps:
        raise ValueError(f"{label} report must contain at least one training step")
    if not all(isinstance(step, dict) for step in steps):
        raise ValueError(f"{label} report steps must be objects")
    return steps


def _load_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid qualification report JSON: {path}") from error
    if not isinstance(payload, dict):
        raise TypeError(f"qualification report must be a JSON object: {path}")
    return payload


def _environment() -> dict[str, Any]:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": torch.cuda.device_count(),
        "cpu_count": os.cpu_count(),
    }


def _error_payload(phase: str, error: Exception) -> dict[str, str]:
    return {
        "phase": phase,
        "type": type(error).__name__,
        "message": str(error),
    }


def _output_tail(output: str, *, lines: int = 40) -> str:
    return "\n".join(output.strip().splitlines()[-lines:])
