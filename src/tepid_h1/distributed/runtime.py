"""Torchrun-based DDP/FSDP training runtime for the M1 candidate."""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import platform
import signal
import socket
import statistics
import tempfile
import time
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from functools import partial
from pathlib import Path
from typing import Any, TextIO

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.nn.parallel import DistributedDataParallel

from ..data.token_shards import (
    DeterministicBatchCursor,
    DistributedBatchConfig,
    MemoryMappedTokenCorpus,
)
from ..modeling.baseline import (
    TransformerBaselineBlock,
    TransformerBaselineCausalLM,
    TransformerBaselineConfig,
    baseline_parameter_estimate,
)
from ..modeling.model import TepidH1Block, TepidH1CausalLM
from ..sizing import hybrid_parameter_estimate
from ..training import WarmupCosineScheduler
from .config import DistributedTrainingConfig

PREEMPTION_EXIT_CODE = 75
TRAINING_SAFETY_CONTRACT = {
    "atomic_progress_report": True,
    "cross_rank_loss_finite_vote": True,
    "cross_rank_gradient_finite_vote": True,
    "optimizer_step_after_global_finite_vote": True,
    "coordinated_preemption_checkpoint": True,
    "automatic_verified_checkpoint_selection": True,
    "checkpoint_storage_admission_before_write": True,
}

_CHECKPOINT_BYTES_PER_PARAMETER = 16
_CHECKPOINT_RESERVE_HEADROOM_NUMERATOR = 11
_CHECKPOINT_RESERVE_HEADROOM_DENOMINATOR = 10
_CHECKPOINT_METADATA_RESERVE_BYTES = 64 * 1024 * 1024


class CheckpointStorageAdmissionError(RuntimeError):
    """The managed filesystem cannot safely admit the next checkpoint write."""


@dataclass(frozen=True)
class DistributedContext:
    rank: int
    local_rank: int
    world_size: int
    backend: str
    device: torch.device

    @property
    def is_primary(self) -> bool:
        return self.rank == 0


class _PreemptionController:
    def __init__(self) -> None:
        self.signal_number = 0
        self._previous_handlers: dict[int, Any] = {}

    def install(self) -> None:
        for name in ("SIGTERM", "SIGUSR1"):
            signal_number = getattr(signal, name, None)
            if signal_number is None:
                continue
            self._previous_handlers[signal_number] = signal.getsignal(signal_number)
            signal.signal(signal_number, self._handle)

    def restore(self) -> None:
        for signal_number, previous in self._previous_handlers.items():
            signal.signal(signal_number, previous)
        self._previous_handlers.clear()

    def _handle(self, signal_number: int, _: object) -> None:
        if self.signal_number == 0:
            self.signal_number = signal_number


def initialize_distributed(config: DistributedTrainingConfig) -> DistributedContext:
    required = ("RANK", "LOCAL_RANK", "WORLD_SIZE")
    missing = [name for name in required if name not in os.environ]
    if missing:
        raise RuntimeError(
            "distributed training must be launched with torchrun; missing " + ", ".join(missing)
        )
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    if world_size <= 0 or not 0 <= rank < world_size or local_rank < 0:
        raise ValueError("invalid torchrun rank environment")

    backend = config.backend
    if backend == "auto":
        backend = "nccl" if torch.cuda.is_available() else "gloo"
    if backend == "nccl":
        if not torch.cuda.is_available():
            raise RuntimeError("NCCL requires CUDA")
        if local_rank >= torch.cuda.device_count():
            raise RuntimeError("LOCAL_RANK exceeds visible CUDA devices")
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")
    if config.strategy == "fsdp" and device.type != "cuda":
        raise RuntimeError("M1 FSDP execution requires CUDA; use DDP+Gloo for CPU smoke only")
    if (
        config.dtype == "bfloat16"
        and device.type == "cuda"
        and not torch.cuda.is_bf16_supported()
    ):
        raise RuntimeError("the selected CUDA device does not support bfloat16")
    if config.dtype == "bfloat16" and device.type == "cpu" and config.model_variant != "smoke":
        raise RuntimeError("CPU bfloat16 is only allowed for the smoke variant")

    dist.init_process_group(
        backend=backend,
        init_method="env://",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=config.process_group_timeout_seconds),
    )
    return DistributedContext(
        rank=rank,
        local_rank=local_rank,
        world_size=world_size,
        backend=backend,
        device=device,
    )


def _acquire_distributed_run_lock(
    context: DistributedContext,
    run_directory: str | Path,
) -> TextIO | None:
    handle: TextIO | None = None
    result: list[Any] = [None]
    if context.is_primary:
        try:
            from ..storage import StorageLifecycleManager

            manager = StorageLifecycleManager(run_directory)
            lock_path = manager.control / "runtime.lock"
            handle = lock_path.open("a+", encoding="utf-8")
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            handle.seek(0)
            handle.truncate()
            json.dump(
                {
                    "pid": os.getpid(),
                    "hostname": socket.gethostname(),
                    "acquired_at": datetime.now(timezone.utc).isoformat(),
                },
                handle,
                sort_keys=True,
            )
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
            result[0] = {"acquired": True}
        except (OSError, RuntimeError, TypeError, ValueError) as error:
            if handle is not None:
                handle.close()
                handle = None
            result[0] = {
                "acquired": False,
                "error": f"{type(error).__name__}: {error}",
            }
    dist.broadcast_object_list(result, src=0)
    outcome = result[0]
    if not isinstance(outcome, dict) or outcome.get("acquired") is not True:
        detail = outcome.get("error") if isinstance(outcome, dict) else "invalid lock result"
        raise RuntimeError(f"distributed run directory lock was not acquired: {detail}")
    return handle


def _coordinated_automatic_recovery_plan(
    context: DistributedContext,
    *,
    run_directory: str | Path,
    config: DistributedTrainingConfig,
    manifest_content_sha256: str,
) -> dict[str, Any]:
    result: list[Any] = [None]
    if context.is_primary:
        try:
            from .checkpoint import prepare_automatic_recovery

            result[0] = prepare_automatic_recovery(
                run_directory,
                config=config,
                world_size=context.world_size,
                manifest_content_sha256=manifest_content_sha256,
            )
        except (OSError, RuntimeError, TypeError, ValueError) as error:
            result[0] = {
                "error": f"{type(error).__name__}: {error}",
            }
    dist.broadcast_object_list(result, src=0)
    plan = result[0]
    if not isinstance(plan, dict):
        raise TypeError("automatic recovery returned an invalid plan")
    if "error" in plan:
        raise RuntimeError(f"automatic recovery failed: {plan['error']}")
    return plan


def _checkpoint_storage_reservation(
    config: DistributedTrainingConfig,
) -> dict[str, Any]:
    if config.checkpoint_reserve_bytes > 0:
        return {
            "schema_version": 1,
            "source": "explicit",
            "required_free_bytes": config.checkpoint_reserve_bytes,
            "physical_parameters": _physical_parameter_count(config),
            "bytes_per_parameter": None,
            "headroom_ratio": None,
            "metadata_reserve_bytes": None,
        }
    physical_parameters = _physical_parameter_count(config)
    state_bytes = physical_parameters * _CHECKPOINT_BYTES_PER_PARAMETER
    state_with_headroom = (
        state_bytes * _CHECKPOINT_RESERVE_HEADROOM_NUMERATOR
        + _CHECKPOINT_RESERVE_HEADROOM_DENOMINATOR
        - 1
    ) // _CHECKPOINT_RESERVE_HEADROOM_DENOMINATOR
    return {
        "schema_version": 1,
        "source": "conservative_model_estimate",
        "required_free_bytes": state_with_headroom + _CHECKPOINT_METADATA_RESERVE_BYTES,
        "physical_parameters": physical_parameters,
        "bytes_per_parameter": _CHECKPOINT_BYTES_PER_PARAMETER,
        "headroom_ratio": (
            _CHECKPOINT_RESERVE_HEADROOM_NUMERATOR
            / _CHECKPOINT_RESERVE_HEADROOM_DENOMINATOR
        ),
        "metadata_reserve_bytes": _CHECKPOINT_METADATA_RESERVE_BYTES,
    }


def _checkpoint_storage_admission(
    run_directory: str | Path,
    *,
    reservation: dict[str, Any],
    policy: Any = None,
    disk_snapshot_provider: Callable[[Path], Any] | None = None,
) -> dict[str, Any]:
    from ..storage import DiskSnapshot, StorageLifecycleManager

    checkpoint_reserve_bytes = reservation.get("required_free_bytes")
    if (
        isinstance(checkpoint_reserve_bytes, bool)
        or not isinstance(checkpoint_reserve_bytes, int)
        or checkpoint_reserve_bytes <= 0
    ):
        raise ValueError("checkpoint reservation must require positive free bytes")
    manager = StorageLifecycleManager(run_directory, policy=policy)
    snapshot_provider = disk_snapshot_provider or DiskSnapshot.from_path
    purge_before = manager.purge_trash()
    disk_before = snapshot_provider(manager.root)
    if not isinstance(disk_before, DiskSnapshot):
        raise TypeError("checkpoint admission disk provider returned an invalid snapshot")
    hard_watermark_free_floor_bytes = (
        disk_before.total_bytes
        - int(disk_before.total_bytes * manager.policy.hard_fraction)
        + 1
    )
    required_free_bytes = (
        checkpoint_reserve_bytes + hard_watermark_free_floor_bytes
    )
    plan = manager.plan_cleanup(
        disk=disk_before,
        required_free_bytes=required_free_bytes,
    )
    cleanup = manager.apply_cleanup(plan, dry_run=False)
    purge_after = manager.purge_trash()
    disk_after = snapshot_provider(manager.root)
    if not isinstance(disk_after, DiskSnapshot):
        raise TypeError("checkpoint admission disk provider returned an invalid snapshot")

    reasons: list[str] = []
    if disk_after.used_fraction >= manager.policy.hard_fraction:
        reasons.append("hard storage watermark remains exceeded after cleanup")
    if disk_after.free_bytes < required_free_bytes:
        reasons.append(
            f"free bytes {disk_after.free_bytes} are below the required "
            f"checkpoint reserve {required_free_bytes}"
        )
    return {
        "schema_version": 1,
        "stage": "M1_checkpoint_storage_admission",
        "admitted": not reasons,
        "checkpoint_reserve_bytes": checkpoint_reserve_bytes,
        "hard_watermark_free_floor_bytes": hard_watermark_free_floor_bytes,
        "required_free_bytes": required_free_bytes,
        "reservation": reservation,
        "disk_before": asdict(disk_before),
        "disk_after": asdict(disk_after),
        "hard_fraction": manager.policy.hard_fraction,
        "purge_before": purge_before,
        "cleanup": cleanup.to_dict(),
        "purge_after": purge_after,
        "reasons": reasons,
    }


def _coordinated_checkpoint_storage_admission(
    context: DistributedContext,
    *,
    run_directory: str | Path,
    reservation: dict[str, Any],
) -> dict[str, Any]:
    result: list[Any] = [None]
    if context.is_primary:
        try:
            result[0] = _checkpoint_storage_admission(
                run_directory,
                reservation=reservation,
            )
        except (OSError, RuntimeError, TypeError, ValueError) as error:
            result[0] = {"error": f"{type(error).__name__}: {error}"}
    dist.broadcast_object_list(result, src=0)
    admission = result[0]
    if not isinstance(admission, dict):
        raise TypeError("checkpoint storage admission returned an invalid result")
    if "error" in admission:
        raise RuntimeError(f"checkpoint storage admission failed: {admission['error']}")
    return admission


def run_distributed_training(
    config: DistributedTrainingConfig,
    *,
    manifest_path: str | Path,
    run_directory: str | Path,
    resume_from: str | Path | None = None,
    report_path: str | Path | None = None,
    archive_root: str | Path | None = None,
    archive_namespace: str = "m1",
    preemption_file: str | Path | None = None,
    auto_resume: bool = False,
) -> dict[str, Any] | None:
    if auto_resume and resume_from is not None:
        raise ValueError("auto_resume and resume_from are mutually exclusive")
    if auto_resume and config.steps != config.total_steps:
        raise ValueError("auto_resume requires steps to equal total_steps")
    context = initialize_distributed(config)
    preemption = _PreemptionController()
    run_lock: TextIO | None = None
    corpus: MemoryMappedTokenCorpus | None = None
    cursor: DeterministicBatchCursor | None = None
    runtime_started: float | None = None
    starting_step = 0
    metrics: list[dict[str, float | int]] = []
    checkpoints: list[str] = []
    archive_reports: list[dict[str, Any]] = []
    cleanup_reports: list[dict[str, Any]] = []
    admission_reports: list[dict[str, Any]] = []
    checkpoint_events: list[dict[str, Any]] = []
    archive_events: list[dict[str, Any]] = []
    cleanup_events: list[dict[str, Any]] = []
    admission_events: list[dict[str, Any]] = []
    preemption_code = 0
    launch_steps = config.steps
    recovery: dict[str, Any] = {
        "schema_version": 1,
        "mode": "explicit_resume" if resume_from is not None else "fresh",
        "checkpoint": str(Path(resume_from).resolve()) if resume_from is not None else None,
        "checkpoint_step": 0,
    }
    try:
        run_lock = _acquire_distributed_run_lock(context, run_directory)
        preemption.install()
        torch.manual_seed(config.seed)
        if context.device.type == "cuda":
            torch.cuda.manual_seed_all(config.seed)
        corpus = MemoryMappedTokenCorpus(
            manifest_path,
            sequence_length=config.sequence_length,
            verify_checksums=context.is_primary,
        )
        _validate_manifest_model_contract(corpus, config)
        dist.barrier()
        if context.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(context.device)

        runtime_started = time.perf_counter()
        effective_resume_from = resume_from
        if auto_resume:
            recovery = _coordinated_automatic_recovery_plan(
                context,
                run_directory=run_directory,
                config=config,
                manifest_content_sha256=corpus.manifest.content_sha256,
            )
            effective_resume_from = recovery.get("checkpoint")
        model = _build_model(config, context)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config.learning_rate,
            betas=(config.adam_beta1, config.adam_beta2),
            eps=config.adam_epsilon,
            weight_decay=config.weight_decay,
        )
        scheduler = WarmupCosineScheduler(
            optimizer,
            warmup_steps=config.warmup_steps,
            total_steps=config.total_steps,
            min_lr_ratio=config.min_lr_ratio,
        )
        cursor = DeterministicBatchCursor(
            corpus,
            DistributedBatchConfig(
                sequence_length=config.sequence_length,
                micro_batch_size=config.micro_batch_size,
                gradient_accumulation_steps=config.gradient_accumulation_steps,
                world_size=context.world_size,
                rank=context.rank,
                seed=config.seed,
            ),
        )
        if effective_resume_from is not None:
            from .checkpoint import load_distributed_checkpoint

            restored_step = load_distributed_checkpoint(
                effective_resume_from,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                cursor=cursor,
                config=config,
                context=context,
            )
            recovery["checkpoint_step"] = restored_step
        else:
            torch.manual_seed(config.seed + context.rank)
        if auto_resume:
            launch_steps = config.total_steps - cursor.global_step
            if launch_steps <= 0:
                raise ValueError("automatic-resume checkpoint already reached total_steps")
        if cursor.global_step + launch_steps > config.total_steps:
            raise ValueError("requested distributed steps exceed total_steps")
        starting_step = cursor.global_step
        setup_elapsed_seconds = _maximum_elapsed(context, runtime_started)
        _publish_runtime_progress(
            context,
            report_path,
            _runtime_progress_report(
                config,
                context,
                corpus,
                cursor,
                status="running",
                starting_step=starting_step,
                metrics=metrics,
                checkpoints=checkpoints,
                archive_reports=archive_reports,
                cleanup_reports=cleanup_reports,
                admission_reports=admission_reports,
                elapsed_seconds=_elapsed_since(runtime_started),
                requested_steps=launch_steps,
                recovery=recovery,
            ),
        )
        for _ in range(launch_steps):
            metrics.append(
                _distributed_train_step(
                    model,
                    optimizer,
                    scheduler,
                    cursor,
                    config=config,
                    context=context,
                )
            )
            preemption_code = _coordinated_preemption_request(
                context,
                local_signal_number=preemption.signal_number,
                preemption_file=preemption_file,
            )
            should_checkpoint = (
                preemption_code != 0
                or cursor.global_step % config.checkpoint_every_steps == 0
                or len(metrics) == launch_steps
            )
            if should_checkpoint:
                from .checkpoint import save_distributed_checkpoint

                admission_started = time.perf_counter()
                admission = _coordinated_checkpoint_storage_admission(
                    context,
                    run_directory=run_directory,
                    reservation=_checkpoint_storage_reservation(config),
                )
                admission_reports.append(admission)
                admission_events.append(
                    {
                        "step": cursor.global_step,
                        "seconds": _maximum_elapsed(context, admission_started),
                        "required_free_bytes": admission["required_free_bytes"],
                        "admitted": admission["admitted"],
                    }
                )
                if admission["admitted"] is not True:
                    raise CheckpointStorageAdmissionError(
                        "checkpoint storage admission rejected the write: "
                        + "; ".join(str(reason) for reason in admission["reasons"])
                    )
                checkpoint_started = time.perf_counter()
                checkpoint = save_distributed_checkpoint(
                    run_directory,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    cursor=cursor,
                    config=config,
                    context=context,
                )
                checkpoint_seconds = _maximum_elapsed(context, checkpoint_started)
                checkpoints.append(str(checkpoint))
                checkpoint_events.append(
                    {
                        "step": cursor.global_step,
                        "seconds": checkpoint_seconds,
                        "checkpoint_group": checkpoint.name,
                    }
                )
                if archive_root is not None:
                    archive_started = time.perf_counter()
                    archive_report = _archive_checkpoint(
                        context,
                        run_directory=Path(run_directory),
                        archive_root=Path(archive_root),
                        archive_namespace=archive_namespace,
                        checkpoint_group=checkpoint.name,
                    )
                    archive_seconds = _maximum_elapsed(context, archive_started)
                    archive_events.append(
                        {
                            "step": cursor.global_step,
                            "seconds": archive_seconds,
                            "checkpoint_group": checkpoint.name,
                        }
                    )
                    if archive_report is not None:
                        archive_reports.append(archive_report)
            should_collect = cursor.global_step % config.storage_gc_every_steps == 0
            pause_required = False
            cleanup_started = time.perf_counter()
            if should_collect and context.is_primary:
                from ..storage import DiskSnapshot, StorageLifecycleManager

                manager = StorageLifecycleManager(run_directory)
                purge = manager.purge_trash()
                plan = manager.plan_cleanup(disk=DiskSnapshot.from_path(run_directory))
                cleanup = manager.apply_cleanup(plan, dry_run=False)
                cleanup_reports.append(
                    {"purge": purge, "cleanup": cleanup.to_dict()}
                )
                pause_required = plan.pause_required_after_plan
            pause = torch.tensor(
                [1 if pause_required else 0],
                dtype=torch.int32,
                device=context.device,
            )
            dist.broadcast(pause, src=0)
            if should_collect:
                cleanup_events.append(
                    {
                        "step": cursor.global_step,
                        "seconds": _maximum_elapsed(context, cleanup_started),
                        "pause_required": int(pause.item()) != 0,
                    }
                )
            if int(pause.item()) != 0:
                raise RuntimeError("storage hard watermark remains exceeded after cleanup plan")
            if preemption_code != 0:
                report = _training_report(
                    config,
                    context,
                    corpus,
                    metrics=metrics,
                    checkpoints=checkpoints,
                    archive_reports=archive_reports,
                    cleanup_reports=cleanup_reports,
                    admission_reports=admission_reports,
                    checkpoint_events=checkpoint_events,
                    archive_events=archive_events,
                    cleanup_events=cleanup_events,
                    admission_events=admission_events,
                    setup_elapsed_seconds=setup_elapsed_seconds,
                    runtime_elapsed_seconds=_maximum_elapsed(context, runtime_started),
                    recovery=recovery,
                )
                report["status"] = "preempted_runtime_smoke"
                report["preemption"] = _preemption_status(
                    preemption_code,
                    checkpoints=checkpoints,
                )
                _publish_runtime_progress(context, report_path, report)
                return report if context.is_primary else None
            _publish_runtime_progress(
                context,
                report_path,
                _runtime_progress_report(
                    config,
                    context,
                    corpus,
                    cursor,
                    status="running",
                    starting_step=starting_step,
                    metrics=metrics,
                    checkpoints=checkpoints,
                    archive_reports=archive_reports,
                    cleanup_reports=cleanup_reports,
                    admission_reports=admission_reports,
                    elapsed_seconds=_elapsed_since(runtime_started),
                    requested_steps=launch_steps,
                    recovery=recovery,
                ),
            )
        report = _training_report(
            config,
            context,
            corpus,
            metrics,
            checkpoints=checkpoints,
            archive_reports=archive_reports,
            cleanup_reports=cleanup_reports,
            admission_reports=admission_reports,
            checkpoint_events=checkpoint_events,
            archive_events=archive_events,
            cleanup_events=cleanup_events,
            admission_events=admission_events,
            setup_elapsed_seconds=setup_elapsed_seconds,
            runtime_elapsed_seconds=_maximum_elapsed(context, runtime_started),
            recovery=recovery,
        )
        _publish_runtime_progress(context, report_path, report)
        return report if context.is_primary else None
    except Exception as error:
        if context.is_primary and report_path is not None and run_lock is not None:
            try:
                _atomic_write_json(
                    Path(report_path),
                    _runtime_progress_report(
                        config,
                        context,
                        corpus,
                        cursor,
                        status=(
                            "storage_pause_required_runtime_smoke"
                            if isinstance(error, CheckpointStorageAdmissionError)
                            else "failed_runtime_smoke"
                        ),
                        starting_step=starting_step,
                        metrics=metrics,
                        checkpoints=checkpoints,
                        archive_reports=archive_reports,
                        cleanup_reports=cleanup_reports,
                        admission_reports=admission_reports,
                        elapsed_seconds=(
                            _elapsed_since(runtime_started)
                            if runtime_started is not None
                            else 0.0
                        ),
                        error=error,
                        preemption_code=preemption_code,
                        requested_steps=launch_steps,
                        recovery=recovery,
                    ),
                )
            except (OSError, TypeError, ValueError):
                pass
        raise
    finally:
        preemption.restore()
        if run_lock is not None:
            fcntl.flock(run_lock.fileno(), fcntl.LOCK_UN)
            run_lock.close()
        if corpus is not None:
            corpus.close()
        if dist.is_initialized():
            dist.destroy_process_group()


def _runtime_progress_report(
    config: DistributedTrainingConfig,
    context: DistributedContext,
    corpus: MemoryMappedTokenCorpus | None,
    cursor: DeterministicBatchCursor | None,
    *,
    status: str,
    starting_step: int,
    metrics: list[dict[str, float | int]],
    checkpoints: list[str],
    archive_reports: list[dict[str, Any]],
    cleanup_reports: list[dict[str, Any]],
    admission_reports: list[dict[str, Any]],
    elapsed_seconds: float,
    error: Exception | None = None,
    preemption_code: int = 0,
    requested_steps: int | None = None,
    recovery: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a bounded heartbeat that can be replaced atomically throughout a run."""
    manifest = corpus.manifest if corpus is not None else None
    return {
        "schema_version": 1,
        "stage": "M1_350m_distributed_smoke",
        "status": status,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "runtime_executed": True,
        "config": config.to_dict(),
        "distributed": {
            **asdict(context),
            "device": str(context.device),
            "multi_process_evidence": context.world_size > 1,
        },
        "data": {
            "manifest": str(corpus.manifest_path) if corpus is not None else None,
            "manifest_content_sha256": manifest.content_sha256 if manifest is not None else None,
            "sample_count": corpus.sample_count if corpus is not None else None,
        },
        "progress": {
            "starting_step": starting_step,
            "current_global_step": cursor.global_step if cursor is not None else None,
            "requested_steps": config.steps if requested_steps is None else requested_steps,
            "completed_steps_this_launch": len(metrics),
            "elapsed_seconds": elapsed_seconds,
            "last_step": metrics[-1] if metrics else None,
            "latest_checkpoint": checkpoints[-1] if checkpoints else None,
            "checkpoint_count": len(checkpoints),
            "archive_count": len(archive_reports),
            "storage_cleanup_count": len(cleanup_reports),
            "checkpoint_admission_count": len(admission_reports),
        },
        "preemption": _preemption_status(preemption_code, checkpoints=checkpoints),
        "recovery": recovery or {"schema_version": 1, "mode": "fresh"},
        "safety": dict(TRAINING_SAFETY_CONTRACT),
        "failure": (
            None
            if error is None
            else {"type": type(error).__name__, "message": str(error)}
        ),
    }


def _publish_runtime_progress(
    context: DistributedContext,
    report_path: str | Path | None,
    payload: dict[str, Any],
) -> None:
    """Publish on rank zero and make report-write failure consistent across ranks."""
    if report_path is None:
        return
    write_error: Exception | None = None
    if context.is_primary:
        try:
            _atomic_write_json(Path(report_path), payload)
        except (OSError, TypeError, ValueError) as error:
            write_error = error
    succeeded = torch.tensor(
        [0 if write_error is not None else 1],
        dtype=torch.int32,
        device=context.device,
    )
    dist.broadcast(succeeded, src=0)
    if int(succeeded.item()) == 0:
        if write_error is not None:
            raise RuntimeError("runtime progress report publish failed") from write_error
        raise RuntimeError("runtime progress report publish failed on the primary rank")


def _elapsed_since(started: float) -> float:
    return max(0.0, time.perf_counter() - started)


def _preemption_trigger(code: int) -> str | None:
    if code == 0:
        return None
    if code == 1:
        return "request_file"
    try:
        return signal.Signals(code).name
    except ValueError:
        return f"signal_{code}"


def _preemption_status(code: int, *, checkpoints: list[str]) -> dict[str, Any]:
    return {
        "requested": code != 0,
        "trigger": _preemption_trigger(code),
        "checkpoint_published": code != 0 and bool(checkpoints),
        "resume_required": code != 0,
    }


def _build_model(
    config: DistributedTrainingConfig,
    context: DistributedContext,
) -> nn.Module:
    model_config = config.model_config()
    model: nn.Module = (
        TepidH1CausalLM(model_config, delta_backend=config.delta_backend)
        if config.architecture == "hybrid"
        else TransformerBaselineCausalLM(
            TransformerBaselineConfig.active_parameter_matched(model_config)
        )
    )
    if config.strategy == "ddp":
        model.to(context.device)
        return DistributedDataParallel(
            model,
            device_ids=[context.local_rank] if context.device.type == "cuda" else None,
            output_device=context.local_rank if context.device.type == "cuda" else None,
            find_unused_parameters=config.architecture == "hybrid",
        )

    from torch.distributed.fsdp import (
        BackwardPrefetch,
        FullyShardedDataParallel,
        MixedPrecision,
        ShardingStrategy,
    )
    from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy

    dtype = torch.bfloat16 if config.dtype == "bfloat16" else torch.float32
    wrap_policy = partial(
        transformer_auto_wrap_policy,
        transformer_layer_cls={TepidH1Block, TransformerBaselineBlock},
    )
    return FullyShardedDataParallel(
        model,
        auto_wrap_policy=wrap_policy,
        sharding_strategy=ShardingStrategy.FULL_SHARD,
        backward_prefetch=BackwardPrefetch.BACKWARD_PRE,
        mixed_precision=MixedPrecision(
            param_dtype=dtype,
            reduce_dtype=dtype,
            buffer_dtype=dtype,
        ),
        device_id=context.device,
        sync_module_states=True,
        limit_all_gathers=True,
        use_orig_params=True,
    )


def _distributed_train_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: WarmupCosineScheduler,
    cursor: DeterministicBatchCursor,
    *,
    config: DistributedTrainingConfig,
    context: DistributedContext,
) -> dict[str, float | int]:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    local_loss_sum = 0.0
    local_tokens = 0
    started = time.perf_counter()
    batches = cursor.batches_for_step()
    for accumulation_index, batch_array in enumerate(batches):
        synchronize = accumulation_index == len(batches) - 1
        if synchronize:
            sync_context = nullcontext()
        else:
            no_sync = getattr(model, "no_sync", None)
            if not callable(no_sync):
                raise RuntimeError("distributed wrapper does not provide no_sync")
            sync_context = no_sync()
        input_ids = torch.from_numpy(batch_array).to(device=context.device, dtype=torch.long)
        autocast = torch.autocast(
            device_type=context.device.type,
            dtype=torch.bfloat16,
            enabled=config.dtype == "bfloat16",
        )
        with sync_context, autocast:
            output = model(input_ids, labels=input_ids)
            local_loss_is_finite = output.loss is not None and bool(
                torch.isfinite(output.loss).item()
            )
            if not _all_ranks_true(context, local_loss_is_finite):
                optimizer.zero_grad(set_to_none=True)
                raise RuntimeError("distributed training loss is NaN, Inf or missing")
            if output.loss is None:
                raise RuntimeError("distributed training loss is missing after finite-rank vote")
            loss = output.loss / config.gradient_accumulation_steps
        loss.backward()
        batch_tokens = input_ids.shape[0] * (input_ids.shape[1] - 1)
        local_loss_sum += float(output.loss.detach()) * batch_tokens
        local_tokens += batch_tokens

    gradient_norm = _clip_gradient_norm(model, config.max_gradient_norm)
    local_gradient_is_finite = bool(torch.isfinite(gradient_norm).item())
    if not _all_ranks_true(context, local_gradient_is_finite):
        optimizer.zero_grad(set_to_none=True)
        raise RuntimeError("distributed gradient norm is NaN or Inf")
    optimizer.step()
    scheduler.step()
    if context.device.type == "cuda":
        torch.cuda.synchronize(context.device)
    elapsed = time.perf_counter() - started

    totals = torch.tensor(
        [local_loss_sum, float(local_tokens), elapsed],
        dtype=torch.float64,
        device=context.device,
    )
    dist.all_reduce(totals[:2], op=dist.ReduceOp.SUM)
    dist.all_reduce(totals[2:], op=dist.ReduceOp.MAX)
    global_loss_sum, global_tokens, maximum_elapsed = (float(value) for value in totals.tolist())
    cursor.advance()
    return {
        "step": cursor.global_step,
        "loss": global_loss_sum / global_tokens,
        "gradient_norm": float(gradient_norm.detach()),
        "trained_tokens": int(global_tokens),
        "tokens_per_second": global_tokens / maximum_elapsed,
        "learning_rate": float(optimizer.param_groups[0]["lr"]),
        "step_seconds": maximum_elapsed,
    }


def _clip_gradient_norm(model: nn.Module, maximum: float) -> Tensor:
    clip_method = getattr(model, "clip_grad_norm_", None)
    if callable(clip_method):
        return clip_method(maximum)
    return torch.nn.utils.clip_grad_norm_(model.parameters(), maximum)


def _all_ranks_true(context: DistributedContext, local_value: bool) -> bool:
    status = torch.tensor(
        [1 if local_value else 0],
        dtype=torch.int32,
        device=context.device,
    )
    dist.all_reduce(status, op=dist.ReduceOp.MIN)
    return int(status.item()) == 1


def _coordinated_preemption_request(
    context: DistributedContext,
    *,
    local_signal_number: int,
    preemption_file: str | Path | None,
) -> int:
    request_code = local_signal_number
    file_check_failed = 0
    if context.is_primary and preemption_file is not None:
        try:
            if Path(preemption_file).exists():
                request_code = max(request_code, 1)
        except OSError:
            file_check_failed = 1
    status = torch.tensor(
        [request_code, file_check_failed],
        dtype=torch.int32,
        device=context.device,
    )
    dist.all_reduce(status, op=dist.ReduceOp.MAX)
    coordinated_code, coordinated_file_error = (int(value) for value in status.tolist())
    if coordinated_file_error != 0:
        raise RuntimeError("preemption request file could not be checked on rank zero")
    return coordinated_code


def _validate_manifest_model_contract(
    corpus: MemoryMappedTokenCorpus,
    config: DistributedTrainingConfig,
) -> None:
    model = config.model_config()
    if corpus.manifest.vocab_size != model.vocab_size:
        raise ValueError("token manifest vocabulary does not match the model")
    if not 0 <= corpus.manifest.eos_token_id < model.vocab_size:
        raise ValueError("token manifest EOS token is outside the model vocabulary")


def _archive_checkpoint(
    context: DistributedContext,
    *,
    run_directory: Path,
    archive_root: Path,
    archive_namespace: str,
    checkpoint_group: str,
) -> dict[str, Any] | None:
    archive_report: dict[str, Any] | None = None
    archive_error: Exception | None = None
    if context.is_primary:
        try:
            from ..storage import FilesystemCheckpointArchive, StorageLifecycleManager

            manager = StorageLifecycleManager(run_directory)
            archive = FilesystemCheckpointArchive(
                archive_root,
                namespace=archive_namespace,
            )
            receipt = archive.archive_checkpoint_group(manager, checkpoint_group)
            archive_report = receipt.to_dict()
        except (KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
            archive_error = error
    status = torch.tensor(
        [0 if archive_error is not None else 1],
        dtype=torch.int32,
        device=context.device,
    )
    dist.broadcast(status, src=0)
    if int(status.item()) == 0:
        if archive_error is not None:
            raise RuntimeError("checkpoint archival failed") from archive_error
        raise RuntimeError("checkpoint archival failed on the primary rank")
    return archive_report


def _maximum_elapsed(context: DistributedContext, started: float) -> float:
    if context.device.type == "cuda":
        torch.cuda.synchronize(context.device)
    elapsed = torch.tensor(
        [time.perf_counter() - started],
        dtype=torch.float64,
        device=context.device,
    )
    dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
    return float(elapsed.item())


def _training_report(
    config: DistributedTrainingConfig,
    context: DistributedContext,
    corpus: MemoryMappedTokenCorpus,
    metrics: list[dict[str, float | int]],
    *,
    checkpoints: list[str],
    archive_reports: list[dict[str, Any]],
    cleanup_reports: list[dict[str, Any]],
    admission_reports: list[dict[str, Any]],
    checkpoint_events: list[dict[str, Any]],
    archive_events: list[dict[str, Any]],
    cleanup_events: list[dict[str, Any]],
    admission_events: list[dict[str, Any]],
    setup_elapsed_seconds: float,
    runtime_elapsed_seconds: float,
    recovery: dict[str, Any],
) -> dict[str, Any]:
    environment = _distributed_environment(config, context)
    telemetry = _training_telemetry(
        config,
        metrics,
        environment=environment,
        checkpoint_events=checkpoint_events,
        archive_events=archive_events,
        cleanup_events=cleanup_events,
        admission_events=admission_events,
        setup_elapsed_seconds=setup_elapsed_seconds,
        runtime_elapsed_seconds=runtime_elapsed_seconds,
    )
    return {
        "schema_version": 1,
        "stage": "M1_350m_distributed_smoke",
        "status": "completed_runtime_smoke",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "config": config.to_dict(),
        "distributed": {
            **asdict(context),
            "device": str(context.device),
            "multi_process_evidence": context.world_size > 1,
        },
        "environment": environment,
        "data": {
            "manifest": str(corpus.manifest_path),
            "manifest_content_sha256": corpus.manifest.content_sha256,
            "sample_count": corpus.sample_count,
        },
        "steps": metrics,
        "checkpoints": checkpoints,
        "checkpoint_archives": archive_reports,
        "checkpoint_admission": admission_reports,
        "storage_cleanup": cleanup_reports,
        "safety": dict(TRAINING_SAFETY_CONTRACT),
        "recovery": recovery,
        "events": {
            "checkpoints": checkpoint_events,
            "archives": archive_events,
            "checkpoint_admission": admission_events,
            "storage_cleanup": cleanup_events,
        },
        "telemetry": telemetry,
        "limitations": [
            "A smoke run does not establish useful learning or target-hardware qualification.",
            (
                "The global attention path remains limited by the reference backend."
                if config.architecture == "hybrid"
                else "The dense baseline is a control architecture, not the Tepid-H1 candidate."
            ),
        ],
    }


def _distributed_environment(
    config: DistributedTrainingConfig,
    context: DistributedContext,
) -> dict[str, Any]:
    local = _local_rank_environment(context)
    gathered: list[Any] = [None] * context.world_size
    dist.all_gather_object(gathered, local)
    ranks = [item for item in gathered if isinstance(item, dict)]
    if len(ranks) != context.world_size:
        raise RuntimeError("failed to gather every rank environment")
    ranks.sort(key=lambda item: int(item["rank"]))
    hostnames = sorted({str(item["hostname"]) for item in ranks})
    ranks_per_node = {
        hostname: sum(item["hostname"] == hostname for item in ranks)
        for hostname in hostnames
    }
    accelerator_signatures = {
        (
            item.get("device_name"),
            tuple(item.get("device_capability", [])),
            item.get("total_device_memory_bytes"),
        )
        for item in ranks
        if item.get("device_type") == "cuda"
    }
    signature_basis = {
        "world_size": context.world_size,
        "backend": context.backend,
        "hostnames": hostnames,
        "ranks": [
            {
                key: item.get(key)
                for key in (
                    "rank",
                    "hostname",
                    "device_type",
                    "device_name",
                    "device_capability",
                    "total_device_memory_bytes",
                    "device_uuid",
                    "torch",
                    "cuda_runtime",
                    "cudnn_version",
                )
            }
            for item in ranks
        ],
    }
    cuda_rank_count = sum(item.get("device_type") == "cuda" for item in ranks)
    target_hardware_evidence = (
        context.backend == "nccl"
        and cuda_rank_count == context.world_size
        and context.world_size >= 2
        and config.qualification_id is not None
        and config.code_revision is not None
        and config.peak_flops_per_device is not None
    )
    return {
        "qualification_id": config.qualification_id,
        "code_revision": config.code_revision,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": str(torch.__version__),
        "cuda_runtime": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "topology": {
            "world_size": context.world_size,
            "rank_count": len(ranks),
            "node_count": len(hostnames),
            "hostnames": hostnames,
            "ranks_per_node": ranks_per_node,
            "cuda_rank_count": cuda_rank_count,
            "homogeneous_accelerators": len(accelerator_signatures) == 1,
        },
        "ranks": ranks,
        "hardware_signature_sha256": _canonical_sha256(signature_basis),
        "target_hardware_evidence": target_hardware_evidence,
    }


def _local_rank_environment(context: DistributedContext) -> dict[str, Any]:
    report: dict[str, Any] = {
        "rank": context.rank,
        "local_rank": context.local_rank,
        "hostname": socket.gethostname(),
        "backend": context.backend,
        "device": str(context.device),
        "device_type": context.device.type,
        "torch": str(torch.__version__),
        "cuda_runtime": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "current_memory_allocated_bytes": 0,
        "current_memory_reserved_bytes": 0,
        "peak_memory_allocated_bytes": 0,
        "peak_memory_reserved_bytes": 0,
    }
    if context.device.type == "cuda":
        properties = torch.cuda.get_device_properties(context.device)
        report.update(
            {
                "device_name": properties.name,
                "device_capability": [properties.major, properties.minor],
                "total_device_memory_bytes": properties.total_memory,
                "device_uuid": str(getattr(properties, "uuid", "")) or None,
                "current_memory_allocated_bytes": torch.cuda.memory_allocated(context.device),
                "current_memory_reserved_bytes": torch.cuda.memory_reserved(context.device),
                "peak_memory_allocated_bytes": torch.cuda.max_memory_allocated(context.device),
                "peak_memory_reserved_bytes": torch.cuda.max_memory_reserved(context.device),
            }
        )
    else:
        report.update(
            {
                "device_name": platform.processor() or "cpu",
                "device_capability": None,
                "total_device_memory_bytes": None,
                "device_uuid": None,
            }
        )
    return report


def _training_telemetry(
    config: DistributedTrainingConfig,
    metrics: list[dict[str, float | int]],
    *,
    environment: dict[str, Any],
    checkpoint_events: list[dict[str, Any]],
    archive_events: list[dict[str, Any]],
    cleanup_events: list[dict[str, Any]],
    admission_events: list[dict[str, Any]],
    setup_elapsed_seconds: float,
    runtime_elapsed_seconds: float,
) -> dict[str, Any]:
    throughputs = [float(item["tokens_per_second"]) for item in metrics]
    step_seconds = [float(item["step_seconds"]) for item in metrics]
    total_tokens = sum(int(item["trained_tokens"]) for item in metrics)
    steady_throughput = statistics.median(throughputs[-20:])
    active_parameters = _active_parameter_count(config)
    achieved_flops = 6.0 * active_parameters * steady_throughput
    cluster_peak_flops = (
        None
        if config.peak_flops_per_device is None
        else float(config.peak_flops_per_device) * int(environment["topology"]["world_size"])
    )
    mfu = None if cluster_peak_flops is None else achieved_flops / cluster_peak_flops
    ranks = environment["ranks"]
    peak_allocated = max(int(item["peak_memory_allocated_bytes"]) for item in ranks)
    peak_reserved = max(int(item["peak_memory_reserved_bytes"]) for item in ranks)
    memory_fractions = [
        float(item["peak_memory_reserved_bytes"]) / float(item["total_device_memory_bytes"])
        for item in ranks
        if isinstance(item.get("total_device_memory_bytes"), int)
        and item["total_device_memory_bytes"] > 0
    ]
    checkpoint_seconds = sum(float(item["seconds"]) for item in checkpoint_events)
    archive_seconds = sum(float(item["seconds"]) for item in archive_events)
    cleanup_seconds = sum(float(item["seconds"]) for item in cleanup_events)
    admission_seconds = sum(float(item["seconds"]) for item in admission_events)
    return {
        "step_count": len(metrics),
        "total_trained_tokens": total_tokens,
        "setup_seconds": setup_elapsed_seconds,
        "runtime_elapsed_seconds": runtime_elapsed_seconds,
        "training_step_seconds": sum(step_seconds),
        "step_seconds_p50": statistics.median(step_seconds),
        "step_seconds_p95": _percentile(step_seconds, 0.95),
        "steady_state_tokens_per_second": steady_throughput,
        "effective_tokens_per_second": total_tokens / runtime_elapsed_seconds,
        "checkpoint_seconds": checkpoint_seconds,
        "archive_seconds": archive_seconds,
        "checkpoint_admission_seconds": admission_seconds,
        "storage_cleanup_seconds": cleanup_seconds,
        "checkpoint_count": len(checkpoint_events),
        "archive_count": len(archive_events),
        "checkpoint_admission_count": len(admission_events),
        "storage_cleanup_count": len(cleanup_events),
        "storage_overhead_fraction": (
            checkpoint_seconds + archive_seconds + admission_seconds + cleanup_seconds
        )
        / runtime_elapsed_seconds,
        "peak_memory_allocated_bytes_per_rank_max": peak_allocated,
        "peak_memory_reserved_bytes_per_rank_max": peak_reserved,
        "peak_reserved_device_memory_fraction_max": (
            max(memory_fractions) if memory_fractions else None
        ),
        "active_parameters": active_parameters,
        "training_flops_proxy_basis": "6 * active_parameters * steady_state_tokens_per_second",
        "achieved_flops_per_second_proxy": achieved_flops,
        "declared_peak_flops_per_device": config.peak_flops_per_device,
        "cluster_peak_flops": cluster_peak_flops,
        "model_flops_utilization_proxy": mfu,
        "limitations": [
            "The FLOPS and MFU values are planning proxies, not profiler-derived operation counts.",
            "Effective throughput includes model setup, checkpoint, archive and storage-GC time.",
        ],
    }


def _active_parameter_count(config: DistributedTrainingConfig) -> int:
    model_config = config.model_config()
    if config.architecture == "hybrid":
        return int(hybrid_parameter_estimate(model_config)["active_parameters"])
    baseline_config = TransformerBaselineConfig.active_parameter_matched(model_config)
    return int(baseline_parameter_estimate(baseline_config)["physical_parameters"])


def _physical_parameter_count(config: DistributedTrainingConfig) -> int:
    model_config = config.model_config()
    if config.architecture == "hybrid":
        return int(hybrid_parameter_estimate(model_config)["physical_parameters"])
    baseline_config = TransformerBaselineConfig.active_parameter_matched(model_config)
    return int(baseline_parameter_estimate(baseline_config)["physical_parameters"])


def _percentile(values: list[float], probability: float) -> float:
    if not values:
        raise ValueError("percentile values must not be empty")
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * probability)))
    return ordered[index]


def _canonical_sha256(payload: dict[str, Any]) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".partial",
        dir=path.parent,
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, sort_keys=True, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    except BaseException:
        Path(temporary_name).unlink(missing_ok=True)
        raise
