"""Distributed Checkpoint bundles with governed trainer and data state."""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch import nn
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict

from ..data.decontamination import file_sha256
from ..data.token_shards import DeterministicBatchCursor
from ..storage import StorageLifecycleManager
from ..training import WarmupCosineScheduler
from .config import DistributedTrainingConfig
from .runtime import DistributedContext

_COMPLETE_CHECKPOINT_PATTERN = re.compile(r"^step-(\d{8})$")
_PARTIAL_CHECKPOINT_PATTERN = re.compile(r"^\.step-(\d{8})\.partial$")


def save_distributed_checkpoint(
    run_directory: str | Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: WarmupCosineScheduler,
    cursor: DeterministicBatchCursor,
    config: DistributedTrainingConfig,
    context: DistributedContext,
) -> Path:
    """Save a DCP bundle and atomically publish it after every rank succeeds."""
    step = cursor.global_step
    if scheduler.completed_steps != step:
        raise ValueError("scheduler and data cursor steps must match before checkpointing")
    run_directory = Path(run_directory).resolve()
    checkpoints = run_directory / "checkpoints"
    partial = checkpoints / f".step-{step:08d}.partial"
    destination = checkpoints / f"step-{step:08d}"
    if context.is_primary:
        run_directory.mkdir(parents=True, exist_ok=True)
        checkpoints.mkdir(parents=True, exist_ok=True)
        if partial.exists() or destination.exists():
            raise FileExistsError(f"checkpoint step already exists: {step}")
        partial.mkdir()
    dist.barrier()

    model_state, optimizer_state = get_state_dict(model, optimizer)
    dcp.save(
        {"model": model_state, "optimizer": optimizer_state},
        checkpoint_id=partial,
    )
    _atomic_torch_save(
        partial / f"rng-rank-{context.rank:05d}.pt",
        {
            "cpu": torch.get_rng_state(),
            "device": (
                torch.cuda.get_rng_state(context.device)
                if context.device.type == "cuda"
                else torch.empty(0, dtype=torch.uint8)
            ),
        },
    )
    _atomic_write_json(
        partial / f"rank-state-{context.rank:05d}.json",
        {
            "schema_version": 1,
            "rank": context.rank,
            "world_size": context.world_size,
            "cursor": cursor.state_dict(),
        },
    )
    dist.barrier()

    if context.is_primary:
        _atomic_write_json(
            partial / "trainer-state.json",
            {
                "schema_version": 1,
                "step": step,
                "world_size": context.world_size,
                "training_contract": config.resume_contract(),
                "scheduler": scheduler.state_dict(),
                "manifest_content_sha256": cursor.corpus.manifest.content_sha256,
            },
        )
        files = _bundle_files(partial)
        _atomic_write_json(
            partial / "bundle-manifest.json",
            {
                "schema_version": 1,
                "step": step,
                "world_size": context.world_size,
                "files": files,
            },
        )
        os.replace(partial, destination)
        _register_checkpoint_bundle(run_directory, destination, step=step)
    dist.barrier()
    return destination


def load_distributed_checkpoint(
    checkpoint_directory: str | Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: WarmupCosineScheduler,
    cursor: DeterministicBatchCursor,
    config: DistributedTrainingConfig,
    context: DistributedContext,
) -> int:
    """Verify and restore a complete DCP bundle for the exact launch topology."""
    checkpoint_directory = Path(checkpoint_directory).resolve(strict=True)
    trainer_state = _verify_bundle(checkpoint_directory)
    if trainer_state.get("training_contract") != config.resume_contract():
        raise ValueError("checkpoint distributed training contract does not match")
    if trainer_state.get("world_size") != context.world_size:
        raise ValueError("checkpoint world_size does not match the current launch")
    if trainer_state.get("manifest_content_sha256") != cursor.corpus.manifest.content_sha256:
        raise ValueError("checkpoint token manifest digest does not match")

    rank_state_path = checkpoint_directory / f"rank-state-{context.rank:05d}.json"
    rank_state = _read_json(rank_state_path)
    if rank_state.get("rank") != context.rank or rank_state.get("world_size") != context.world_size:
        raise ValueError("checkpoint rank state does not match the current process")

    model_state, optimizer_state = get_state_dict(model, optimizer)
    state: dict[str, Any] = {"model": model_state, "optimizer": optimizer_state}
    dcp.load(state, checkpoint_id=checkpoint_directory)
    set_state_dict(
        model,
        optimizer,
        model_state_dict=state["model"],
        optim_state_dict=state["optimizer"],
    )
    scheduler.load_state_dict(trainer_state["scheduler"])
    cursor.load_state_dict(rank_state["cursor"])
    rng = torch.load(
        checkpoint_directory / f"rng-rank-{context.rank:05d}.pt",
        map_location="cpu",
        weights_only=True,
    )
    torch.set_rng_state(rng["cpu"])
    if context.device.type == "cuda":
        torch.cuda.set_rng_state(rng["device"], context.device)
    step = trainer_state.get("step")
    if not isinstance(step, int) or step != scheduler.completed_steps or step != cursor.global_step:
        raise ValueError("checkpoint step does not match scheduler and cursor state")
    dist.barrier()
    return step


def prepare_automatic_recovery(
    run_directory: str | Path,
    *,
    config: DistributedTrainingConfig,
    world_size: int,
    manifest_content_sha256: str,
) -> dict[str, Any]:
    """Govern abandoned writes and select the newest verified compatible checkpoint."""
    run_directory = Path(run_directory).resolve(strict=True)
    manager = StorageLifecycleManager(run_directory)
    partials = _govern_abandoned_checkpoint_partials(run_directory, manager)
    checkpoints = run_directory / "checkpoints"
    candidates = _checkpoint_candidates(checkpoints)
    rejected: list[dict[str, str]] = []
    selected: Path | None = None
    selected_step = 0
    for step, candidate in candidates:
        try:
            if candidate.is_symlink() or not candidate.is_dir():
                raise ValueError("checkpoint candidate must be a non-symlink directory")
            trainer_state = _verify_bundle(candidate)
            if trainer_state.get("step") != step:
                raise ValueError("checkpoint directory and trainer steps do not match")
        except (OSError, RuntimeError, TypeError, ValueError) as error:
            rejected.append(
                {
                    "checkpoint": candidate.name,
                    "error": f"{type(error).__name__}: {error}",
                }
            )
            continue
        if trainer_state.get("training_contract") != config.resume_contract():
            raise ValueError("checkpoint distributed training contract does not match")
        if trainer_state.get("world_size") != world_size:
            raise ValueError("checkpoint world_size does not match the current launch")
        if trainer_state.get("manifest_content_sha256") != manifest_content_sha256:
            raise ValueError("checkpoint token manifest digest does not match")
        selected = candidate
        selected_step = step
        break
    if candidates and selected is None:
        latest_error = rejected[0]["error"] if rejected else "unknown verification failure"
        raise ValueError(
            f"no compatible automatic-resume checkpoint is available: {latest_error}"
        )
    quarantined_rejected = _quarantine_rejected_checkpoints(
        run_directory,
        checkpoints=checkpoints,
        rejected=rejected,
    )
    if quarantined_rejected:
        final_partials = _govern_abandoned_checkpoint_partials(run_directory, manager)
        partials = {
            **final_partials,
            "moved_directory_count": (
                partials["moved_directory_count"] + len(quarantined_rejected)
            ),
            "moved_directories": (
                partials["moved_directories"] + quarantined_rejected
            )[:20],
            "newly_registered_file_count": (
                partials["newly_registered_file_count"]
                + final_partials["newly_registered_file_count"]
            ),
            "quarantined_rejected_directory_count": len(quarantined_rejected),
        }
    else:
        partials["quarantined_rejected_directory_count"] = 0
    newest_step = candidates[0][0] if candidates else 0
    return {
        "schema_version": 1,
        "mode": "auto_resume" if selected is not None else "fresh",
        "checkpoint": str(selected) if selected is not None else None,
        "checkpoint_step": selected_step,
        "candidate_count": len(candidates),
        "rejected_candidate_count": len(rejected),
        "rejected_candidates": rejected[:20],
        "rollback_steps": newest_step - selected_step if selected is not None else 0,
        "abandoned_partials": partials,
    }


def _checkpoint_candidates(checkpoints: Path) -> list[tuple[int, Path]]:
    if not checkpoints.exists():
        return []
    if checkpoints.is_symlink() or not checkpoints.is_dir():
        raise ValueError("checkpoint root must be a non-symlink directory")
    candidates: list[tuple[int, Path]] = []
    for path in checkpoints.iterdir():
        match = _COMPLETE_CHECKPOINT_PATTERN.fullmatch(path.name)
        if match is not None:
            candidates.append((int(match.group(1)), path))
    return sorted(candidates, key=lambda item: item[0], reverse=True)


def _govern_abandoned_checkpoint_partials(
    run_directory: Path,
    manager: StorageLifecycleManager,
) -> dict[str, Any]:
    checkpoints = run_directory / "checkpoints"
    abandoned_root = run_directory / "abandoned-checkpoints"
    moved_directories: list[str] = []
    if checkpoints.exists():
        if checkpoints.is_symlink() or not checkpoints.is_dir():
            raise ValueError("checkpoint root must be a non-symlink directory")
        for source in sorted(checkpoints.iterdir()):
            if _PARTIAL_CHECKPOINT_PATTERN.fullmatch(source.name) is None:
                continue
            _validate_checkpoint_tree(source)
            abandoned_root.mkdir(parents=True, exist_ok=True)
            destination = _next_abandoned_destination(abandoned_root, source.name)
            os.replace(source, destination)
            moved_directories.append(destination.name)

    known_paths = {
        record.relative_path: record for record in manager.artifacts(kind="partial")
    }
    registered_files = 0
    total_files = 0
    total_bytes = 0
    if abandoned_root.exists():
        if abandoned_root.is_symlink() or not abandoned_root.is_dir():
            raise ValueError("abandoned checkpoint root must be a non-symlink directory")
        for path in sorted(abandoned_root.rglob("*")):
            if path.is_symlink():
                raise ValueError("abandoned checkpoint entries cannot be symbolic links")
            if path.is_dir():
                continue
            if not path.is_file():
                raise ValueError("abandoned checkpoint entries must be regular files")
            relative = path.relative_to(run_directory).as_posix()
            byte_count = path.stat().st_size
            total_files += 1
            total_bytes += byte_count
            existing = known_paths.get(relative)
            if existing is not None:
                if existing.byte_count != byte_count or existing.sha256 != file_sha256(path):
                    raise ValueError("registered abandoned checkpoint file has changed")
                continue
            artifact_digest = hashlib.sha256(relative.encode()).hexdigest()[:24]
            manager.register(
                f"abandoned-partial:{artifact_digest}",
                path,
                kind="partial",
                state="writing",
                created_at=path.stat().st_mtime,
            )
            registered_files += 1
    return {
        "moved_directory_count": len(moved_directories),
        "moved_directories": moved_directories[:20],
        "tracked_file_count": total_files,
        "newly_registered_file_count": registered_files,
        "tracked_bytes": total_bytes,
        "cleanup_contract": "storage_lifecycle_ttl_and_watermarks",
    }


def _quarantine_rejected_checkpoints(
    run_directory: Path,
    *,
    checkpoints: Path,
    rejected: list[dict[str, str]],
) -> list[str]:
    abandoned_root = run_directory / "abandoned-checkpoints"
    moved: list[str] = []
    for item in rejected:
        source = checkpoints / item["checkpoint"]
        if not source.exists() and not source.is_symlink():
            continue
        _validate_checkpoint_tree(source)
        abandoned_root.mkdir(parents=True, exist_ok=True)
        destination = _next_abandoned_destination(
            abandoned_root,
            f"rejected-{source.name}",
        )
        os.replace(source, destination)
        moved.append(destination.name)
    return moved


def _validate_checkpoint_tree(path: Path) -> None:
    if path.is_symlink() or not path.is_dir():
        raise ValueError("partial checkpoint must be a non-symlink directory")
    for entry in path.rglob("*"):
        if entry.is_symlink() or not (entry.is_dir() or entry.is_file()):
            raise ValueError("partial checkpoint contains an unsupported entry")


def _next_abandoned_destination(root: Path, source_name: str) -> Path:
    stem = source_name.removeprefix(".").removesuffix(".partial")
    for attempt in range(10_000):
        candidate = root / f"{stem}-attempt-{attempt:04d}"
        if not candidate.exists() and not candidate.is_symlink():
            return candidate
    raise RuntimeError("too many abandoned checkpoint attempts")


def _verify_bundle(path: Path) -> dict[str, Any]:
    manifest = _read_json(path / "bundle-manifest.json")
    if manifest.get("schema_version") != 1:
        raise ValueError("unsupported distributed checkpoint bundle schema")
    files = manifest.get("files")
    if not isinstance(files, list) or not files:
        raise ValueError("distributed checkpoint bundle has no files")
    expected_paths: set[str] = set()
    for item in files:
        if not isinstance(item, dict):
            raise TypeError("checkpoint file manifest entry must be an object")
        relative = item.get("path")
        digest = item.get("sha256")
        byte_count = item.get("byte_count")
        if not isinstance(relative, str) or not relative:
            raise ValueError("checkpoint file path is invalid")
        file_path = (path / relative).resolve(strict=True)
        try:
            file_path.relative_to(path)
        except ValueError as error:
            raise ValueError("checkpoint file escapes the bundle") from error
        if file_path.is_symlink() or not file_path.is_file():
            raise ValueError("checkpoint bundle entries must be regular files")
        if file_path.stat().st_size != byte_count or file_sha256(file_path) != digest:
            raise ValueError(f"checkpoint bundle file verification failed: {relative}")
        expected_paths.add(relative)
    actual_paths = {
        file.relative_to(path).as_posix()
        for file in path.rglob("*")
        if file.is_file() and file.name != "bundle-manifest.json"
    }
    if actual_paths != expected_paths:
        raise ValueError("checkpoint bundle contains missing or untracked files")
    trainer_state = _read_json(path / "trainer-state.json")
    if trainer_state.get("step") != manifest.get("step"):
        raise ValueError("checkpoint bundle and trainer steps do not match")
    return trainer_state


def _bundle_files(directory: Path) -> list[dict[str, Any]]:
    return [
        {
            "path": path.relative_to(directory).as_posix(),
            "sha256": file_sha256(path),
            "byte_count": path.stat().st_size,
        }
        for path in sorted(directory.rglob("*"))
        if path.is_file() and path.name != "bundle-manifest.json"
    ]


def _register_checkpoint_bundle(run_directory: Path, checkpoint: Path, *, step: int) -> None:
    manager = StorageLifecycleManager(run_directory)
    checkpoint_group = checkpoint.name
    for file in sorted(checkpoint.rglob("*")):
        if not file.is_file():
            continue
        relative = file.relative_to(checkpoint).as_posix()
        artifact_id = f"{checkpoint_group}:{relative}"
        manager.register(
            artifact_id,
            file,
            kind="checkpoint",
            recoverable=True,
            checkpoint_step=step,
            checkpoint_group=checkpoint_group,
        )


def _read_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid checkpoint JSON: {path}") from error
    if not isinstance(payload, dict):
        raise TypeError(f"checkpoint JSON must contain an object: {path}")
    return payload


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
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


def _atomic_torch_save(path: Path, payload: dict[str, Any]) -> None:
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".partial",
        dir=path.parent,
    )
    os.close(descriptor)
    try:
        torch.save(payload, temporary_name)
        os.replace(temporary_name, path)
    except BaseException:
        Path(temporary_name).unlink(missing_ok=True)
        raise
