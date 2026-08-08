"""Checkpoint management with Hugging Face Hub support."""
from __future__ import annotations

import json
import tempfile
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from ..config import TepidH1Config
from ..storage import HuggingFaceStorage, HuggingFaceStorageConfig
from .training import (
    TrainableCausalLM,
    load_checkpoint,
    save_checkpoint,
    WarmupCosineScheduler,
)


class RemoteCheckpointManager:
    """Manages checkpoints with local and remote (Hugging Face Hub) storage."""

    def __init__(
        self,
        local_dir: str | Path,
        *,
        hf_config: HuggingFaceStorageConfig | None = None,
        upload_interval: int = 100,
        max_local_keep: int = 3,
    ) -> None:
        self.local_dir = Path(local_dir)
        self.local_dir.mkdir(parents=True, exist_ok=True)
        self.upload_interval = upload_interval
        self.max_local_keep = max_local_keep
        self._hf_storage: HuggingFaceStorage | None = None
        self._last_upload_step = 0
        self._uploaded_steps: list[int] = []

        if hf_config is not None:
            self._hf_storage = HuggingFaceStorage(hf_config)
            try:
                self._hf_storage.login()
                self._hf_storage.ensure_repo()
            except Exception as e:
                print(f"Warning: Failed to initialize Hugging Face storage: {e}")
                self._hf_storage = None

    def save(
        self,
        path: str | Path,
        *,
        model: TrainableCausalLM,
        optimizer: torch.optim.Optimizer,
        scheduler: WarmupCosineScheduler | None = None,
        step: int,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Save checkpoint locally and optionally upload to HF Hub."""
        # Save locally
        local_url = save_checkpoint(
            path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            step=step,
            metadata=metadata,
        )

        result: dict[str, Any] = {
            "local_path": str(path),
            "step": step,
            "uploaded": False,
        }

        # Upload to HF Hub if configured
        if self._hf_storage is not None and step % self.upload_interval == 0:
            try:
                hf_url = self._hf_storage.save_checkpoint(
                    path,
                    step=step,
                    metadata=metadata,
                )
                result["hf_url"] = hf_url
                result["uploaded"] = hf_url is not None
                self._uploaded_steps.append(step)
            except Exception as e:
                print(f"Warning: HF upload failed: {e}")
                result["upload_error"] = str(e)

        # Cleanup old local checkpoints
        self._cleanup_local(step)

        return result

    def load(
        self,
        *,
        model: TrainableCausalLM,
        optimizer: torch.optim.Optimizer | None = None,
        scheduler: WarmupCosineScheduler | None = None,
        step: int | None = None,
    ) -> tuple[int, dict[str, Any]]:
        """Load checkpoint from local or HF Hub."""
        # Try to find latest local checkpoint
        latest_local = self._find_latest_local()

        if latest_local is not None and (step is None or step == latest_local):
            path = self.local_dir / f"checkpoint_step_{latest_local}.pt"
            state = load_checkpoint(
                path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
            )
            return state.step, state.metadata

        # Try to download from HF Hub
        if self._hf_storage is not None:
            try:
                path, metadata = self._hf_storage.load_checkpoint(step)
                # Load the checkpoint
                state = load_checkpoint(
                    path,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                )
                return state.step, metadata
            except Exception as e:
                print(f"Warning: HF download failed: {e}")

        raise FileNotFoundError("No checkpoint found")

    def _find_latest_local(self) -> int | None:
        """Find the latest checkpoint step in local directory."""
        if not self.local_dir.exists():
            return None

        steps = []
        for f in self.local_dir.glob("checkpoint_step_*.pt"):
            try:
                step = int(f.stem.split("_")[-1])
                steps.append(step)
            except ValueError:
                continue

        return max(steps) if steps else None

    def _cleanup_local(self, current_step: int) -> None:
        """Remove old local checkpoints."""
        if not self.local_dir.exists():
            return

        steps = []
        for f in self.local_dir.glob("checkpoint_step_*.pt"):
            try:
                step = int(f.stem.split("_")[-1])
                steps.append((step, f))
            except ValueError:
                continue

        # Keep only the most recent checkpoints
        steps.sort(reverse=True)
        for step, path in steps[self.max_local_keep:]:
            path.unlink(missing_ok=True)

    def get_info(self) -> dict[str, Any]:
        """Get storage information."""
        info: dict[str, Any] = {
            "local_dir": str(self.local_dir),
            "local_checkpoints": [],
            "hf_configured": self._hf_storage is not None,
        }

        if self.local_dir.exists():
            for f in sorted(self.local_dir.glob("checkpoint_step_*.pt")):
                try:
                    step = int(f.stem.split("_")[-1])
                    info["local_checkpoints"].append({
                        "step": step,
                        "size_mb": f.stat().st_size / (1024 * 1024),
                        "path": str(f),
                    })
                except ValueError:
                    continue

        if self._hf_storage is not None:
            try:
                hf_info = self._hf_storage.get_repo_info()
                info["hf_repo"] = hf_info
            except Exception:
                pass

        return info
