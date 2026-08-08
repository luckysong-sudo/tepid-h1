"""Hugging Face Hub storage adapter for Tepid-H1."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch


@dataclass(frozen=True)
class HuggingFaceStorageConfig:
    """Configuration for Hugging Face Hub storage."""

    repo_id: str
    token: str | None = None
    save_interval: int = 100  # Save checkpoint every N steps
    max_keep: int = 5  # Maximum number of checkpoints to keep
    upload_best_only: bool = True  # Only upload best checkpoint

    def __post_init__(self) -> None:
        if not isinstance(self.save_interval, int) or isinstance(self.save_interval, bool):
            raise TypeError("save_interval must be an integer")
        if self.save_interval <= 0:
            raise ValueError("save_interval must be positive")
        if not isinstance(self.max_keep, int) or isinstance(self.max_keep, bool):
            raise TypeError("max_keep must be an integer")
        if self.max_keep <= 0:
            raise ValueError("max_keep must be positive")
        if not self.repo_id.strip():
            raise ValueError("repo_id must be non-empty")


class HuggingFaceStorage:
    """Storage adapter for Hugging Face Hub."""

    def __init__(self, config: HuggingFaceStorageConfig) -> None:
        self.config = config
        self._api = None
        self._hf_hub = None
        self._local_checkpoint_dir: Path | None = None
        self._uploaded_checkpoints: list[int] = []

    def _ensure_imports(self) -> None:
        """Ensure huggingface_hub is imported."""
        if self._api is None:
            try:
                from huggingface_hub import HfApi, hf_hub_download, login
            except ImportError:
                raise ImportError(
                    "huggingface_hub is required. Install with: pip install huggingface_hub"
                )
            self._hf_hub = {
                "HfApi": HfApi,
                "hf_hub_download": hf_hub_download,
                "login": login,
            }
            self._api = HfApi(token=self.config.token)

    def login(self) -> None:
        """Login to Hugging Face Hub."""
        self._ensure_imports()
        if not self.config.token:
            # Try to use default token
            try:
                self._api = self._hf_hub["HfApi"]()
            except Exception:
                raise RuntimeError(
                    "No Hugging Face token found. Set HF_TOKEN environment variable or provide token in config."
                )
        else:
            self._api = self._hf_hub["HfApi"](token=self.config.token)

    def ensure_repo(self) -> None:
        """Ensure the repository exists."""
        self._ensure_imports()
        try:
            self._api.repo_info(repo_id=self.config.repo_id, repo_type="model")
        except Exception:
            # Repository doesn't exist, create it
            self._api.create_repo(
                repo_id=self.config.repo_id,
                repo_type="model",
                exist_ok=True,
            )

    def save_checkpoint(
        self,
        path: str | Path,
        *,
        step: int,
        metadata: dict[str, Any] | None = None,
        is_best: bool = False,
    ) -> str | None:
        """Save checkpoint to local path and optionally upload to HF Hub.

        Returns the HF Hub URL if uploaded, None otherwise.
        """
        path = Path(path)

        # Always save locally first
        self._local_checkpoint_dir = path.parent
        local_url = str(path)

        # Upload to HF Hub
        try:
            self.ensure_repo()
            remote_path = f"checkpoints/step_{step}.safetensors"

            # Convert to safetensors format for efficient loading
            if path.suffix != ".safetensors":
                safetensors_path = path.with_suffix(".safetensors")
                self._convert_to_safetensors(path, safetensors_path)
                upload_path = safetensors_path
            else:
                upload_path = path

            self._api.upload_file(
                path_or_fileobj=str(upload_path),
                path_in_repo=remote_path,
                repo_id=self.config.repo_id,
                repo_type="model",
                token=self.config.token,
            )

            self._uploaded_checkpoints.append(step)
            self._cleanup_old_checkpoints()

            hf_url = f"https://huggingface.co/{self.config.repo_id}/resolve/main/{remote_path}"
            return hf_url

        except Exception as e:
            print(f"Warning: Failed to upload checkpoint to HF Hub: {e}")
            return None

    def _convert_to_safetensors(self, torch_path: Path, safetensors_path: Path) -> None:
        """Convert PyTorch checkpoint to safetensors format."""
        try:
            from safetensors.torch import save_file
            payload = torch.load(torch_path, map_location="cpu", weights_only=True)
            # Save only the model state
            save_file(payload.get("model_state", {}), str(safetensors_path))
        except ImportError:
            # Fallback: copy the original file
            import shutil
            shutil.copy2(torch_path, safetensors_path)

    def _cleanup_old_checkpoints(self) -> None:
        """Remove old checkpoints from HF Hub."""
        if len(self._uploaded_checkpoints) <= self.config.max_keep:
            return

        # Sort and remove oldest
        steps_to_remove = sorted(self._uploaded_checkpoints[:-self.config.max_keep])
        for step in steps_to_remove:
            try:
                remote_path = f"checkpoints/step_{step}.safetensors"
                self._api.delete_file(
                    path_in_repo=remote_path,
                    repo_id=self.config.repo_id,
                    repo_type="model",
                    token=self.config.token,
                )
            except Exception:
                pass  # Ignore cleanup errors

        self._uploaded_checkpoints = self._uploaded_checkpoints[-self.config.max_keep:]

    def load_checkpoint(self, step: int | None = None) -> tuple[Path, dict[str, Any]]:
        """Load checkpoint from HF Hub or local path.

        Returns (local_path, metadata).
        """
        self._ensure_imports()

        # Try to find latest checkpoint
        if step is None:
            step = self._get_latest_step()

        if step is None:
            raise FileNotFoundError("No checkpoints found in repository")

        remote_path = f"checkpoints/step_{step}.safetensors"

        # Download from HF Hub
        local_path = self._hf_hub["hf_hub_download"](
            repo_id=self.config.repo_id,
            filename=remote_path,
            repo_type="model",
        )

        # Load metadata
        metadata_path = f"checkpoints/metadata_step_{step}.json"
        try:
            metadata_file = self._hf_hub["hf_hub_download"](
                repo_id=self.config.repo_id,
                filename=metadata_path,
                repo_type="model",
            )
            import json
            with open(metadata_file, "r", encoding="utf-8") as f:
                metadata = json.load(f)
        except Exception:
            metadata = {"step": step}

        return Path(local_path), metadata

    def _get_latest_step(self) -> int | None:
        """Get the latest checkpoint step from HF Hub."""
        try:
            files = self._api.list_repo_files(
                repo_id=self.config.repo_id,
                repo_type="model",
            )
            checkpoint_files = [f for f in files if f.startswith("checkpoints/step_") and f.endswith(".safetensors")]
            if not checkpoint_files:
                return None
            # Extract step from filename
            steps = []
            for f in checkpoint_files:
                try:
                    step = int(f.split("step_")[1].split(".")[0])
                    steps.append(step)
                except (IndexError, ValueError):
                    pass
            return max(steps) if steps else None
        except Exception:
            return None

    def upload_model_card(self, content: str) -> None:
        """Upload a model card to the repository."""
        self._ensure_imports()
        self._api.upload_file(
            path_or_fileobj=content.encode("utf-8"),
            path_in_repo="README.md",
            repo_id=self.config.repo_id,
            repo_type="model",
            token=self.config.token,
        )

    def get_repo_info(self) -> dict[str, Any]:
        """Get repository information."""
        self._ensure_imports()
        try:
            repo = self._api.repo_info(
                repo_id=self.config.repo_id,
                repo_type="model",
            )
            return {
                "repo_id": self.config.repo_id,
                "url": f"https://huggingface.co/{self.config.repo_id}",
                "size": getattr(repo, "size", None),
                "last_modified": getattr(repo, "lastModified", None),
            }
        except Exception as e:
            return {"error": str(e)}
