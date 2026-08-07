"""Local GPU adapter for Tepid-H1 training on local hardware."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from ..config import TepidH1Config
from ..experiments import (
    PairedExperimentConfig,
    load_governed_corpus,
    run_paired_smoke,
)


@dataclass(frozen=True)
class LocalGPUJobConfig:
    """Configuration for local GPU training jobs."""

    steps: int = 10
    trials: int = 2
    dtype: str = "bfloat16"
    seed: int = 37
    device: str = "auto"

    def __post_init__(self) -> None:
        if not isinstance(self.steps, int) or isinstance(self.steps, bool):
            raise TypeError("LocalGPUJobConfig steps must be an integer")
        if not isinstance(self.trials, int) or isinstance(self.trials, bool):
            raise TypeError("LocalGPUJobConfig trials must be an integer")
        if self.steps <= 0 or self.steps > 100:
            raise ValueError("LocalGPUJobConfig steps must be between 1 and 100")
        if not 1 <= self.trials <= 10:
            raise ValueError("LocalGPUJobConfig trials must be between 1 and 10")
        if self.dtype not in {"float32", "bfloat16", "float16"}:
            raise ValueError("LocalGPUJobConfig dtype must be float32, bfloat16 or float16")
        if self.device not in {"auto", "cpu", "cuda"}:
            raise ValueError("LocalGPUJobConfig device must be 'auto', 'cpu', or 'cuda'")


def get_device(device: str) -> torch.device:
    """Get the appropriate device for training."""
    if device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda:0")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        else:
            return torch.device("cpu")
    return torch.device(device)


def run_local_gpu_job(
    job: LocalGPUJobConfig,
    *,
    corpus_path: str | Path,
    inventory_path: str | Path,
) -> dict[str, Any]:
    """Run a training job on local GPU hardware."""
    device = get_device(job.device)
    device_name = f"{device.type}:{device.index}" if device.index is not None else device.type

    # Check device compatibility
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available on this system")
        cuda_info = torch.cuda.get_device_properties(0)
        gpu_memory = cuda_info.total_memory / (1024 ** 3)
        bf16_supported = cuda_info.major >= 8  # Ampere or newer

    experiment_config = PairedExperimentConfig(
        steps=job.steps,
        trials=job.trials,
        batch_size=1,
        sequence_length=8,
        learning_rate=1e-3,
        max_gradient_norm=1.0,
        seed=job.seed,
        device=device_name,
        dtype=job.dtype,
    )

    corpus = load_governed_corpus(
        corpus_path,
        inventory_path,
        experiment_config,
        vocab_size=TepidH1Config.smoke().vocab_size,
    )

    report = run_paired_smoke(experiment_config, corpus=corpus)
    report.update(
        {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "deployment_adapter": {
                "name": "local_gpu",
                "schema_version": 1,
                "device": device_name,
                "gpu_info": {
                    "name": f"{cuda_info.name}" if device.type == "cuda" else device_name,
                    "memory_gb": round(gpu_memory, 2) if device.type == "cuda" else None,
                    "compute_capability": f"{cuda_info.major}.{cuda_info.minor}"
                    if device.type == "cuda"
                    else None,
                    "bf16_supported": bf16_supported if device.type == "cuda" else None,
                }
                if device.type == "cuda"
                else None,
            },
        }
    )
    return report


def get_gpu_info() -> dict[str, Any]:
    """Get information about available GPU hardware."""
    info: dict[str, Any] = {
        "device_count": 0,
        "devices": [],
        "total_memory_gb": 0,
    }

    if torch.cuda.is_available():
        info["device_count"] = torch.cuda.device_count()
        info["total_memory_gb"] = 0
        for i in range(info["device_count"]):
            prop = torch.cuda.get_device_properties(i)
            mem_gb = prop.total_memory / (1024 ** 3)
            info["total_memory_gb"] += mem_gb
            info["devices"].append(
                {
                    "index": i,
                    "name": prop.name,
                    "memory_gb": round(mem_gb, 2),
                    "compute_capability": f"{prop.major}.{prop.minor}",
                    "bf16_supported": prop.major >= 8,
                }
            )

    return info
