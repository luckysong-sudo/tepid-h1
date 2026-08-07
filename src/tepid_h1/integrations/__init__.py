"""Tepid-H1 integrations package."""
from __future__ import annotations

from .local_gpu import LocalGPUJobConfig, get_device, get_gpu_info, run_local_gpu_job
from .zero_gpu import ZeroGPUJobConfig, run_zero_gpu_job

__all__ = [
    "LocalGPUJobConfig",
    "ZeroGPUJobConfig",
    "get_device",
    "get_gpu_info",
    "run_local_gpu_job",
    "run_zero_gpu_job",
]
