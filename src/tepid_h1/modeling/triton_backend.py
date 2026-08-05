"""Triton/CUDA backend configuration for Tepid-H1.

This module provides a unified interface for switching between
reference (Python) and optimized (Triton/CUDA) backends.
"""
from __future__ import annotations

from enum import Enum

import torch

from .config import ChannelMixer, SequenceMixer, TepidH1Config
from .layers import (
    GatedDeltaMemoryEager,
    GlobalSparseAttentionReference,
    GQAAttentionNative,
    RoutedMoEReference,
    SwiGLU,
)
from .triton_attention import create_triton_gqa_attention
from .triton_delta import TritonGatedDeltaMemory
from .triton_moe import create_triton_moe


class BackendType(str, Enum):
    """Backend type enum."""
    REFERENCE = "reference"
    TRITON = "triton"
    AUTO = "auto"


class BackendConfig:
    """Configuration for backend selection."""
    
    def __init__(
        self,
        backend: BackendType = BackendType.AUTO,
        force_cuda: bool = False,
    ):
        self.backend = backend
        self.force_cuda = force_cuda
    
    def should_use_triton(self) -> bool:
        """Determine if Triton backend should be used."""
        if self.backend == BackendType.REFERENCE:
            return False
        if self.backend == BackendType.TRITON:
            return True
        # AUTO mode
        if self.force_cuda:
            return torch.cuda.is_available()
        return torch.cuda.is_available()


def create_sequence_mixer(
    config: TepidH1Config,
    sequence: SequenceMixer,
    backend_config: BackendConfig | None = None,
) -> torch.nn.Module:
    """Create sequence mixer based on backend configuration."""
    use_triton = backend_config.should_use_triton() if backend_config else False
    
    if sequence == SequenceMixer.DELTA:
        if use_triton:
            return TritonGatedDeltaMemory(config)
        return GatedDeltaMemoryEager(config)
    elif sequence == SequenceMixer.LOCAL_ATTENTION:
        if use_triton:
            return create_triton_gqa_attention(config, local_window=config.local_window)
        return GQAAttentionNative(config, local_window=config.local_window)
    elif sequence == SequenceMixer.GLOBAL_SPARSE_ATTENTION:
        # Global sparse attention still uses reference for now
        return GlobalSparseAttentionReference(config)
    else:
        raise ValueError(f"Unknown sequence mixer: {sequence}")


def create_channel_mixer(
    config: TepidH1Config,
    channel: ChannelMixer,
    backend_config: BackendConfig | None = None,
) -> torch.nn.Module:
    """Create channel mixer based on backend configuration."""
    use_triton = backend_config.should_use_triton() if backend_config else False
    
    if channel == ChannelMixer.DENSE:
        return SwiGLU(config.hidden_size, config.dense_intermediate_size)
    elif channel == ChannelMixer.MOE:
        if use_triton:
            return create_triton_moe(config)
        return RoutedMoEReference(config)
    else:
        raise ValueError(f"Unknown channel mixer: {channel}")


def get_backend_info(backend_config: BackendConfig | None = None) -> dict:
    """Get information about the selected backend."""
    use_triton = backend_config.should_use_triton() if backend_config else False
    
    return {
        "backend": "triton" if use_triton else "reference",
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": torch.cuda.device_count(),
        "using_triton": use_triton,
    }