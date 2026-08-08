"""Storage adapters for Tepid-H1."""
from __future__ import annotations

from .hf_hub import HuggingFaceStorage, HuggingFaceStorageConfig

__all__ = [
    "HuggingFaceStorage",
    "HuggingFaceStorageConfig",
]
