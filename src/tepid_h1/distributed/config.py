"""Validated configuration contract for M1 distributed training."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

from ..config import TepidH1Config


@dataclass(frozen=True)
class DistributedTrainingConfig:
    architecture: str = "hybrid"
    delta_backend: str = "eager"
    qualification_id: str | None = None
    code_revision: str | None = None
    peak_flops_per_device: float | None = None
    model_variant: str = "350m"
    strategy: str = "fsdp"
    backend: str = "auto"
    dtype: str = "bfloat16"
    steps: int = 10
    total_steps: int = 1000
    warmup_steps: int = 100
    sequence_length: int = 512
    micro_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    learning_rate: float = 3e-4
    min_lr_ratio: float = 0.1
    weight_decay: float = 0.1
    adam_beta1: float = 0.9
    adam_beta2: float = 0.95
    adam_epsilon: float = 1e-8
    max_gradient_norm: float = 1.0
    seed: int = 17
    process_group_timeout_seconds: int = 1800
    checkpoint_every_steps: int = 10
    storage_gc_every_steps: int = 10
    checkpoint_reserve_bytes: int = 0

    def __post_init__(self) -> None:
        if self.architecture not in {"hybrid", "dense-baseline"}:
            raise ValueError("architecture must be hybrid or dense-baseline")
        if self.delta_backend not in {"eager", "fla-gdn2"}:
            raise ValueError("delta_backend must be eager or fla-gdn2")
        if self.architecture != "hybrid" and self.delta_backend != "eager":
            raise ValueError("fla-gdn2 is only valid for the hybrid architecture")
        if self.model_variant not in {"smoke", "350m"}:
            raise ValueError("model_variant must be smoke or 350m")
        if self.strategy not in {"ddp", "fsdp"}:
            raise ValueError("strategy must be ddp or fsdp")
        if self.backend not in {"auto", "gloo", "nccl"}:
            raise ValueError("backend must be auto, gloo or nccl")
        if self.dtype not in {"float32", "bfloat16"}:
            raise ValueError("dtype must be float32 or bfloat16")
        if self.delta_backend == "fla-gdn2":
            if self.dtype != "bfloat16":
                raise ValueError("fla-gdn2 distributed training requires bfloat16")
            if self.backend == "gloo":
                raise ValueError("fla-gdn2 distributed training requires a CUDA backend")
        for name in ("qualification_id", "code_revision"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"{name} must be a non-empty string when provided")
        if self.peak_flops_per_device is not None and (
            isinstance(self.peak_flops_per_device, bool)
            or not isinstance(self.peak_flops_per_device, (int, float))
            or not math.isfinite(self.peak_flops_per_device)
            or self.peak_flops_per_device <= 0
        ):
            raise ValueError("peak_flops_per_device must be positive when provided")
        for name in (
            "steps",
            "total_steps",
            "sequence_length",
            "micro_batch_size",
            "gradient_accumulation_steps",
            "process_group_timeout_seconds",
            "checkpoint_every_steps",
            "storage_gc_every_steps",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if (
            isinstance(self.checkpoint_reserve_bytes, bool)
            or not isinstance(self.checkpoint_reserve_bytes, int)
            or self.checkpoint_reserve_bytes < 0
        ):
            raise ValueError("checkpoint_reserve_bytes must be a non-negative integer")
        if isinstance(self.warmup_steps, bool) or not isinstance(self.warmup_steps, int):
            raise TypeError("warmup_steps must be an integer")
        if not 0 <= self.warmup_steps <= self.total_steps:
            raise ValueError("warmup_steps must be between zero and total_steps")
        if self.steps > self.total_steps:
            raise ValueError("steps cannot exceed total_steps")
        if self.learning_rate <= 0 or self.adam_epsilon <= 0 or self.max_gradient_norm <= 0:
            raise ValueError("learning_rate, adam_epsilon and max_gradient_norm must be positive")
        if self.weight_decay < 0:
            raise ValueError("weight_decay must be non-negative")
        if not 0 <= self.adam_beta1 < 1 or not 0 <= self.adam_beta2 < 1:
            raise ValueError("Adam betas must be in [0, 1)")
        if not 0 <= self.min_lr_ratio <= 1:
            raise ValueError("min_lr_ratio must be in [0, 1]")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed must be a non-negative integer")

        model = self.model_config()
        input_tokens = self.sequence_length + 1
        if input_tokens > model.max_position_embeddings:
            raise ValueError("sequence_length exceeds max_position_embeddings")
        if (
            self.architecture == "hybrid"
            and input_tokens > model.global_reference_max_tokens
        ):
            raise ValueError(
                "sequence_length exceeds the global attention reference limit; "
                "qualify a sparse backend before increasing it"
            )

    def model_config(self) -> TepidH1Config:
        return (
            TepidH1Config.smoke()
            if self.model_variant == "smoke"
            else TepidH1Config.m1_350m()
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def resume_contract(self) -> dict[str, Any]:
        """Return fields that must remain unchanged for an exact governed resume."""
        contract = self.to_dict()
        for field in (
            "steps",
            "peak_flops_per_device",
            "process_group_timeout_seconds",
            "checkpoint_every_steps",
            "storage_gc_every_steps",
            "checkpoint_reserve_bytes",
        ):
            contract.pop(field)
        return {"schema_version": 1, **contract}
