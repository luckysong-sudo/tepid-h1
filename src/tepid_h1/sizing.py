"""Pure-Python model sizing and training-budget estimates."""
from __future__ import annotations

from typing import Any

from .config import TepidH1Config


def hybrid_parameter_estimate(config: TepidH1Config) -> dict[str, int]:
    """Return exact physical and per-token active parameter counts for the model."""
    counts = config.module_counts()
    delta_parameters = 7 * config.hidden_size**2
    attention_parameters = attention_parameter_count(config)
    sequence = (
        counts["delta"] * delta_parameters
        + (counts["local_attention"] + counts["global_sparse_attention"])
        * attention_parameters
    )
    dense = counts["dense"] * 3 * config.hidden_size * config.dense_intermediate_size
    moe_active_per_layer = (
        config.hidden_size * config.moe_num_experts
        + config.moe_top_k
        * 3
        * config.hidden_size
        * config.moe_expert_intermediate_size
        + 3 * config.hidden_size * config.moe_shared_intermediate_size
    )
    moe_physical_per_layer = (
        config.hidden_size * config.moe_num_experts
        + config.moe_num_experts
        * 3
        * config.hidden_size
        * config.moe_expert_intermediate_size
        + 3 * config.hidden_size * config.moe_shared_intermediate_size
    )
    common = common_parameter_count(config)
    channel_active = dense + counts["moe"] * moe_active_per_layer
    channel_physical = dense + counts["moe"] * moe_physical_per_layer
    return {
        "common_parameters": common,
        "sequence_parameters": sequence,
        "channel_active_parameters": channel_active,
        "channel_physical_parameters": channel_physical,
        "active_parameters": common + sequence + channel_active,
        "physical_parameters": common + sequence + channel_physical,
    }


def training_state_estimate(
    config: TepidH1Config,
    *,
    world_size: int = 1,
    parameter_bytes: int = 2,
    gradient_bytes: int = 2,
    optimizer_bytes: int = 8,
    master_weight_bytes: int = 4,
) -> dict[str, int]:
    """Estimate model-state bytes before activations and allocator overhead.

    The per-rank estimate assumes full parameter, gradient and optimizer sharding.
    It is a lower-bound planning value rather than a peak-memory claim.
    """
    if isinstance(world_size, bool) or not isinstance(world_size, int) or world_size <= 0:
        raise ValueError("world_size must be a positive integer")
    byte_fields = {
        "parameter_bytes": parameter_bytes,
        "gradient_bytes": gradient_bytes,
        "optimizer_bytes": optimizer_bytes,
        "master_weight_bytes": master_weight_bytes,
    }
    for name, value in byte_fields.items():
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a non-negative integer")

    parameters = hybrid_parameter_estimate(config)["physical_parameters"]
    parameter_storage = parameters * parameter_bytes
    gradient_storage = parameters * gradient_bytes
    optimizer_storage = parameters * optimizer_bytes
    master_weight_storage = parameters * master_weight_bytes
    total = parameter_storage + gradient_storage + optimizer_storage + master_weight_storage
    return {
        "physical_parameters": parameters,
        "parameter_storage_bytes": parameter_storage,
        "gradient_storage_bytes": gradient_storage,
        "optimizer_storage_bytes": optimizer_storage,
        "master_weight_storage_bytes": master_weight_storage,
        "unsharded_model_state_bytes": total,
        "fully_sharded_model_state_bytes_per_rank": _ceil_div(total, world_size),
        "checkpoint_payload_lower_bound_bytes": parameter_storage + optimizer_storage,
        "world_size": world_size,
    }


def training_compute_estimate(config: TepidH1Config, *, tokens: int) -> dict[str, int | str]:
    """Return the standard 6*N_active*T planning proxy for training compute."""
    if isinstance(tokens, bool) or not isinstance(tokens, int) or tokens <= 0:
        raise ValueError("tokens must be a positive integer")
    active_parameters = hybrid_parameter_estimate(config)["active_parameters"]
    return {
        "active_parameters": active_parameters,
        "tokens": tokens,
        "training_flops_proxy": 6 * active_parameters * tokens,
        "basis": "6 * active_parameters * tokens",
        "limitation": "excludes attention, routing, recomputation, padding and communication overhead",
    }


def m1_350m_readiness_report(
    *,
    world_size: int = 8,
    training_tokens: int = 10_000_000_000,
) -> dict[str, Any]:
    """Build a machine-readable static budget for the M1 candidate."""
    config = TepidH1Config.m1_350m()
    parameters = hybrid_parameter_estimate(config)
    target_parameters = 350_000_000
    physical_parameters = parameters["physical_parameters"]
    return {
        "schema_version": 1,
        "stage": "M1_350m_prototype",
        "status": "static_configuration_only",
        "config": config.to_dict(),
        "module_counts": config.module_counts(),
        "parameters": {
            **parameters,
            "target_physical_parameters": target_parameters,
            "physical_parameter_gap": physical_parameters - target_parameters,
            "physical_parameter_gap_percent": (
                (physical_parameters - target_parameters) / target_parameters * 100
            ),
        },
        "training_state": training_state_estimate(config, world_size=world_size),
        "training_compute": training_compute_estimate(config, tokens=training_tokens),
        "gates": {
            "configuration_defined": True,
            "physical_parameter_target_within_5_percent": (
                abs(physical_parameters - target_parameters) / target_parameters <= 0.05
            ),
            "model_instantiated": False,
            "single_gpu_smoke_passed": False,
            "distributed_smoke_passed": False,
            "target_hardware_benchmark_passed": False,
        },
        "limitations": [
            "The estimate does not include activation memory or allocator fragmentation.",
            "The compute estimate is a planning proxy, not a measured hardware result.",
            "The global sparse attention slot is still a short-context reference backend.",
        ],
    }


def attention_parameter_count(config: TepidH1Config) -> int:
    kv_width = config.num_kv_heads * config.head_dim
    return 2 * config.hidden_size**2 + 2 * config.hidden_size * kv_width


def common_parameter_count(config: TepidH1Config) -> int:
    embeddings = config.vocab_size * config.hidden_size
    output_head = 0 if config.tie_word_embeddings else embeddings
    norms_and_scales = config.num_layers * (2 * config.hidden_size + 2) + config.hidden_size
    return embeddings + output_head + norms_and_scales


def _ceil_div(numerator: int, denominator: int) -> int:
    return (numerator + denominator - 1) // denominator
