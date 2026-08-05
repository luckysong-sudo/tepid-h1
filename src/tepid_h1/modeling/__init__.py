"""PyTorch correctness reference and Triton-optimized modules for Tepid-H1."""

from .baseline import (
    TransformerBaselineCausalLM,
    TransformerBaselineConfig,
    TransformerBaselineModel,
    baseline_parameter_estimate,
    comparison_report,
    hybrid_parameter_estimate,
)
from .layers import (
    AttentionState,
    GatedDeltaMemoryEager,
    GatedDeltaMemoryReference,
    GlobalSparseAttentionReference,
    GQAAttentionNative,
    GQAAttentionReference,
    RoutedMoEReference,
    SwiGLU,
)
from .model import TepidH1CausalLM, TepidH1Model, TepidH1Output

# Lazy Triton imports - only available if triton is installed
try:
    import triton  # noqa: F401
    _HAS_TRITON = True
except ImportError:
    _HAS_TRITON = False

if _HAS_TRITON:  # type: ignore[constant-condition]
    from .triton_attention import TritonGQAAttention, create_triton_gqa_attention
    from .triton_backend import (
        BackendConfig,
        BackendType,
        create_channel_mixer,
        create_sequence_mixer,
        get_backend_info,
    )
    from .triton_delta import TritonGatedDeltaMemory, create_triton_delta_memory
    from .triton_moe import MoERouterStats, TritonRoutedMoE, create_triton_moe
    __all__ = [
        # Reference modules
        "AttentionState",
        # Triton-optimized modules
        "BackendConfig",
        "BackendType",
        "GQAAttentionNative",
        "GQAAttentionReference",
        "GatedDeltaMemoryEager",
        "GatedDeltaMemoryReference",
        "GlobalSparseAttentionReference",
        "MoERouterStats",
        "RoutedMoEReference",
        "SwiGLU",
        "TepidH1CausalLM",
        "TepidH1Model",
        "TepidH1Output",
        "TransformerBaselineCausalLM",
        "TransformerBaselineConfig",
        "TransformerBaselineModel",
        "TritonGQAAttention",
        "TritonGatedDeltaMemory",
        "TritonRoutedMoE",
        "baseline_parameter_estimate",
        "comparison_report",
        "create_channel_mixer",
        "create_sequence_mixer",
        "create_triton_delta_memory",
        "create_triton_gqa_attention",
        "create_triton_moe",
        "get_backend_info",
        "hybrid_parameter_estimate",
    ]
else:  # type: ignore[constant-condition]
    # Stubs for Triton classes when triton is not installed
    class TritonGatedDeltaMemory:  # type: ignore[no-redef]
        """Stub class when triton is not installed."""
        def __init__(self, *args, **kwargs):  # type: ignore[misc, override]
            raise ImportError("Triton is not installed. Install with: pip install triton")
    class TritonGQAAttention:  # type: ignore[no-redef]
        """Stub class when triton is not installed."""
        def __init__(self, *args, **kwargs):  # type: ignore[misc, override]
            raise ImportError("Triton is not installed. Install with: pip install triton")
    class TritonRoutedMoE:  # type: ignore[no-redef]
        """Stub class when triton is not installed."""
        def __init__(self, *args, **kwargs):  # type: ignore[misc, override]
            raise ImportError("Triton is not installed. Install with: pip install triton")
    class MoERouterStats:  # type: ignore[no-redef]
        """Stub class when triton is not installed."""
        def __init__(self, *args, **kwargs):  # type: ignore[misc, override]
            raise ImportError("Triton is not installed. Install with: pip install triton")
    class BackendConfig:  # type: ignore[no-redef]
        """Stub class when triton is not installed."""
    class BackendType:  # type: ignore[no-redef]
        """Stub class when triton is not installed."""
    def create_triton_delta_memory(*args, **kwargs):  # type: ignore[misc]
        raise ImportError("Triton is not installed")
    def create_triton_gqa_attention(*args, **kwargs):  # type: ignore[misc]
        raise ImportError("Triton is not installed")
    def create_triton_moe(*args, **kwargs):  # type: ignore[misc]
        raise ImportError("Triton is not installed")
    def create_sequence_mixer(*args, **kwargs):  # type: ignore[misc]
        raise ImportError("Triton is not installed")
    def create_channel_mixer(*args, **kwargs):  # type: ignore[misc]
        raise ImportError("Triton is not installed")
    def get_backend_info(*args, **kwargs):  # type: ignore[misc]
        return {"backend": "reference", "cuda_available": False}

    __all__ = [
        # Reference modules
        "AttentionState",
        # Triton stubs
        "BackendConfig",
        "BackendType",
        "GQAAttentionNative",
        "GQAAttentionReference",
        "GatedDeltaMemoryEager",
        "GatedDeltaMemoryReference",
        "GlobalSparseAttentionReference",
        "MoERouterStats",
        "RoutedMoEReference",
        "SwiGLU",
        "TepidH1CausalLM",
        "TepidH1Model",
        "TepidH1Output",
        "TransformerBaselineCausalLM",
        "TransformerBaselineConfig",
        "TransformerBaselineModel",
        "TritonGQAAttention",
        "TritonGatedDeltaMemory",
        "TritonRoutedMoE",
        "baseline_parameter_estimate",
        "comparison_report",
        "create_channel_mixer",
        "create_sequence_mixer",
        "create_triton_delta_memory",
        "create_triton_gqa_attention",
        "create_triton_moe",
        "get_backend_info",
        "hybrid_parameter_estimate",
    ]
