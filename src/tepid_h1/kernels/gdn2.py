"""Fail-closed adapter for the Flash Linear Attention GDN-2 training kernel."""
from __future__ import annotations

import importlib.util
from dataclasses import asdict, dataclass
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from typing import Any

import torch
from torch import Tensor

FLA_GDN2_VERSION = "0.5.2"


@dataclass(frozen=True)
class FlaGdn2Status:
    package: str
    required_version: str
    installed_version: str | None
    version_matches: bool
    fla_import_available: bool
    triton_import_available: bool
    gdn2_import_available: bool
    cuda_available: bool
    cuda_runtime: str | None
    eligible: bool
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["reasons"] = list(self.reasons)
        return payload


def fla_gdn2_status() -> FlaGdn2Status:
    """Report whether this process can attempt the pinned FLA GDN-2 kernel."""
    try:
        installed_version = version("fla-core")
    except PackageNotFoundError:
        installed_version = None
    version_matches = installed_version == FLA_GDN2_VERSION
    fla_available = importlib.util.find_spec("fla") is not None
    triton_available = importlib.util.find_spec("triton") is not None
    gdn2_available = False
    gdn2_import_error: str | None = None
    if version_matches and fla_available and triton_available:
        try:
            module = import_module("fla.ops.gdn2")
            gdn2_available = callable(getattr(module, "chunk_gdn2", None))
            if not gdn2_available:
                gdn2_import_error = "fla.ops.gdn2.chunk_gdn2 is missing"
        except (AttributeError, ImportError, OSError, RuntimeError) as error:
            gdn2_import_error = f"GDN-2 import failed: {type(error).__name__}: {error}"
    cuda_available = torch.cuda.is_available()
    reasons: list[str] = []
    if installed_version is None:
        reasons.append("fla-core is not installed")
    elif not version_matches:
        reasons.append(
            f"fla-core {installed_version} does not match the pinned {FLA_GDN2_VERSION}"
        )
    if not fla_available:
        reasons.append("the fla package is not importable")
    if not triton_available:
        reasons.append("Triton is not importable")
    if gdn2_import_error is not None:
        reasons.append(gdn2_import_error)
    elif version_matches and fla_available and triton_available and not gdn2_available:
        reasons.append("fla.ops.gdn2.chunk_gdn2 is not importable")
    if not cuda_available:
        reasons.append("CUDA is not available")
    return FlaGdn2Status(
        package="fla-core",
        required_version=FLA_GDN2_VERSION,
        installed_version=installed_version,
        version_matches=version_matches,
        fla_import_available=fla_available,
        triton_import_available=triton_available,
        gdn2_import_available=gdn2_available,
        cuda_available=cuda_available,
        cuda_runtime=torch.version.cuda,
        eligible=not reasons,
        reasons=tuple(reasons),
    )


def run_fla_gdn2(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    log_decay: Tensor,
    erase: Tensor,
    write: Tensor,
    initial_state: Tensor,
) -> tuple[Tensor, Tensor]:
    """Run the pinned GDN-2 chunk kernel without any eager fallback."""
    _validate_inputs(q, k, v, log_decay, erase, write, initial_state)
    status = fla_gdn2_status()
    if not status.eligible:
        raise RuntimeError("FLA GDN-2 is unavailable: " + "; ".join(status.reasons))
    try:
        from fla.ops.gdn2 import chunk_gdn2  # type: ignore[import-not-found]
    except (ImportError, OSError) as error:
        raise RuntimeError("failed to import the pinned FLA GDN-2 operator") from error

    output, final_state = chunk_gdn2(
        q=q,
        k=k,
        v=v,
        g=log_decay,
        b=erase,
        w=write,
        scale=1.0,
        initial_state=initial_state,
        output_final_state=True,
        use_qk_l2norm_in_kernel=False,
        use_gate_in_kernel=False,
        chunk_size=64,
        disable_recompute=False,
        state_v_first=False,
    )
    if final_state is None:
        raise RuntimeError("FLA GDN-2 did not return the requested final state")
    return output, final_state


def _validate_inputs(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    log_decay: Tensor,
    erase: Tensor,
    write: Tensor,
    initial_state: Tensor,
) -> None:
    tensors = (q, k, v, log_decay, erase, write, initial_state)
    if any(tensor.device != q.device for tensor in tensors):
        raise ValueError("all FLA GDN-2 tensors must use the same device")
    if q.device.type != "cuda":
        raise RuntimeError("FLA GDN-2 qualification requires a CUDA device")
    if q.dtype not in {torch.bfloat16, torch.float16}:
        raise ValueError("FLA GDN-2 q/k/v/gate tensors must use bfloat16 or float16")
    if any(tensor.dtype != q.dtype for tensor in (k, v, log_decay, erase, write)):
        raise ValueError("FLA GDN-2 q/k/v/gate tensors must use one dtype")
    if q.shape != k.shape or q.shape != log_decay.shape or q.shape != erase.shape:
        raise ValueError("FLA GDN-2 q, k, log_decay and erase shapes must match")
    if v.shape != write.shape or v.shape[:3] != q.shape[:3]:
        raise ValueError("FLA GDN-2 v/write shapes must match q on batch, sequence and heads")
    if q.ndim != 4 or q.shape[-1] > 256:
        raise ValueError("FLA GDN-2 requires rank-4 inputs with head_dim <= 256")
    expected_state = (q.shape[0], q.shape[2], q.shape[3], v.shape[3])
    if tuple(initial_state.shape) != expected_state:
        raise ValueError(f"FLA GDN-2 initial state must have shape {expected_state}")
    if initial_state.dtype != torch.float32:
        raise ValueError("FLA GDN-2 initial state must use float32")
