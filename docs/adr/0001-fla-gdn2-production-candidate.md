# ADR 0001: FLA GDN-2 as the Delta production candidate

## Status

Accepted for target-hardware qualification. Not enabled in the default trainer.

## Context

Tepid-H1's Delta recurrence uses a matrix state `S` in `[K,V]` orientation, per-key-dimension
decay, an independent channel-wise erase gate and an independent channel-wise write gate:

```text
S_t = (I - k_t (erase_t * k_t)^T) Diag(exp(log_decay_t)) S_(t-1)
      + k_t (write_t * v_t)^T
o_t = q_t^T S_t
```

The reference and eager implementations are differentiable and preserve recurrent state, but both
execute a Python loop over sequence tokens. Inductor can specialize this loop, but CPU evidence at
sequence 64 already showed material compilation latency and did not establish sequence-512 CUDA
training viability.

Flash Linear Attention 0.5.2 exposes `fla.ops.gdn2.chunk_gdn2`. Its documented GDN-2 recurrence is
the same equation, with the same `[K,V]` state orientation and the same `q/k/v/log_decay/erase/write`
tensor roles. It provides a chunkwise Triton forward and backward instead of requiring Tepid-H1 to
maintain a new custom autograd implementation.

## Decision

Use `fla-core[cuda]==0.5.2` as the first production Delta candidate.

- Keep `GatedDeltaMemoryReference` and `GatedDeltaMemoryEager` as the independent correctness and
  portable paths.
- Add `GatedDeltaMemoryFP32StateReference` because the FLA kernel requires FP32 recurrent state.
- Add `GatedDeltaMemoryFLA` as a thin adapter over `chunk_gdn2`.
- Preserve `in_proj.weight`, `out_proj.weight`, the six-way projection split and `[K,V]` state
  orientation.
- Pass `scale=1.0` because Tepid-H1 normalizes q/k and its oracle does not apply an additional
  `1/sqrt(K)` output scale.
- Do not wrap the FLA operator in `torch.compile`; FLA owns its Triton/autograd boundary.
- Fail closed for a package-version mismatch, missing Triton, non-CUDA execution, non-FP16/BF16
  inputs, non-FP32 state or unsupported head dimensions.
- Keep the trainer on `GatedDeltaMemoryEager` until sequence-512 target-GPU forward, backward,
  chunked recurrence and end-to-end speed gates pass.

## Qualification gate

The candidate is accepted only when all checks pass on the declared target GPU:

1. M1 width (`H=16`, `K=V=64`) and sequence length at least 512;
2. BF16 or FP16 output, final-state, input-state and parameter-gradient parity;
3. full sequence versus chunked prefill parity;
4. positive warmed operator and end-to-end trainer speedup;
5. bounded compile/cache growth and measured device/host peak memory;
6. pinned package, PyTorch, Triton, CUDA, driver and GPU provenance;
7. no fallback to the Python token loop.

## Consequences

The integration reuses a maintained training kernel and retains the existing checkpoint parameter
layout. Recurrent state changes to FP32 only when the FLA backend is selected, increasing state
storage but matching the kernel's numerical contract. The project takes an explicit dependency on
a rapidly evolving kernel package, so the exact version remains pinned and upgrades require a new
qualification report.

Primary implementation references:

- <https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/gdn2/chunk.py>
- <https://pypi.org/project/fla-core/0.5.2/>
