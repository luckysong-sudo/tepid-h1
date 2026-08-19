# M1 Delta kernel candidate report

## Status

The current Inductor candidate is numerically valid on CPU at the frozen 350M operator width, but
it is not qualified as the M1 production backend. The M1 hybrid trainer must remain gated until the
same evidence passes on target CUDA hardware at the training sequence length.

## Candidate and oracle

| Role | Implementation |
|---|---|
| Oracle | `GatedDeltaMemoryReference` with explicit einsum recurrence |
| Portable candidate | `GatedDeltaMemoryEager` with batched reads and fused rank-one update |
| Compiler candidate | `torch.compile(GatedDeltaMemoryEager, backend="inductor", fullgraph=True)` |
| Production candidate | `GatedDeltaMemoryFLA` over pinned FLA 0.5.2 `chunk_gdn2` |

The candidate preserves parameter names, recurrent-state layout and checkpoint state. Regional
compilation leaves the complete model `state_dict` unchanged.

## Correctness evidence

At the frozen M1 width (`hidden_size=1024`, 16 heads, head dimension 64), FP32 CPU checks passed for:

- forward output;
- final recurrent state;
- input gradient;
- initial-state gradient;
- all projection parameter gradients;
- full-sequence versus chunked recurrence.

The previous `_prepare_delta_state()` implementation instantiated a complete reference module from
inside `forward()` when no state was supplied. This created parameters during execution and made a
full graph impossible. It now directly allocates the correctly shaped zero state.

Compiler experiments are isolated with `torch.compiler.reset()` before and after each qualification
run. This prevents sequence-shape experiments from sharing Dynamo guards and exhausting the
recompile limit.

## CPU measurements

These are engineering signals, not target-hardware qualification.

| Shape | Candidate | Numerical result | Warm speedup | First-call/compiler evidence |
|---|---|---|---:|---:|
| Smoke width, sequence 8 | Inductor | Pass, including gradients | 7.76x | Standalone layer run |
| M1 width, sequence 2 | Eager fused | Pass, including gradients | 2.03x | Compiler boundary only |
| M1 width, sequence 2 | Inductor | Pass, including gradients | 1.30x | Target sequence not tested |
| M1 width, sequence 64 | Inductor | Pass, forward/chunked | 4.81x | 57.86 s; 5.5 MB cache |
| Smoke full model, 5 Delta layers | Regional Inductor | Loss/gradient pass | Not measured | 13.05 s; 1.7 MB cache |

For the smoke regional compile, logits and parameter gradients differed from eager execution by no
more than approximately `5.96e-08`.

## Decision

Do not enable the current Inductor path as the default 350M trainer backend. The Python recurrence is
specialized by sequence shape, and sequence 64 already incurs material cold compilation. No evidence
yet shows acceptable compile time, peak memory, cache growth, forward/backward speed or graph
stability at sequence 512 on target CUDA hardware.

The selected target-hardware candidate is now Flash Linear Attention GDN-2. FLA 0.5.2 implements
the same per-key decay and independent channel-wise erase/write recurrence, including Triton forward
and backward. The adapter preserves `in_proj/out_proj` parameter names, projection order and `[K,V]`
state orientation. It deliberately requires FP32 recurrent state and refuses missing dependencies,
wrong package versions, CPU execution and unsupported precision instead of falling back to eager.
See `docs/adr/0001-fla-gdn2-production-candidate.md`.

Host-side contract tests confirm that the FP32-state oracle reproduces the original FP32 formula,
the adapter preserves all parameter names, and unavailable CPU execution fails before any fallback.
The distributed configuration binds `delta_backend` into checkpoint resume identity. The refreshed
two-process Hybrid/Dense archive-recovery matrix still matches uninterrupted controls exactly.

The accepted production path must provide:

1. M1 width and at least sequence 512 BF16 forward/backward parity on the target GPU;
2. fullgraph execution without silent eager fallback or unbounded recompilation;
3. positive warmed end-to-end training speedup, not only an operator microbenchmark;
4. measured compilation latency, peak device/host memory and cache bytes;
5. full-sequence, chunked prefill and recurrent decode parity;
6. an explicit compiled-artifact cache lifecycle compatible with storage GC;
7. source/compiler/CUDA/driver/GPU-architecture provenance in the qualification report.

PyTorch FSDP requires `use_orig_params=True` when combined with `torch.compile`; the current FSDP
wrapper already uses that setting. Regional compilation follows the official repeated-block
approach:

- <https://docs.pytorch.org/docs/stable/fsdp.html>
- <https://docs.pytorch.org/tutorials/recipes/regional_compilation.html>

## Platform fallback

The distributed trainer now accepts `--architecture dense-baseline`. This path uses 16 layers of
native GQA SDPA plus Dense SwiGLU and has 318,538,784 physical parameters, only `-0.0051%` from the
hybrid model's active-parameter proxy. It exists to qualify data, FSDP, checkpoint, archival and
throughput on target hardware while the Delta kernel remains gated. It is a control architecture,
not a substitute result for Tepid-H1.

## Reproduction

M1-width compiler check:

```bash
tepid-h1 delta-kernel-status --report artifacts/delta-kernel-status.json

tepid-h1 delta-validate \
  --candidate fla-gdn2 \
  --backend eager \
  --model-variant 350m \
  --device cuda \
  --dtype bfloat16 \
  --batch-size 1 \
  --sequence-length 512 \
  --iterations 20 \
  --target-device-label "declared-target-device" \
  --report artifacts/delta-m1-cuda.json
```

The report sets `optimization_qualified` only when M1 width, training sequence length, target CUDA
evidence, numerical parity and positive warmed speedup all pass.
