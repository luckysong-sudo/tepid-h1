# Accelerator experiment contract

The paired experiment runner has an explicit execution-device contract. It never silently
falls back from a requested CUDA device to CPU.

## Device options

| Option | Behavior |
|--------|----------|
| `cpu` | Forces CPU execution; requires float32 |
| `cuda` | Requires CUDA availability; fails if unavailable |
| `auto` | Auto-detects: CUDA → MPS → CPU |

```bash
# CPU training (default)
tepid-h1 compare-smoke \
  --steps 1 \
  --trials 2 \
  --device cpu \
  --dtype float32 \
  --corpus configs/paired_corpus.example.jsonl \
  --inventory configs/data_inventory.example.json

# CUDA training (requires NVIDIA GPU)
tepid-h1 compare-smoke \
  --steps 10 \
  --trials 5 \
  --device cuda \
  --dtype bfloat16 \
  --corpus configs/paired_corpus.example.jsonl \
  --inventory configs/data_inventory.example.json \
  --report artifacts/paired-cuda-bf16.json

# Auto-detect device (recommended for local GPU)
tepid-h1 compare-smoke \
  --steps 10 \
  --trials 5 \
  --device auto \
  --dtype bfloat16 \
  --corpus configs/paired_corpus.example.jsonl \
  --inventory configs/data_inventory.example.json \
  --report artifacts/paired-auto-bf16.json
```

`--device cuda` fails when CUDA is unavailable. `--device auto` will use:
1. CUDA if available (NVIDIA GPU)
2. MPS if available (Apple Silicon)
3. CPU as fallback

BF16 also fails when the allocated device does not advertise BF16 support. CPU experiments
currently require FP32; this avoids silently comparing materially different operator paths.

## Local GPU support

The project now supports local GPU training via `--device auto` or `--device cuda`. This
replaces the previous Hugging Face ZeroGPU dependency for local development.

```python
from tepid_h1.integrations import get_gpu_info, run_local_gpu_job, LocalGPUJobConfig

# Check available GPUs
gpu_info = get_gpu_info()
print(f"GPU count: {gpu_info['device_count']}")

# Run local GPU job
job = LocalGPUJobConfig(steps=10, trials=2, dtype="bfloat16", device="auto")
report = run_local_gpu_job(job, corpus_path="...", inventory_path="...")
```

CUDA timing synchronizes the device immediately before and after every measured training
step. Input batches are transferred before timing. Reports identify the GPU, compute
capability, CUDA runtime, total device memory and dtype, and include the maximum PyTorch
allocator memory observed for each model and trial.

## Deployment adapters

### Local GPU (default)
Use `--device auto` for local GPU training. Supports:
- NVIDIA CUDA GPUs (Tesla, RTX, A100, H100, etc.)
- Apple MPS (Mac with M-series chips)
- CPU fallback

### Hugging Face ZeroGPU (legacy)
The ZeroGPU integration remains available for cloud deployment but is not required for
local development. See `src/tepid_h1/integrations/zero_gpu.py`.

## Report schema

Reports include device information:
```json
{
  "environment": {
    "device_type": "cuda",
    "device_name": "NVIDIA A100-SXM4-40GB",
    "device_capability": [8, 0],
    "total_memory_bytes": 42949672960,
    "cuda_runtime": "12.1",
    "bf16_supported": true
  }
}
```

## Migration from ZeroGPU

To migrate from Hugging Face ZeroGPU to local GPU:

1. Replace `--device cpu` with `--device auto`
2. Ensure GPU drivers are installed
3. Use `--dtype bfloat16` for best performance on modern GPUs

```bash
# Old (ZeroGPU)
tepid-h1 compare-smoke --device cpu --dtype float32 ...

# New (Local GPU)
tepid-h1 compare-smoke --device auto --dtype bfloat16 ...
```

The current smoke configuration is intentionally tiny. A successful CUDA report proves
device compatibility and measurement plumbing only; it is not the M1 350M target-hardware
benchmark.

The first verified GPU execution and its explicit limitations are recorded in
`docs/ZEROGPU_EVIDENCE.md`.