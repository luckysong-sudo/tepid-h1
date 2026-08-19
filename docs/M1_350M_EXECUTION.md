# M1 350M execution tracker

## Status

- Overall M1 progress: 87%; coordinated preemption, bounded automatic relaunch, verified resume,
  pre-write disk admission and abandoned-partial cleanup pass for both architectures, while target
  evidence remains unallocated.
- Current evidence type: host-side static validation, CPU distributed smoke with runtime telemetry,
  exact DCP recovery, automated host storage fault drills and archived-checkpoint restore.
- Not yet established: target-GPU model materialization, useful learning, GPU throughput, node-loss
  recovery, long-context quality, optimized Delta/NSA/MoE kernels, or production readiness.

Progress is weighted by the M1 work breakdown in `docs/PRODUCTION_LLM_ROADMAP.md`. A gate only
contributes its assigned percentage after implementation and executable verification; documentation
alone does not advance a runtime gate.

## Work breakdown

| Workstream | Weight | Current state |
|---|---:|---|
| Baseline audit | 5% | Complete |
| 350M configuration and static sizing | 15% | Complete |
| Sharded data and deterministic cursor | 15% | Complete |
| Distributed training entry point | 20% | Complete; target execution evidence is tracked separately below |
| Distributed checkpoint and storage GC | 15% | 14% complete; 24-hour production-storage soak remains |
| Quality, stability and performance evaluation | 10% | 9% complete; production Delta candidate integrated, target GPU evidence open |
| Target-GPU multi-node evidence | 10% | Blocked on allocation |
| Runbook and final stage report | 10% | 9% complete; data, training-failure and soak contracts added |

## Frozen M1 candidate

`TepidH1Config.m1_350m()` currently defines the scale-up candidate:

| Field | Value |
|---|---:|
| Model embedding capacity | 81,920 |
| Required tokenizer vocabulary | 80,000 |
| Reserved model-only token IDs | 1,920 |
| Hidden size | 1,024 |
| Layers | 16 |
| Query/KV heads | 16/4 |
| Dense intermediate | 2,368 |
| MoE experts / top-k | 4/2 |
| Expert intermediate | 1,184 |
| Maximum positions | 32,768 |
| Physical parameters | 347,653,152 |
| Per-token active parameter proxy | 318,555,168 |
| Gap from 350M physical target | -0.670528% |

The parameter count freezes an 81,920-row embedding/output matrix. M1 data qualification requires
the governed benchmark to select an 80,000-token artifact; IDs `[80000, 81920)` are padding capacity
and must never be emitted by a shard. Selecting 64K or 96K requires an explicit configuration and
parameter-count review rather than silently reusing this candidate.

## Reproduce the static gate

These commands do not require PyTorch:

```bash
PYTHONPATH=src python3 -m tepid_h1.cli plan --variant 350m
PYTHONPATH=src python3 -m tepid_h1.cli m1-size-report \
  --world-size 8 \
  --training-tokens 10000000000
PYTHONPATH=src python3 -m unittest discover -s tests -p 'test_config.py' -v
PYTHONPATH=src python3 -m unittest discover -s tests -p 'test_sizing.py' -v
```

The default state estimate assumes BF16 parameters and gradients, two FP32 Adam moments, and FP32
master weights. It reports 5,562,450,432 bytes of unsharded model state and a 695,306,304-byte
per-rank lower bound at world size 8. Activations, temporary buffers, allocator fragmentation,
collectives, compilation and data batches are deliberately excluded until measured.

## Static gate result

- [x] Configuration is a valid multiple of the eight-layer macro pattern.
- [x] Physical parameter estimate is within 5% of 350M.
- [x] Active and physical MoE parameters are reported separately.
- [x] State-memory assumptions and compute-proxy limitations are explicit.
- [x] `plan` and `m1-size-report` run without PyTorch.
- [x] PyTorch meta-device parameter count equals the 347,653,152 static estimate.
- [ ] BF16 single-GPU forward/backward completes on the target device.
- [ ] Target-GPU distributed smoke and exact governed resume pass.
- [ ] Dynamic storage cleanup and recovery soak pass.
- [ ] Target-hardware end-to-end throughput is better than the declared baseline.

## Immediate next gate

Qualify the 350M model on target CUDA hardware while running the storage lifecycle through a
durable-object archive and 24-hour recovery soak. Cleanup must continue to protect active leases,
pinned artifacts and the last recoverable checkpoint; all deletion must pass through a trash grace
period and an auditable manifest transition.

Current storage-GC implementation status:

- [x] Manifest registration with process locking and monotonically increasing generation;
- [x] Active lease, pin and recent recoverable checkpoint protection;
- [x] Soft/high/critical/hard watermarks and a fail-closed pause signal;
- [x] Dry-run plan bound to the exact manifest generation;
- [x] Checksum revalidation and atomic move into controlled trash;
- [x] Grace-period purge of tracked regular files only;
- [x] Rejection of unknown files, symlinks, broad roots and stale cleanup plans;
- [x] Incomplete checkpoint groups remain protected after their writing timeout expires;
- [x] DCP checkpoint writer registration and per-rank trainer/RNG state;
- [x] Training-loop periodic GC integration and hard-watermark stop signal;
- [x] Every DCP write requires a cross-rank preflight backed by real free-space resampling; a
  same-filesystem trash move is treated as pending reclamation, never as released capacity;
- [x] Atomic filesystem archive publish with per-object SHA-256 and full restore probe;
- [x] Whole-group atomic durable transition and competing-archiver lease rejection;
- [x] Independent bounded storage supervisor for asynchronous archive/GC operation;
- [x] Atomic per-cycle `running` heartbeat survives supervisor failure and preserves the last
  complete disk, archive, purge, cleanup and managed-state sample;
- [x] Soak telemetry aggregates peak disk use, archive lag, bytes archived/trashed/purged and final
  checkpoint-group states; full-duration success requires real trash and purge activity;
- [x] Long-running soak resumes only from a contract-matching `running` heartbeat, binds the prior
  report SHA-256, excludes unobserved downtime and prevents concurrent supervisors;
- [x] Every 24-hour soak cycle samples the atomic target-training heartbeat, enforces a 300-second
  maximum age, rejects stopped/config-drifted/regressing training before storage mutation, and
  binds the observed contract to the submitted target training report;
- [x] `m1-soak-supervise` makes training and storage one bounded failure domain: target-command
  preflight, new-heartbeat readiness, run-root locking, process-group peer termination, bounded
  completion wait, atomic joint evidence and final payload-digest binding are machine enforced;
- [x] Joint-owner crash recovery verifies old Linux process groups are gone, requires a new attempt
  directory under an unchanged workload contract, binds prior joint/storage SHA-256 chains and
  excludes unobserved downtime from formal qualification;
- [x] Heartbeat growth is bounded to 10,000 cycles; fresh runs cannot overwrite prior evidence;
- [x] Thirteen isolated fault drills cover corruption, source mutation, partial groups, competing
  archive leases, stale plans, hard watermarks, local loss, archive outage, GC restart and storage
  supervisor resume continuity, stale training-heartbeat rejection, joint peer termination and
  crash-resume continuity with live-orphan rejection;
- [x] Archived two-rank DCP restore and exact continuation against an uninterrupted control;
- [x] Abandoned DCP partial directories are atomically moved out of the checkpoint namespace,
  registered as stale `partial/writing` artifacts and moved to controlled trash by training GC;
- [ ] Independent production object-store evidence and 24-hour training/cleanup soak.

GC defaults to dry-run. Permanent space is released only when a prior trash move has passed the
configured grace period and `--purge-expired-trash` is used:

```bash
PYTHONPATH=src python3 -m tepid_h1.cli storage-gc --root /path/to/run-storage
PYTHONPATH=src python3 -m tepid_h1.cli storage-gc \
  --root /path/to/run-storage \
  --apply \
  --purge-expired-trash
```

## Sharded data gate result

- [x] Atomic little-endian uint32 token-shard writer with one EOS document separator.
- [x] Content-addressed manifest with size, token count and SHA-256 verification.
- [x] Manifest v2 separates tokenizer vocabulary from model embedding capacity and records each
  shard's maximum emitted token ID.
- [x] Source-file, audit-report, decontamination-report, tokenizer-report and tokenizer-artifact
  digests form one immutable lineage chain.
- [x] `m1-data-qualify` rejects unbound legacy manifests, reserved IDs, report mutation, source-list
  mismatch, contamination and any tokenizer selection other than the frozen 80K contract.
- [x] Multi-file decontamination streams training records without retaining corpus text or record
  IDs; detailed matches are capped at 1,000 while exact aggregate counts remain auditable.
- [x] Memory-mapped fixed-sequence reader that does not load the complete corpus into RAM.
- [x] Stateless deterministic shuffle from seed and epoch.
- [x] Disjoint rank allocation from global step, rank, world size and accumulation recipe.
- [x] Cursor state binds the manifest digest and reproduces the exact next batch after restart.
- [x] JSONL-to-shard streaming CLI refuses a non-empty destination and preserves unrelated files.

Example conversion:

```bash
PYTHONPATH=src python3 -m tepid_h1.cli token-shard-pack \
  --input /path/to/tokenized-00000.jsonl \
  --input /path/to/tokenized-00001.jsonl \
  --output-directory /path/to/packed-v1 \
  --corpus-id governed-corpus-v1 \
  --vocab-size 81920 \
  --eos-token-id 2 \
  --data-audit-report /path/to/data-audit.json \
  --tokenizer-benchmark-report /path/to/tokenizer-benchmark.json \
  --decontamination-report /path/to/decontamination.json
```

The decontamination report must declare streaming mode, retain at most 1,000 match details and keep
exact aggregate counts. The three reports are all-or-none at pack time. The selected tokenizer name, its 80,000-token
vocabulary and artifact SHA-256 are read from the benchmark report; `81920` remains the model
capacity. The same ordered JSONL inputs must be listed in the decontamination command. Once the
packed shards and reports have a verified durable copy, those larger source JSONL files may be
removed from training-local scratch without weakening the retained content-addressed evidence.

## Distributed runtime evidence

The implementation follows PyTorch's FSDP block-wrapping and Distributed Checkpoint state-dict
contracts:

- <https://docs.pytorch.org/docs/stable/fsdp.html>
- <https://docs.pytorch.org/tutorials/recipes/distributed_checkpoint_recipe.html>

Verified locally with PyTorch 2.7.1 CPU:

- [x] One-process DDP/Gloo forward, backward, clipping, optimizer and scheduler step;
- [x] Two-process DDP/Gloo with disjoint data and reduced global metrics;
- [x] DCP bundle containing model, optimizer, scheduler, cursor and per-rank RNG;
- [x] One-process save/restart/resume with exact loss and gradient-norm agreement against an
  uninterrupted two-step run;
- [x] Two-process save/restart/resume with both rank states restored;
- [x] Two-process checkpoint archive, independent restore and new-process resume with exact loss,
  gradient norm and token-count agreement against an uninterrupted control;
- [x] Active-parameter-matched Dense SDPA baseline supported by the same DDP/FSDP/DCP runtime;
- [x] Two-process Dense archive/restore resume agrees exactly with its uninterrupted control;
- [x] `m1-host-qualify` reproduces both architecture paths in six isolated torchrun launches,
  performs a real coordinated preemption before each resume, writes one machine-readable gate
  report and removes all temporary data/checkpoints by default;
- [x] Rank environments record node topology, accelerator identity, software versions and one
  canonical hardware signature for paired Dense/Hybrid evidence;
- [x] Runtime telemetry records setup/effective throughput, peak CUDA memory, declared-peak MFU
  proxy and checkpoint/archive/GC timing without changing exact recovery metrics;
- [x] Rank zero atomically replaces the training report with bounded `running` heartbeats after
  setup and each complete step, then with `failed_runtime_smoke` or the completed report;
- [x] Every accumulation loss and clipped gradient norm passes a cross-rank finite vote before
  backward or optimizer update, preventing a single bad rank from partially advancing the run;
- [x] Heartbeat publication failures are broadcast by rank zero so all ranks stop consistently;
- [x] `SIGTERM`, `SIGUSR1` or a shared request file is reduced across ranks after a complete step;
  a request forces checkpoint, optional archive and storage GC before publishing the full
  `preempted_runtime_smoke` report and returning exit code 75;
- [x] Both Hybrid and Dense two-process preemption reports resume from the archived DCP checkpoint
  and match the uninterrupted control exactly through the next optimizer step;
- [x] `--auto-resume` selects the newest checksum-valid checkpoint matching the training contract,
  world size and token manifest; corrupt newer candidates are reported and bounded rollback is
  allowed only to another verified candidate;
- [x] A distributed run-directory lock prevents concurrent writers from recovering or publishing
  checkpoints into the same managed root;
- [x] `m1-train-supervise` atomically records bounded attempts, restarts only a fresh
  `preempted_runtime_smoke` report with a published local checkpoint, and stops on ordinary failure,
  stale evidence, unsafe request paths or exhausted restart budget;
- [x] Hybrid and Dense host qualification each use one supervisor to connect preemption and
  auto-resume, proving the restart decision rather than launching recovery manually;
- [x] Every checkpoint file is registered as one protected GC group;
- [x] Every periodic, final and preemption checkpoint reserves a conservative model-sized write
  budget plus the hard-watermark free-space floor; insufficient capacity publishes a controlled
  storage-pause heartbeat;
- [x] Ruff passes for the M1 source surface and Mypy reports zero issues across 54 source files;
- [x] Full host regression: 550 tests passed, 8 environment-dependent tests skipped;
- [ ] 350M model instantiated under FSDP on CUDA;
- [ ] BF16 forward/backward and measured peak memory;
- [ ] Multi-node NCCL, node-loss recovery and target-hardware throughput.

CPU smoke command:

```bash
torchrun --standalone --nproc-per-node=2 -m tepid_h1.cli m1-train \
  --manifest /path/to/smoke-manifest.json \
  --run-directory /path/to/m1-smoke-run \
  --model-variant smoke \
  --strategy ddp \
  --backend gloo \
  --dtype float32 \
  --steps 2 \
  --total-steps 10 \
  --warmup-steps 2 \
  --sequence-length 7 \
  --micro-batch-size 1 \
  --gradient-accumulation-steps 1 \
  --checkpoint-every-steps 1 \
  --storage-gc-every-steps 1
```

The command is an orchestration test only. The 350M target run must use CUDA/NCCL/FSDP/BF16 and an
approved 81,920-token manifest, and it must keep `sequence_length + 1 <= 2048` until a production
global sparse-attention backend passes qualification.

Automated host qualification:

```bash
.venv/bin/tepid-h1 m1-host-qualify \
  --world-size 2 \
  --timeout-seconds 300 \
  --report docs/evidence/M1_HOST_QUALIFICATION.json
```

The command meta-instantiates both M1-width architectures, validates the M1-width Delta operator,
and runs supervised-preemption/auto-resume/uninterrupted two-process controls for Hybrid and Dense.
One restart supervisor joins the first two launches, persists both attempt reports, clears the
consumed request and allows exactly one restart. The command also restores the preemption checkpoint
from its checksum-verified archive and requires exact equality for step, loss, gradient norm,
trained tokens and learning rate. Each supervised run injects a stale partial checkpoint and
requires checkpoint-admission or periodic training GC to move the registered file to controlled
trash. All six bottom-level reports must contain complete rank topology, matching hardware
signatures, positive effective throughput and expected checkpoint/admission/archive/GC event
counts. The temporary workspace is removed unless `--keep-artifacts` is explicit. The latest CPU
evidence passed all host gates in 48.05 seconds and retained no workspace.

## Machine-readable runtime gate

`m1-gate-report` loads each evidence file fail-closed, records its absolute path and SHA-256, and
evaluates eight independent gates. A missing, malformed, short, CPU-only or dry-run report cannot be
promoted to target evidence. Dense and Hybrid target runs must each contain at least 100
Sequence-512 BF16 FSDP/NCCL steps, a durable restore-probed checkpoint archive, and world size two
or greater. Reports must share a qualification ID, code revision, token-manifest digest and exact
rank/GPU hardware signature. Both training reports must declare atomic heartbeat publication,
coordinated preemption checkpointing, verified automatic checkpoint selection, cross-rank
loss/gradient finite votes, pre-write disk admission and optimizer-step gating. Every successful
checkpoint write must have one passing admission record. Hybrid must exceed the matched
Dense baseline using effective tokens/s
that includes setup, checkpoint, archive and storage-GC time.

Generate the current status after each evidence update:

```bash
.venv/bin/tepid-h1 m1-gate-report \
  --host-report docs/evidence/M1_HOST_QUALIFICATION.json \
  --data-report /path/to/m1-data-qualification.json \
  --storage-drill-report /path/to/storage-fault-drills.json \
  --delta-report /path/to/delta-sequence-512.json \
  --dense-training-report /path/to/dense-training-report.json \
  --hybrid-training-report /path/to/hybrid-training-report.json \
  --storage-soak-report /path/to/storage-soak-report.json \
  --soak-supervisor-report /path/to/joint-soak-report.json \
  --report docs/evidence/M1_GATE_STATUS.json
```

The command returns `0` only for `GO`; `NO-GO` returns `5` after still writing the report. The
current CPU host has host qualification plus a thirteen-of-thirteen host-scope storage-drill report.
`docs/evidence/M1_GATE_STATUS.json` correctly remains `NO-GO`, with 1/8 gates passed. The
storage-drill gate records that both temporary roots share one filesystem device and therefore does
not promote host behavior evidence to target durable-storage evidence.

This runtime report is not the complete P2 exit review. Multi-node failure recovery, 8K/32K
quality and remaining attention/MoE kernel evidence remain required
by `docs/PRODUCTION_LLM_ROADMAP.md` and this tracker.

## Delta kernel evidence

- [x] Removed module/parameter construction from implicit recurrent-state initialization;
- [x] Compiler experiments reset Dynamo state and cannot contaminate later shape runs;
- [x] M1-width FP32 eager and Inductor forward/state/gradient/chunked comparisons pass on CPU;
- [x] Sequence-64 M1-width Inductor signal records 57.86-second first call, 5.5 MB cache and
  4.81x warmed operator speedup;
- [x] Pinned FLA 0.5.2 GDN-2 candidate matches the Tepid-H1 recurrence and preserves parameter
  names plus `[K,V]` state orientation;
- [x] FLA selection is wired through `m1-train`, FSDP model construction and the immutable resume
  contract, with explicit package/Triton/CUDA/precision eligibility checks and no eager fallback;
- [ ] Sequence-512 BF16 target-CUDA forward/backward, compile-memory and end-to-end speedup pass;
- [ ] FLA/Triton compiled-cache lifecycle and target-GPU compatibility matrix pass.

The current Inductor loop specialization is not connected as the 350M default trainer backend. FLA
GDN-2 is selectable only with `--delta-backend fla-gdn2` and remains non-default until target
qualification. The evidence and decision are recorded in `docs/M1_DELTA_KERNEL_REPORT.md` and ADR
0001.

## Operations

The executable launch, archival, cleanup, restore, hard-watermark and 24-hour acceptance procedures
are defined in `docs/M1_350M_RUNBOOK.md`. Short CPU and synthetic storage runs remain engineering
evidence only and cannot close the target-hardware or 24-hour gates.
