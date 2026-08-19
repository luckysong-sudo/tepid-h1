# M1 350M training and storage runbook

## 1. Scope

This runbook operates the M1 350M candidate through governed token loading, torchrun-based
DDP/FSDP training, distributed checkpoints, durable filesystem archival, dynamic local cleanup,
and exact resume.

It does not declare the M1 gate complete. CUDA/NCCL/FSDP qualification, an approved tokenizer and
corpus, optimized Delta/global-attention/MoE kernels, and a real 24-hour training soak remain
required.

## 2. Storage contract

Use physically independent storage trees:

| Variable | Purpose | Required property |
|---|---|---|
| `DATA_ROOT` | Immutable token shards and manifest | Read-only during training |
| `RUN_ROOT` | Checkpoints, logs, reports and GC manifest | Fast local/shared training storage |
| `ARCHIVE_ROOT` | Durable checkpoint objects | Separate mounted durable filesystem |

`ARCHIVE_ROOT` must not be equal to, below, or above `RUN_ROOT`. A local directory proves archive
protocol behavior only; production evidence requires a durable mounted volume or object-store
adapter with independent failure characteristics.

```bash
export DATA_ROOT=/datasets/tepid-h1/m1-tokenized-v1
export RUN_ROOT=/local-nvme/tepid-h1/m1-run-001
export ARCHIVE_ROOT=/mnt/durable-model-archive/tepid-h1
export ARCHIVE_NAMESPACE=m1-run-001
export DENSE_ARCHIVE_NAMESPACE="${ARCHIVE_NAMESPACE}-dense"
export HYBRID_ARCHIVE_NAMESPACE="${ARCHIVE_NAMESPACE}-hybrid"
export QUALIFICATION_ID=m1-paired-run-001
export CODE_REVISION="$(git rev-parse HEAD)"
export PEAK_FLOPS_PER_DEVICE=312000000000000
export CHECKPOINT_RESERVE_BYTES=0
export SOAK_TOTAL_STEPS=0
export DATA_AUDIT_REPORT=/path/to/data-audit.json
export TOKENIZER_REPORT=/path/to/tokenizer-benchmark.json
export DECONTAMINATION_REPORT=/path/to/decontamination.json
export DATA_QUALIFICATION_REPORT=/path/to/m1-data-qualification.json
```

`PEAK_FLOPS_PER_DEVICE` is the declared BF16 dense-tensor peak used only as the MFU denominator.
Record its vendor/specification source with the run; do not substitute boost-clock or sparse FLOPS.
Dense and Hybrid reports are comparable only when the qualification ID, code revision, data
manifest and automatically collected hardware signature all match.
`CHECKPOINT_RESERVE_BYTES=0` selects the conservative automatic checkpoint write estimate. Set a
positive override only when measured DCP peak-write evidence requires a larger value. The runtime
adds the filesystem's hard-watermark free-space floor to this value; the override cannot remove
that floor.
Set `SOAK_TOTAL_STEPS` from a measured target-hardware step time so Hybrid remains active for at
least 24 hours and completes no more than 30 minutes after the storage window. Leaving it at zero
causes the joint supervisor preflight to fail before allocating the model.

## 3. Preflight

Verify the code and model budget:

```bash
.venv/bin/ruff check src/tepid_h1
.venv/bin/mypy src
.venv/bin/python -m pytest -q
.venv/bin/tepid-h1 m1-size-report --world-size 8 --training-tokens 10000000000
```

Build and qualify the governed data before allocating GPUs. Every tokenized input JSONL must contain
`id`, `text` and `token_ids`; this lets the decontamination and packing passes bind the exact same
ordered files without creating a second full-size copy.

```bash
.venv/bin/tepid-h1 data-audit /path/to/data-inventory.json \
  --report "$DATA_AUDIT_REPORT"
.venv/bin/tepid-h1 decontaminate \
  --training /path/to/tokenized-00000.jsonl \
  --training /path/to/tokenized-00001.jsonl \
  --benchmark /path/to/held-out-benchmarks.jsonl \
  --max-reported-matches 1000 \
  --report "$DECONTAMINATION_REPORT"
.venv/bin/tepid-h1 tokenizer-benchmark \
  --corpus /path/to/tokenizer-eval-zh-en-code.jsonl \
  --candidate 64000=/path/to/tokenizer-64k.json \
  --candidate 80000=/path/to/tokenizer-80k.json \
  --candidate 96000=/path/to/tokenizer-96k.json \
  --report "$TOKENIZER_REPORT"
.venv/bin/tepid-h1 token-shard-pack \
  --input /path/to/tokenized-00000.jsonl \
  --input /path/to/tokenized-00001.jsonl \
  --output-directory "$DATA_ROOT" \
  --corpus-id m1-governed-v1 \
  --vocab-size 81920 \
  --eos-token-id 2 \
  --data-audit-report "$DATA_AUDIT_REPORT" \
  --tokenizer-benchmark-report "$TOKENIZER_REPORT" \
  --decontamination-report "$DECONTAMINATION_REPORT"
.venv/bin/tepid-h1 m1-data-qualify \
  --audit-report "$DATA_AUDIT_REPORT" \
  --tokenizer-report "$TOKENIZER_REPORT" \
  --decontamination-report "$DECONTAMINATION_REPORT" \
  --manifest "$DATA_ROOT/manifest.json" \
  --report "$DATA_QUALIFICATION_REPORT"
```

Training files are scanned once and are never accumulated in memory. The report retains no more
than 1,000 detailed matches but keeps exact training-record, contaminated-record, exact-match and
near-match totals. M1 qualification rejects non-streaming or unbounded decontamination reports.

The qualification must select the 80,000-token artifact while retaining 81,920 model embedding
rows. It verifies every packed-shard checksum and maximum token ID. After the report, manifest and
shards are copied to durable content-addressed storage and reverified, remove the source JSONL from
training-local scratch; keep the small reports and manifest for audit and exact resume.

Validate the governed token manifest without starting a model:

```bash
.venv/bin/tepid-h1 m1-train \
  --manifest "$DATA_ROOT/manifest.json" \
  --run-directory "$RUN_ROOT" \
  --qualification-id "$QUALIFICATION_ID" \
  --code-revision "$CODE_REVISION" \
  --peak-flops-per-device "$PEAK_FLOPS_PER_DEVICE" \
  --model-variant 350m \
  --strategy fsdp \
  --backend nccl \
  --dtype bfloat16 \
  --sequence-length 512 \
  --dry-run \
  --report "$RUN_ROOT/preflight.json"
```

Do not proceed when data qualification fails, model capacity differs from 81,920, tokenizer
vocabulary differs from 80,000, any shard checksum fails, a reserved ID is emitted, the sequence
length exceeds the qualified backend limit, or `m1-size-report` differs from the frozen 347,653,152
physical parameter count.

Reproduce the bounded CPU control-plane gate before requesting GPU capacity:

```bash
.venv/bin/tepid-h1 m1-host-qualify \
  --world-size 2 \
  --timeout-seconds 300 \
  --report docs/evidence/M1_HOST_QUALIFICATION.json
```

This performs six torchrun launches: coordinated preemption, automatic resume and uninterrupted
controls for both the Hybrid candidate and active-parameter-matched Dense baseline. It also
validates M1-width parameter counts on the meta device, M1-width Delta eager parity, archive
checksums, verified checkpoint discovery, stale-partial registration/GC and exact deterministic
training metrics. Temporary data, run directories, checkpoints and archives are deleted in a final
cleanup by default. Use `--keep-artifacts` only for isolated failure diagnosis; those artifacts are
not governed production training assets.

On the target CUDA image, install and verify the pinned Delta candidate before running Hybrid:

```bash
.venv/bin/pip install -e '.[dev,cuda-kernels]'
.venv/bin/tepid-h1 delta-kernel-status \
  --report "$RUN_ROOT/delta-kernel-status.json"
.venv/bin/tepid-h1 delta-validate \
  --candidate fla-gdn2 \
  --backend eager \
  --model-variant 350m \
  --device cuda \
  --dtype bfloat16 \
  --batch-size 1 \
  --sequence-length 512 \
  --iterations 20 \
  --target-device-label "${GPU_MODEL:?set GPU_MODEL}" \
  --report "$RUN_ROOT/delta-m1-cuda.json"
```

Do not start Hybrid training unless `delta-kernel-status` returns zero and the validation report has
`optimization_qualified: true`. Dense control training does not depend on this kernel.

## 4. Archive mode selection

Choose exactly one archive owner for a run.

### Mode A: training-loop archive

Use for short qualification jobs. Every checkpoint blocks until archive copy, checksum verification,
restore probe, and atomic durable transition finish.

Add these arguments to `m1-train`:

```bash
--archive-root "$ARCHIVE_ROOT" \
--archive-namespace "$ARCHIVE_NAMESPACE"
```

### Mode B: independent supervisor

Use for the 24-hour soak. A fresh qualification must use the joint command in section 5; it starts
training first, validates a new target heartbeat, and only then starts this storage service. The
low-level command below is retained for bounded engineering runs and operations recovery:

```bash
.venv/bin/tepid-h1 storage-supervise \
  --root "$RUN_ROOT" \
  --archive-root "$ARCHIVE_ROOT" \
  --archive-namespace "$HYBRID_ARCHIVE_NAMESPACE" \
  --duration-seconds 86400 \
  --poll-interval-seconds 60 \
  --training-report "$RUN_ROOT/training-report.json" \
  --training-heartbeat-timeout-seconds 300 \
  --apply \
  --purge-expired-trash \
  --report "$RUN_ROOT/storage-soak-report.json"
```

The supervisor archives complete checkpoint groups before cleanup. It never marks a partial group
durable, does not collect active leases or pinned files, retains recent recoverable groups, moves
files through controlled trash, and returns status `hard_watermark_pause_required` when cleanup
leaves the actual disk sample at or above the hard watermark. Moving a file to same-filesystem
trash does not release bytes and is never counted as immediate capacity recovery; only an expired,
tracked purge can increase usable space.

`--report` is an atomic heartbeat, not only a final output. Every cycle replaces it with a complete
`running` report containing disk use, archive lag, managed checkpoint states, bytes archived,
bytes moved to trash and bytes permanently purged. The same cycle samples the training report,
rejects a stale or non-running heartbeat, and binds its SHA-256, global step, manifest digest,
qualification ID, code revision and distributed recipe. A storage/archive/training-heartbeat
exception writes `failed` and returns exit code `5`. A requested duration of 86,400 seconds or more
also returns `5` unless `qualification_passed` is true; merely reaching the requested wall time is
insufficient.

The joint owner runs both children in isolated process groups, forwards interruption, terminates
the peer when either child fails, and atomically publishes `joint-soak-report.json`. It refuses a
second owner for the same run root and rejects a training command that also specifies
`--archive-root`. The final gate requires this report; two manually launched successful commands do
not prove failure propagation. While both children run, the owner refreshes the joint heartbeat at
least every 30 seconds or once per storage poll, whichever is sooner.

If the supervisor process is lost while the last atomic heartbeat is `running`, continue the same
soak with the identical command plus `--resume`. The resume path verifies run/archive roots,
namespace, duration, poll interval, cleanup flags, training-report path, heartbeat timeout and the
complete storage policy, then binds the previous report SHA-256 into the successor. Only elapsed
time already present in a complete heartbeat is retained; process downtime and the incomplete
polling interval are not counted.

```bash
.venv/bin/tepid-h1 storage-supervise \
  --root "$RUN_ROOT" \
  --archive-root "$ARCHIVE_ROOT" \
  --archive-namespace "$HYBRID_ARCHIVE_NAMESPACE" \
  --duration-seconds 86400 \
  --poll-interval-seconds 60 \
  --training-report "$RUN_ROOT/training-report.json" \
  --training-heartbeat-timeout-seconds 300 \
  --apply \
  --purge-expired-trash \
  --report "$RUN_ROOT/storage-soak-report.json" \
  --resume
```

A fresh run refuses to overwrite an existing report, and one run root permits only one active
storage supervisor. Resuming a `failed` or `hard_watermark_pause_required` report is allowed for
operations recovery but permanently marks that evidence ineligible for the 24-hour gate. Completed
reports cannot be resumed. The duration/poll configuration may record at most 10,000 cycles, which
bounds heartbeat growth; the default 60-second interval produces about 1,441 samples in 24 hours.
Qualification additionally requires at least two distinct training-report digests, non-regressing
global steps with observed advancement, and a maximum heartbeat age of 300 seconds. The poll
interval cannot exceed that timeout, so a qualifying day contains at least 289 observations. Size
the target training step budget so the report remains `running` for the complete soak; a completed
or stopped trainer fails the next storage cycle.
If the joint owner itself is lost while both child processes were recorded as running, first use the
cluster scheduler to terminate the old training and storage jobs. Relaunch the identical
`m1-soak-supervise` command with `--resume` and a new empty `--attempt-report-directory`; this
session path is the only permitted training-command difference. Resume verifies the recorded Linux
boot ID, PID, process-group ID and process start ticks and refuses to overwrite the prior report
while either old process group remains alive. It then binds both prior joint/storage report SHA-256
values, starts training with exact checkpoint auto-resume, waits for a non-regressing heartbeat and
passes `--resume` to storage. Unobserved owner downtime is excluded from the 24-hour duration.
Completed, normally failed, contract-drifted, termination-bearing or qualification-ineligible joint
reports cannot continue the formal window.

## 5. Target training launch

Run the Dense control first to qualify the platform while experimental kernels remain gated:

```bash
.venv/bin/tepid-h1 m1-train-supervise \
  --training-report "$RUN_ROOT-dense/training-report.json" \
  --report "$RUN_ROOT-dense/restart-supervisor.json" \
  --attempt-report-directory "$RUN_ROOT-dense/restart-attempts-$QUALIFICATION_ID" \
  --preemption-file "$RUN_ROOT-dense/preemption.request" \
  --max-preemption-restarts 3 \
  --restart-backoff-seconds 5 \
  -- \
.venv/bin/torchrun --standalone --nproc-per-node=8 -m tepid_h1.cli m1-train \
  --manifest "$DATA_ROOT/manifest.json" \
  --run-directory "$RUN_ROOT-dense" \
  --report "$RUN_ROOT-dense/training-report.json" \
  --architecture dense-baseline \
  --qualification-id "$QUALIFICATION_ID" \
  --code-revision "$CODE_REVISION" \
  --peak-flops-per-device "$PEAK_FLOPS_PER_DEVICE" \
  --model-variant 350m \
  --strategy fsdp \
  --backend nccl \
  --dtype bfloat16 \
  --steps 1000 \
  --total-steps 1000 \
  --warmup-steps 100 \
  --sequence-length 512 \
  --micro-batch-size 1 \
  --gradient-accumulation-steps 8 \
  --checkpoint-every-steps 10 \
  --storage-gc-every-steps 10 \
  --checkpoint-reserve-bytes "$CHECKPOINT_RESERVE_BYTES" \
  --archive-root "$ARCHIVE_ROOT" \
  --archive-namespace "$DENSE_ARCHIVE_NAMESPACE" \
  --preemption-file "$RUN_ROOT-dense/preemption.request" \
  --auto-resume
```

The Dense control has 318,538,784 physical parameters and is active-parameter matched to the hybrid
candidate. It does not close any Tepid-H1 architecture gate.

Example single-node eight-GPU hybrid qualification launch, permitted only after the Delta target
shape gate passes:

```bash
.venv/bin/tepid-h1 m1-soak-supervise \
  --root "$RUN_ROOT" \
  --archive-root "$ARCHIVE_ROOT" \
  --archive-namespace "$HYBRID_ARCHIVE_NAMESPACE" \
  --training-report "$RUN_ROOT/training-report.json" \
  --training-supervisor-report "$RUN_ROOT/restart-supervisor.json" \
  --storage-report "$RUN_ROOT/storage-soak-report.json" \
  --report "$RUN_ROOT/joint-soak-report.json" \
  --duration-seconds 86400 \
  --poll-interval-seconds 60 \
  --training-heartbeat-timeout-seconds 300 \
  --training-ready-timeout-seconds 600 \
  --post-storage-training-timeout-seconds 1800 \
  -- \
.venv/bin/tepid-h1 m1-train-supervise \
  --training-report "$RUN_ROOT/training-report.json" \
  --report "$RUN_ROOT/restart-supervisor.json" \
  --attempt-report-directory "$RUN_ROOT/restart-attempts-$QUALIFICATION_ID-session-1" \
  --preemption-file "$RUN_ROOT/preemption.request" \
  --max-preemption-restarts 3 \
  --restart-backoff-seconds 5 \
  -- \
.venv/bin/torchrun \
  --standalone \
  --nproc-per-node=8 \
  -m tepid_h1.cli m1-train \
  --manifest "$DATA_ROOT/manifest.json" \
  --run-directory "$RUN_ROOT" \
  --report "$RUN_ROOT/training-report.json" \
  --architecture hybrid \
  --delta-backend fla-gdn2 \
  --qualification-id "$QUALIFICATION_ID" \
  --code-revision "$CODE_REVISION" \
  --peak-flops-per-device "$PEAK_FLOPS_PER_DEVICE" \
  --model-variant 350m \
  --strategy fsdp \
  --backend nccl \
  --dtype bfloat16 \
  --steps "${SOAK_TOTAL_STEPS:?set SOAK_TOTAL_STEPS}" \
  --total-steps "${SOAK_TOTAL_STEPS:?set SOAK_TOTAL_STEPS}" \
  --warmup-steps 100 \
  --sequence-length 512 \
  --micro-batch-size 1 \
  --gradient-accumulation-steps 8 \
  --learning-rate 3e-4 \
  --checkpoint-every-steps 10 \
  --storage-gc-every-steps 10 \
  --checkpoint-reserve-bytes "$CHECKPOINT_RESERVE_BYTES" \
  --preemption-file "$RUN_ROOT/preemption.request" \
  --auto-resume
```

After a verified joint-owner loss, repeat that complete command with the same paths, workload and
timing options, add `--resume` before its separator, and change only the nested session directory:

```bash
  --post-storage-training-timeout-seconds 1800 \
  --resume \
  -- \
  .venv/bin/tepid-h1 m1-train-supervise \
  --attempt-report-directory "$RUN_ROOT/restart-attempts-$QUALIFICATION_ID-session-2" \
  # all remaining nested training arguments are byte-for-byte identical
```

The abbreviated block documents the changed arguments; execute the complete command, not this
fragment. Never delete or edit the running joint/storage reports before recovery.

For multi-node execution, provide torchrun rendezvous parameters managed by the cluster scheduler.
All nodes must see the same immutable manifest and checkpoint path. Record node count, GPU model,
driver, CUDA, NCCL, PyTorch, topology, mount options and git commit in the run evidence.

`--report` is an atomic training heartbeat. Rank zero writes `running` after setup and after every
fully completed step, including the latest loss, gradient norm, checkpoint and cleanup counts. A
coordinated runtime exception replaces it with `failed_runtime_smoke` and preserves the last
completed global step plus latest checkpoint. Successful completion replaces it with the full
training report. Loss and gradient finite checks are reduced across all ranks before backward or
optimizer update; any bad rank stops the complete job before a partial step can be committed.

Before every periodic, final or preemption checkpoint, rank zero purges only expired tracked trash,
plans reservation-driven cleanup, applies the manifest-bound trash move, purges again without
bypassing the grace period, and resamples the real filesystem. The write is admitted only when the
real free bytes meet the reservation and current use is below the hard watermark; the decision is
broadcast to every rank. Rejection publishes `storage_pause_required_runtime_smoke` and stops the
job without attempting DCP output. Required free space is the checkpoint write estimate plus enough
space to remain strictly below the hard watermark after the estimated write. With the default zero
override, the checkpoint write estimate is
`1.1 * (16 bytes * physical parameters) + 64 MiB`: 6,185,804,340 bytes for Hybrid and
5,673,391,463 bytes for Dense. Increase it when measured checkpoint temporary space is higher.

For planned scheduler preemption, atomically create the configured shared request file while every
rank still has enough grace time to finish one optimizer step plus checkpoint, archive and cleanup.
The same coordination also accepts `SIGTERM` or `SIGUSR1` delivered to trainer workers. After all
ranks observe a request, the runtime forces a checkpoint even when the periodic interval is not
due, publishes a full `preempted_runtime_smoke` report and exits with code 75. A torchrun launcher
may map the worker code to its own nonzero status, so automation must inspect the report status and
`preemption.checkpoint_published`, not only the launcher code. Remove the stale request file before
relaunching the same `--auto-resume` command. Automatic resume requires `--steps` to equal
`--total-steps`; after restart it trains only the remaining global steps. Rank zero selects the
newest bundle whose checksums, training contract, world size and token-manifest digest all match,
then broadcasts that decision. A corrupt newer candidate may roll back only to another verified
bundle and the rollback is recorded. A training-contract, world-size or manifest mismatch stops
immediately and preserves the candidate because it indicates a wrong launch or run directory. If
no structurally valid bundle exists, the job also fails closed.

Only one distributed job may hold a run directory. On restart, abandoned `.step-*.partial`
directories are atomically removed from the active checkpoint namespace, and every regular file is
registered as a stale `partial/writing` artifact. Existing storage TTL and watermark rules then move
those files through controlled trash; recovery never performs an untracked recursive delete. A
worker killed during a hung collective or after the scheduler grace period still recovers from the
preceding complete checkpoint.

The attempt-report directory must be new or empty. The supervisor atomically snapshots the final
training report from every attempt and refuses to use an unchanged report from a prior process. It
does not capture trainer stdout/stderr in memory; route process logs through the cluster logging
system. It restarts only after a nonzero launcher result plus a fresh preemption report whose local
checkpoint still exists. A normal training exception, missing checkpoint, unsafe request-file
symlink or invalid report stops with code 5. Exhausting the configured preemption restart budget
stops with code 75 so the external scheduler can make the next allocation decision.

## 6. Manual archive and restore

Archive one complete checkpoint group:

```bash
.venv/bin/tepid-h1 checkpoint-archive \
  --root "$RUN_ROOT" \
  --archive-root "$ARCHIVE_ROOT" \
  --archive-namespace "$HYBRID_ARCHIVE_NAMESPACE" \
  --checkpoint-group step-00000100 \
  --report "$RUN_ROOT/archive-step-00000100.json"
```

Restore into a path that does not already exist:

```bash
.venv/bin/tepid-h1 checkpoint-restore \
  --archive-root "$ARCHIVE_ROOT" \
  --archive-namespace "$HYBRID_ARCHIVE_NAMESPACE" \
  --checkpoint-group step-00000100 \
  --destination "$RUN_ROOT/restored/step-00000100" \
  --report "$RUN_ROOT/restore-step-00000100.json"
```

Resume with exactly the same model, optimizer, scheduler, data manifest, seed, world size and batch
contract:

```bash
.venv/bin/torchrun --standalone --nproc-per-node=8 -m tepid_h1.cli m1-train \
  --manifest "$DATA_ROOT/manifest.json" \
  --run-directory "$RUN_ROOT" \
  --resume-from "$RUN_ROOT/restored/step-00000100" \
  --architecture hybrid \
  --delta-backend fla-gdn2 \
  --qualification-id "$QUALIFICATION_ID" \
  --code-revision "$CODE_REVISION" \
  --peak-flops-per-device "$PEAK_FLOPS_PER_DEVICE" \
  --model-variant 350m \
  --strategy fsdp \
  --backend nccl \
  --dtype bfloat16 \
  --steps 10 \
  --total-steps 1000 \
  --warmup-steps 100 \
  --sequence-length 512 \
  --micro-batch-size 1 \
  --gradient-accumulation-steps 8
```

Changing world size is deliberately rejected by the current exact-resume contract. Elastic reshard
qualification is a later gate.

## 7. Manual cleanup

Always inspect a dry-run first:

```bash
.venv/bin/tepid-h1 storage-gc --root "$RUN_ROOT"
```

Apply the exact manifest-generation-bound plan and purge only expired tracked trash:

```bash
.venv/bin/tepid-h1 storage-gc \
  --root "$RUN_ROOT" \
  --apply \
  --purge-expired-trash
```

Never delete checkpoint files directly. Direct deletion breaks the storage manifest and invalidates
recovery evidence.

## 8. Required fault drills

Run all destructive drills in automatically-created child directories. For host implementation
evidence:

```bash
.venv/bin/tepid-h1 m1-storage-drill \
  --storage-label local-filesystem-host-qualification \
  --environment-scope host \
  --report docs/evidence/M1_STORAGE_FAULT_DRILLS.json
```

For target evidence, place the temporary workspace parents on separate scratch and durable-storage
mounts:

```bash
.venv/bin/tepid-h1 m1-storage-drill \
  --storage-label "$TARGET_STORAGE_LABEL" \
  --environment-scope target \
  --work-root "$LOCAL_SCRATCH_ROOT/qualification" \
  --archive-work-root "$ARCHIVE_ROOT/qualification" \
  --report "$RUN_ROOT/storage-fault-drills.json"
```

The command verifies filesystem device IDs and deletes only its newly-created workspaces. Do not
use `--keep-artifacts` for gate evidence. A `target` label on two paths backed by the same
filesystem remains ineligible in the aggregate report.

| Drill | Procedure | Pass condition |
|---|---|---|
| Archive corruption | Modify one archived object in an isolated test namespace | Verification and restore fail before durable use |
| Source mutation | Change a registered local file before archival | Archive fails and the group remains non-durable |
| Partial group | Leave one checkpoint file in `writing` | No member of the group is collected |
| Competing archiver | Start a second owner while the first lease is active | Second owner fails without lease takeover |
| Stale GC plan | Change pin/lease state after dry-run | Apply rejects the stale manifest generation |
| 95% watermark | Inject a hard-watermark snapshot with protected files | Supervisor requests controlled pause |
| Local loss | Archive, trash and purge an old local group | Full restore succeeds from archive |
| Process restart | Stop after checkpoint, restore, launch new torchrun processes | Next loss, gradient norm and sample order match control |
| Supervisor restart | Lose the storage supervisor after a `running` heartbeat | Resume binds the prior SHA-256 and excludes unobserved downtime |
| Stale training heartbeat | Freeze the trainer report before a storage cycle | Supervisor fails before archive, purge or cleanup mutation |
| Joint peer failure | Stop training after storage starts | Joint owner terminates the storage process group and writes failed evidence |
| Joint owner crash | Kill the joint owner while both isolated child groups remain active | Live-orphan resume is rejected without evidence overwrite; after both groups stop, a new session binds both prior SHA-256 values and completes |
| Archive unavailable | Make durable storage unavailable before upload | Training/supervisor fails closed; local recovery point remains |
| GC restart | Restart GC after permanent purge | Deleted state remains stable and deletion is not repeated |

Run destructive drills only in an isolated namespace. Keep the latest known-good checkpoint pinned
until both a local and an archived restore have passed.

## 9. 24-hour acceptance evidence

The storage gate closes only when all conditions hold:

- `storage-soak-report.json` records at least 86,400 elapsed seconds and
  `qualification_passed: true`;
- `joint-soak-report.json` records qualified completion, clean child exit codes, no forced peer
  termination, qualification-eligible session continuity, prior joint/storage SHA chains when
  resumed, and payload digests matching the submitted training and storage reports;
- every cycle contains a fresh `running` target-training heartbeat, at least two heartbeat digests
  are distinct, and the observed global step advances without regression;
- every durable transition has matching source/archive SHA-256 and a successful restore probe;
- at least one older local checkpoint group is purged and restored from archive;
- at least one hard-watermark fault causes a controlled pause without deleting the latest recovery
  point;
- no unknown, active, pinned, leased, partial, or unique recoverable artifact is deleted;
- post-resume loss, gradient norm and sample cursor match an uninterrupted control within the
  declared tolerance;
- disk use, bytes archived, bytes trashed, bytes purged, archive lag and checkpoint count are
  retained in the final stage report.

The final report's `telemetry` object must have one disk sample and one training-heartbeat sample per
cycle, a restore-probe count equal to its archive-receipt count, positive `archived_bytes`,
`trashed_bytes` and `purged_bytes`, a bounded heartbeat age, a progressed training-step range, and a
final managed-state snapshot. The heartbeat contract must exactly match the submitted target
training report. Preserve the heartbeat externally before restarting a failed supervisor; a
resumed process verifies and binds the last complete report and never counts unobserved downtime.

Short or synthetic runs are engineering evidence but do not satisfy this 24-hour gate.

## 10. Runtime GO/NO-GO report

Aggregate the immutable reports after the target runs and storage soak complete:

```bash
.venv/bin/tepid-h1 m1-gate-report \
  --host-report docs/evidence/M1_HOST_QUALIFICATION.json \
  --data-report "$DATA_QUALIFICATION_REPORT" \
  --delta-report "$RUN_ROOT/delta-sequence-512.json" \
  --dense-training-report "$RUN_ROOT-dense/training-report.json" \
  --hybrid-training-report "$RUN_ROOT/training-report.json" \
  --storage-soak-report "$RUN_ROOT/storage-soak-report.json" \
  --soak-supervisor-report "$RUN_ROOT/joint-soak-report.json" \
  --storage-drill-report "$RUN_ROOT/storage-fault-drills.json" \
  --report "$RUN_ROOT/m1-runtime-gate.json"
```

The command exits with code `5` for `NO-GO` but writes the complete report first. It requires
content-addressed data lineage, target CUDA FLA numerical and operator-speed evidence, at least
100 matched Sequence-512 Dense and Hybrid FSDP steps, positive Hybrid/Dense end-to-end throughput,
and a real 86,400-second storage run containing archive restore probes plus actual trash and purge
activity plus a fresh, advancing target-training heartbeat in every cycle. The separate
target-storage report must pass all thirteen drills without retained workspaces. The joint report
must bind the exact final Hybrid and storage report payloads and prove training readiness before
storage startup.
Both training reports must carry the machine-checked atomic-heartbeat, coordinated-preemption,
verified automatic-checkpoint-selection, pre-write storage-admission, cross-rank finite-vote and
optimizer-step gating contract. Every admission record must pass and its count must equal the
checkpoint-write count.
Do not override the report or its exit code manually.

Both training reports must reference the manifest digest from the passed data report. This command
closes the machine-enforced data/runtime/storage subset. The full P2 review must also attach
multi-node recovery, long-context/domain quality and the remaining kernel qualification reports
required by the roadmap.

## 11. Current limitations

- The filesystem backend assumes durable storage is exposed as a mounted filesystem; native S3/GCS
  multipart upload, versioning and credential handling are not implemented.
- Training-loop archival is synchronous. Use the independent supervisor for long runs.
- Current exact resume requires identical world size and distributed recipe.
- This host has CPU-only PyTorch, so the documented CUDA/FSDP commands have not been executed here.
- The global sparse attention slot remains reference-only and limits the training sequence contract
  to `sequence_length + 1 <= 2048`.
- FLA GDN-2 is integrated as a selectable production candidate but has not run on this CPU-only
  host. The Inductor loop remains non-default; see `docs/M1_DELTA_KERNEL_REPORT.md`.
