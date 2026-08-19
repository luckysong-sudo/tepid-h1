from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import TepidH1Config
from .data import (
    audit_inventory,
    benchmark_candidate,
    check_paired_corpus_isolation,
    compare_corpora_streaming,
    iter_text_records,
    load_corpus,
    load_inventory,
    load_text_records,
    pack_jsonl_token_corpus,
    select_candidate,
    summarize_paired_corpus,
)
from .data.decontamination import file_sha256
from .data.tokenizer_benchmark import corpus_digest
from .distributed import DistributedTrainingConfig
from .evaluation import (
    generate_retrieval_suite,
    load_answer_key,
    load_predictions,
    score_retrieval,
    write_retrieval_suite,
)
from .sizing import hybrid_parameter_estimate, m1_350m_readiness_report
from .storage import (
    DiskSnapshot,
    FilesystemCheckpointArchive,
    StorageLifecycleManager,
    run_storage_supervisor,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tepid-h1")
    subparsers = parser.add_subparsers(dest="command", required=True)
    # Version command
    parser.add_argument("--version", action="version", version="%(prog)s 0.2.0")
    plan = subparsers.add_parser("plan", help="print the macro-block layer plan")
    plan.add_argument(
        "--variant",
        choices=("prototype", "350m", "reference"),
        default="prototype",
    )
    audit = subparsers.add_parser("data-audit", help="audit an M0 data inventory")
    audit.add_argument("inventory", type=Path)
    audit.add_argument("--report", type=Path)
    decontamination = subparsers.add_parser(
        "decontaminate",
        help="compare training JSONL against a held-out benchmark JSONL",
    )
    decontamination.add_argument("--training", type=Path, action="append", required=True)
    decontamination.add_argument("--benchmark", type=Path, required=True)
    decontamination.add_argument("--ngram-size", type=int, default=5)
    decontamination.add_argument("--threshold", type=float, default=0.8)
    decontamination.add_argument("--max-reported-matches", type=int, default=1_000)
    decontamination.add_argument("--report", type=Path)
    tokenizer = subparsers.add_parser(
        "tokenizer-benchmark",
        help="compare 64K, 80K and 96K tokenizers on a zh/en/code JSONL corpus",
    )
    tokenizer.add_argument("--corpus", type=Path, required=True)
    tokenizer.add_argument(
        "--candidate",
        action="append",
        required=True,
        metavar="VOCAB_SIZE=TOKENIZER_JSON",
        help="repeat exactly three times for 64000, 80000 and 96000",
    )
    tokenizer.add_argument("--report", type=Path)
    training = subparsers.add_parser(
        "train-smoke",
        help="run a tiny deterministic causal-LM training loop",
    )
    training.add_argument("--steps", type=int, default=1)
    training.add_argument("--batch-size", type=int, default=1)
    training.add_argument("--sequence-length", type=int, default=8)
    training.add_argument("--learning-rate", type=float, default=1e-3)
    training.add_argument("--weight-decay", type=float, default=0.1)
    training.add_argument("--adam-beta1", type=float, default=0.9)
    training.add_argument("--adam-beta2", type=float, default=0.95)
    training.add_argument("--adam-epsilon", type=float, default=1e-8)
    training.add_argument("--max-gradient-norm", type=float, default=1.0)
    training.add_argument("--warmup-steps", type=int, default=2)
    training.add_argument("--total-steps", type=int, default=10)
    training.add_argument("--min-lr-ratio", type=float, default=0.1)
    training.add_argument("--seed", type=int, default=17)
    training.add_argument("--checkpoint", type=Path)
    training.add_argument("--resume", action="store_true")
    training.add_argument("--corpus", type=Path)
    training.add_argument("--validation-corpus", type=Path)
    training.add_argument("--validation-steps", type=int, default=3)
    training.add_argument("--inventory", type=Path)
    training.add_argument("--report", type=Path)
    retrieval_generate = subparsers.add_parser(
        "retrieval-generate",
        help="generate deterministic 8K/32K exact-retrieval cases",
    )
    retrieval_generate.add_argument("--prompts", type=Path, required=True)
    retrieval_generate.add_argument("--answers", type=Path, required=True)
    retrieval_generate.add_argument(
        "--length",
        type=int,
        action="append",
        dest="lengths",
    )
    retrieval_generate.add_argument(
        "--position",
        type=float,
        action="append",
        dest="positions",
    )
    retrieval_generate.add_argument("--seed", type=int, default=41)
    retrieval_score = subparsers.add_parser(
        "retrieval-score",
        help="score exact retrieval predictions against a separate answer key",
    )
    retrieval_score.add_argument("--answers", type=Path, required=True)
    retrieval_score.add_argument("--predictions", type=Path, required=True)
    retrieval_score.add_argument("--minimum-accuracy", type=float, default=1.0)
    retrieval_score.add_argument("--report", type=Path)
    baseline = subparsers.add_parser(
        "baseline-report",
        help="report an active-parameter-matched Transformer baseline",
    )
    baseline.add_argument(
        "--variant",
        choices=("smoke", "prototype", "350m", "reference"),
        default="prototype",
    )
    m1_sizing = subparsers.add_parser(
        "m1-size-report",
        help="report the static M1 350M parameter, state-memory and compute budget",
    )
    m1_sizing.add_argument("--world-size", type=int, default=8)
    m1_sizing.add_argument("--training-tokens", type=int, default=10_000_000_000)
    m1_sizing.add_argument("--report", type=Path)
    token_pack = subparsers.add_parser(
        "token-shard-pack",
        help="stream pre-tokenized JSONL files into immutable uint32 token shards",
    )
    token_pack.add_argument("--input", type=Path, action="append", required=True)
    token_pack.add_argument("--output-directory", type=Path, required=True)
    token_pack.add_argument("--corpus-id", required=True)
    token_pack.add_argument("--vocab-size", type=int, required=True)
    token_pack.add_argument("--eos-token-id", type=int, required=True)
    token_pack.add_argument("--manifest-name", default="manifest.json")
    token_pack.add_argument("--data-audit-report", type=Path)
    token_pack.add_argument("--tokenizer-benchmark-report", type=Path)
    token_pack.add_argument("--decontamination-report", type=Path)
    storage_gc = subparsers.add_parser(
        "storage-gc",
        help="plan or apply manifest-governed two-phase training artifact cleanup",
    )
    storage_gc.add_argument("--root", type=Path, required=True)
    storage_gc.add_argument("--apply", action="store_true")
    storage_gc.add_argument("--purge-expired-trash", action="store_true")
    checkpoint_archive = subparsers.add_parser(
        "checkpoint-archive",
        help="atomically archive and restore-probe one governed checkpoint group",
    )
    checkpoint_archive.add_argument("--root", type=Path, required=True)
    checkpoint_archive.add_argument("--archive-root", type=Path, required=True)
    checkpoint_archive.add_argument("--checkpoint-group", required=True)
    checkpoint_archive.add_argument(
        "--archive-namespace",
        "--namespace",
        dest="namespace",
        default="m1",
    )
    checkpoint_archive.add_argument("--report", type=Path)
    checkpoint_restore = subparsers.add_parser(
        "checkpoint-restore",
        help="verify and restore an archived checkpoint group",
    )
    checkpoint_restore.add_argument("--archive-root", type=Path, required=True)
    checkpoint_restore.add_argument("--checkpoint-group", required=True)
    checkpoint_restore.add_argument("--destination", type=Path, required=True)
    checkpoint_restore.add_argument(
        "--archive-namespace",
        "--namespace",
        dest="namespace",
        default="m1",
    )
    checkpoint_restore.add_argument("--report", type=Path)
    storage_supervise = subparsers.add_parser(
        "storage-supervise",
        help="archive checkpoints and run governed GC for a bounded soak window",
    )
    storage_supervise.add_argument("--root", type=Path, required=True)
    storage_supervise.add_argument("--archive-root", type=Path, required=True)
    storage_supervise.add_argument(
        "--archive-namespace",
        "--namespace",
        dest="namespace",
        default="m1",
    )
    storage_supervise.add_argument("--duration-seconds", type=float, default=86400.0)
    storage_supervise.add_argument("--poll-interval-seconds", type=float, default=60.0)
    storage_supervise.add_argument("--apply", action="store_true")
    storage_supervise.add_argument("--purge-expired-trash", action="store_true")
    storage_supervise.add_argument("--report", type=Path)
    storage_supervise.add_argument(
        "--training-report",
        type=Path,
        help="atomic m1-train runtime report sampled during every storage cycle",
    )
    storage_supervise.add_argument(
        "--training-heartbeat-timeout-seconds",
        type=float,
        default=300.0,
    )
    storage_supervise.add_argument(
        "--resume",
        action="store_true",
        help="continue a contract-matching incomplete heartbeat without counting downtime",
    )
    soak_supervise = subparsers.add_parser(
        "m1-soak-supervise",
        help="jointly supervise target training and the independent storage soak",
    )
    soak_supervise.add_argument("--root", type=Path, required=True)
    soak_supervise.add_argument("--archive-root", type=Path, required=True)
    soak_supervise.add_argument("--archive-namespace", default="m1")
    soak_supervise.add_argument("--training-report", type=Path, required=True)
    soak_supervise.add_argument(
        "--training-supervisor-report",
        type=Path,
        required=True,
    )
    soak_supervise.add_argument("--storage-report", type=Path, required=True)
    soak_supervise.add_argument("--report", type=Path, required=True)
    soak_supervise.add_argument("--duration-seconds", type=float, default=86400.0)
    soak_supervise.add_argument("--poll-interval-seconds", type=float, default=60.0)
    soak_supervise.add_argument(
        "--training-heartbeat-timeout-seconds",
        type=float,
        default=300.0,
    )
    soak_supervise.add_argument(
        "--training-ready-timeout-seconds",
        type=float,
        default=600.0,
    )
    soak_supervise.add_argument("--monitor-interval-seconds", type=float, default=1.0)
    soak_supervise.add_argument(
        "--coincident-exit-grace-seconds",
        type=float,
        default=5.0,
    )
    soak_supervise.add_argument(
        "--post-storage-training-timeout-seconds",
        type=float,
        default=1800.0,
    )
    soak_supervise.add_argument("--shutdown-grace-seconds", type=float, default=30.0)
    soak_supervise.add_argument(
        "--resume",
        action="store_true",
        help=(
            "continue a contract-matching joint soak after verified prior process-group exit"
        ),
    )
    soak_supervise.add_argument("training_command", nargs=argparse.REMAINDER)
    m1_train = subparsers.add_parser(
        "m1-train",
        help="run the governed M1 model under torchrun with DDP or FSDP",
    )
    m1_train.add_argument("--manifest", type=Path, required=True)
    m1_train.add_argument("--run-directory", type=Path)
    resume = m1_train.add_mutually_exclusive_group()
    resume.add_argument("--resume-from", type=Path)
    resume.add_argument("--auto-resume", action="store_true")
    m1_train.add_argument("--report", type=Path)
    m1_train.add_argument(
        "--architecture",
        choices=("hybrid", "dense-baseline"),
        default="hybrid",
    )
    m1_train.add_argument(
        "--delta-backend",
        choices=("eager", "fla-gdn2"),
        default="eager",
    )
    m1_train.add_argument("--qualification-id")
    m1_train.add_argument("--code-revision")
    m1_train.add_argument("--peak-flops-per-device", type=float)
    m1_train.add_argument("--model-variant", choices=("smoke", "350m"), default="350m")
    m1_train.add_argument("--strategy", choices=("ddp", "fsdp"), default="fsdp")
    m1_train.add_argument("--backend", choices=("auto", "gloo", "nccl"), default="auto")
    m1_train.add_argument("--dtype", choices=("float32", "bfloat16"), default="bfloat16")
    m1_train.add_argument("--steps", type=int, default=10)
    m1_train.add_argument("--total-steps", type=int, default=1000)
    m1_train.add_argument("--warmup-steps", type=int, default=100)
    m1_train.add_argument("--sequence-length", type=int, default=512)
    m1_train.add_argument("--micro-batch-size", type=int, default=1)
    m1_train.add_argument("--gradient-accumulation-steps", type=int, default=8)
    m1_train.add_argument("--learning-rate", type=float, default=3e-4)
    m1_train.add_argument("--min-lr-ratio", type=float, default=0.1)
    m1_train.add_argument("--weight-decay", type=float, default=0.1)
    m1_train.add_argument("--adam-beta1", type=float, default=0.9)
    m1_train.add_argument("--adam-beta2", type=float, default=0.95)
    m1_train.add_argument("--adam-epsilon", type=float, default=1e-8)
    m1_train.add_argument("--max-gradient-norm", type=float, default=1.0)
    m1_train.add_argument("--seed", type=int, default=17)
    m1_train.add_argument("--process-group-timeout-seconds", type=int, default=1800)
    m1_train.add_argument("--checkpoint-every-steps", type=int, default=10)
    m1_train.add_argument("--storage-gc-every-steps", type=int, default=10)
    m1_train.add_argument(
        "--checkpoint-reserve-bytes",
        type=int,
        default=0,
        help="free-space requirement before DCP write; zero uses the conservative model estimate",
    )
    m1_train.add_argument("--archive-root", type=Path)
    m1_train.add_argument("--archive-namespace", default="m1")
    m1_train.add_argument("--preemption-file", type=Path)
    m1_train.add_argument("--dry-run", action="store_true")
    training_supervisor = subparsers.add_parser(
        "m1-train-supervise",
        help="restart a governed auto-resume torchrun command after verified preemption",
    )
    training_supervisor.add_argument("--training-report", type=Path, required=True)
    training_supervisor.add_argument("--report", type=Path, required=True)
    training_supervisor.add_argument(
        "--attempt-report-directory",
        type=Path,
        required=True,
    )
    training_supervisor.add_argument("--preemption-file", type=Path)
    training_supervisor.add_argument("--max-preemption-restarts", type=int, default=3)
    training_supervisor.add_argument("--restart-backoff-seconds", type=float, default=5.0)
    training_supervisor.add_argument("training_command", nargs=argparse.REMAINDER)
    delta_validation = subparsers.add_parser(
        "delta-validate",
        help="qualify a compiled Delta backend against the correctness reference",
    )
    delta_validation.add_argument(
        "--candidate",
        choices=("eager", "fla-gdn2"),
        default="eager",
    )
    delta_validation.add_argument("--backend", choices=("eager", "inductor"), default="eager")
    delta_validation.add_argument(
        "--model-variant",
        choices=("smoke", "350m"),
        default="smoke",
    )
    delta_validation.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    delta_validation.add_argument(
        "--dtype",
        choices=("float32", "bfloat16", "float16"),
        default="float32",
    )
    delta_validation.add_argument("--batch-size", type=int, default=1)
    delta_validation.add_argument("--sequence-length", type=int, default=4)
    delta_validation.add_argument("--iterations", type=int, default=3)
    delta_validation.add_argument("--seed", type=int, default=71)
    delta_validation.add_argument("--target-device-label")
    delta_validation.add_argument("--skip-gradients", action="store_true")
    delta_validation.add_argument("--report", type=Path)
    delta_kernel_status = subparsers.add_parser(
        "delta-kernel-status",
        help="report fail-closed FLA GDN-2 dependency and device eligibility",
    )
    delta_kernel_status.add_argument("--report", type=Path)
    host_qualification = subparsers.add_parser(
        "m1-host-qualify",
        help="run bounded CPU host, archive and exact-recovery qualification",
    )
    host_qualification.add_argument("--world-size", type=int, default=2)
    host_qualification.add_argument("--sequence-length", type=int, default=7)
    host_qualification.add_argument("--timeout-seconds", type=int, default=300)
    host_qualification.add_argument("--work-root", type=Path)
    host_qualification.add_argument("--include-delta-inductor", action="store_true")
    host_qualification.add_argument("--keep-artifacts", action="store_true")
    host_qualification.add_argument("--dry-run", action="store_true")
    host_qualification.add_argument("--report", type=Path)
    data_qualification = subparsers.add_parser(
        "m1-data-qualify",
        help="qualify and bind M1 audit, tokenizer, decontamination and token-shard evidence",
    )
    data_qualification.add_argument("--audit-report", type=Path, required=True)
    data_qualification.add_argument("--tokenizer-report", type=Path, required=True)
    data_qualification.add_argument("--decontamination-report", type=Path, required=True)
    data_qualification.add_argument("--manifest", type=Path, required=True)
    data_qualification.add_argument("--report", type=Path, required=True)
    gate_report = subparsers.add_parser(
        "m1-gate-report",
        help="aggregate M1 evidence into one fail-closed GO/NO-GO decision",
    )
    gate_report.add_argument("--host-report", type=Path, required=True)
    gate_report.add_argument("--data-report", type=Path)
    gate_report.add_argument("--delta-report", type=Path)
    gate_report.add_argument("--dense-training-report", type=Path)
    gate_report.add_argument("--hybrid-training-report", type=Path)
    gate_report.add_argument("--storage-soak-report", type=Path)
    gate_report.add_argument("--soak-supervisor-report", type=Path)
    gate_report.add_argument("--storage-drill-report", type=Path)
    gate_report.add_argument("--report", type=Path, required=True)
    storage_drill = subparsers.add_parser(
        "m1-storage-drill",
        help="run isolated destructive M1 checkpoint-storage fault drills",
    )
    storage_drill.add_argument("--storage-label", required=True)
    storage_drill.add_argument(
        "--environment-scope",
        choices=("host", "target"),
        default="host",
    )
    storage_drill.add_argument("--work-root", type=Path)
    storage_drill.add_argument("--archive-work-root", type=Path)
    storage_drill.add_argument("--keep-artifacts", action="store_true")
    storage_drill.add_argument("--report", type=Path, required=True)
    moe_balance = subparsers.add_parser(
        "moe-balance-report",
        help="report smoke-model MoE routing balance",
    )
    moe_balance.add_argument("--batch-size", type=int, default=1)
    moe_balance.add_argument("--sequence-length", type=int, default=8)
    moe_balance.add_argument("--steps", type=int, default=1)
    moe_balance.add_argument("--seed", type=int, default=97)
    moe_balance.add_argument("--max-load-cv", type=float, default=0.25)
    moe_balance.add_argument("--report", type=Path)
    comparison = subparsers.add_parser(
        "compare-smoke",
        help="train hybrid and matched baseline on identical governed or random-token batches",
    )
    comparison.add_argument("--steps", type=int, default=2)
    comparison.add_argument("--trials", type=int, default=1)
    comparison.add_argument("--batch-size", type=int, default=1)
    comparison.add_argument("--sequence-length", type=int, default=8)
    comparison.add_argument("--learning-rate", type=float, default=1e-3)
    comparison.add_argument("--max-gradient-norm", type=float, default=1.0)
    comparison.add_argument("--seed", type=int, default=37)
    comparison.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    comparison.add_argument(
        "--dtype",
        choices=("float32", "bfloat16", "float16"),
        default="float32",
    )
    comparison.add_argument("--corpus", type=Path)
    comparison.add_argument("--inventory", type=Path)
    comparison.add_argument("--report", type=Path)
    corpus_stats = subparsers.add_parser(
        "corpus-stats",
        help="summarize a governed paired-corpus JSONL file",
    )
    corpus_stats.add_argument("corpus", type=Path)
    corpus_stats.add_argument("--report", type=Path)
    corpus_compare = subparsers.add_parser(
        "corpus-compare",
        help="check isolation between paired training and validation corpora",
    )
    corpus_compare.add_argument("training", type=Path)
    corpus_compare.add_argument("validation", type=Path)
    corpus_compare.add_argument("--report", type=Path)
    return parser


def _write_payload(payload: dict[str, Any], report: Path | None) -> None:
    rendered = json.dumps(payload, ensure_ascii=False, indent=2)
    if report is not None:
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(f"{rendered}\n", encoding="utf-8")
    print(rendered)


def _load_tokenizer(path: Path) -> Any:
    try:
        from tokenizers import Tokenizer
    except ImportError as error:
        raise RuntimeError(
            "tokenizer-benchmark requires: pip install -e '.[tokenizer-eval]'"
        ) from error
    return Tokenizer.from_file(str(path))


def _parse_candidate(value: str) -> tuple[int, Path]:
    size, separator, path = value.partition("=")
    if not separator:
        raise ValueError("candidate must use VOCAB_SIZE=TOKENIZER_JSON format")
    try:
        vocab_size = int(size)
    except ValueError as error:
        raise ValueError(f"invalid candidate vocab size: {size!r}") from error
    return vocab_size, Path(path)


def main() -> int:
    args = build_parser().parse_args()
    if args.command == "plan":
        variants = {
            "prototype": TepidH1Config.prototype,
            "350m": TepidH1Config.m1_350m,
            "reference": TepidH1Config.reference_28b_a7b,
        }
        config = variants[args.variant]()
        payload: dict[str, Any] = {
            "config": config.to_dict(),
            "module_counts": config.module_counts(),
            "parameters": hybrid_parameter_estimate(config),
            "layers": [
                {
                    "index": layer.index + 1,
                    "macro_block": layer.macro_block + 1,
                    "sequence": layer.sequence.value,
                    "channel": layer.channel.value,
                }
                for layer in config.layer_plan
            ],
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0
    if args.command == "m1-size-report":
        payload = m1_350m_readiness_report(
            world_size=args.world_size,
            training_tokens=args.training_tokens,
        )
        _write_payload(payload, args.report)
        return 0
    if args.command == "m1-host-qualify":
        from .qualification import (
            M1HostQualificationConfig,
            m1_host_qualification_plan,
            run_m1_host_qualification,
        )

        qualification_config = M1HostQualificationConfig(
            world_size=args.world_size,
            sequence_length=args.sequence_length,
            timeout_seconds=args.timeout_seconds,
            include_delta_inductor=args.include_delta_inductor,
            keep_artifacts=args.keep_artifacts,
        )
        payload = (
            m1_host_qualification_plan(qualification_config)
            if args.dry_run
            else run_m1_host_qualification(
                qualification_config,
                work_root=args.work_root,
            )
        )
        _write_payload(payload, args.report)
        return 0 if args.dry_run or payload["passed"] else 5
    if args.command == "m1-gate-report":
        from .qualification import build_m1_gate_report

        payload = build_m1_gate_report(
            host_report_path=args.host_report,
            data_report_path=args.data_report,
            delta_report_path=args.delta_report,
            dense_training_report_path=args.dense_training_report,
            hybrid_training_report_path=args.hybrid_training_report,
            storage_soak_report_path=args.storage_soak_report,
            soak_supervisor_report_path=args.soak_supervisor_report,
            storage_drill_report_path=args.storage_drill_report,
        )
        _write_payload(payload, args.report)
        return 0 if payload["passed"] else 5
    if args.command == "m1-data-qualify":
        from .qualification import build_m1_data_qualification_report

        payload = build_m1_data_qualification_report(
            audit_report_path=args.audit_report,
            tokenizer_report_path=args.tokenizer_report,
            decontamination_report_path=args.decontamination_report,
            manifest_path=args.manifest,
        )
        _write_payload(payload, args.report)
        return 0 if payload["passed"] else 5
    if args.command == "m1-storage-drill":
        from .qualification import (
            StorageFaultQualificationConfig,
            run_storage_fault_qualification,
        )

        payload = run_storage_fault_qualification(
            StorageFaultQualificationConfig(
                storage_label=args.storage_label,
                environment_scope=args.environment_scope,
                keep_artifacts=args.keep_artifacts,
            ),
            work_root=args.work_root,
            archive_work_root=args.archive_work_root,
        )
        _write_payload(payload, args.report)
        return 0 if payload["passed"] else 5
    if args.command == "delta-kernel-status":
        from .kernels import fla_gdn2_status

        status = fla_gdn2_status().to_dict()
        payload = {
            "schema_version": 1,
            "kernel": "fla-gdn2",
            **status,
        }
        _write_payload(payload, args.report)
        return 0 if status["eligible"] else 5
    if args.command == "token-shard-pack":
        governance_reports = (
            args.data_audit_report,
            args.tokenizer_benchmark_report,
            args.decontamination_report,
        )
        if any(path is not None for path in governance_reports) and not all(
            path is not None for path in governance_reports
        ):
            raise ValueError(
                "governed packing requires data-audit, tokenizer-benchmark and "
                "decontamination reports together"
            )
        tokenizer_vocab_size = args.vocab_size
        tokenizer_name = None
        tokenizer_sha256 = None
        report_sha256s: tuple[str | None, str | None, str | None] = (None, None, None)
        if all(path is not None for path in governance_reports):
            tokenizer_report_path = args.tokenizer_benchmark_report
            assert tokenizer_report_path is not None
            tokenizer_report = json.loads(tokenizer_report_path.read_text(encoding="utf-8"))
            selection = tokenizer_report.get("selection", {})
            tokenizer_name = selection.get("selected")
            tokenizer_vocab_size = selection.get("selected_vocab_size")
            selected = [
                candidate
                for candidate in tokenizer_report.get("candidates", [])
                if candidate.get("name") == tokenizer_name
                and candidate.get("vocab_size") == tokenizer_vocab_size
            ]
            if len(selected) != 1:
                raise ValueError("tokenizer report does not contain exactly one selected candidate")
            tokenizer_sha256 = selected[0].get("tokenizer_sha256")
            report_sha256s = tuple(
                file_sha256(path) if path is not None else None for path in governance_reports
            )  # type: ignore[assignment]
        manifest = pack_jsonl_token_corpus(
            args.input,
            args.output_directory,
            corpus_id=args.corpus_id,
            vocab_size=args.vocab_size,
            eos_token_id=args.eos_token_id,
            manifest_name=args.manifest_name,
            tokenizer_vocab_size=tokenizer_vocab_size,
            tokenizer_name=tokenizer_name,
            tokenizer_sha256=tokenizer_sha256,
            data_audit_report_sha256=report_sha256s[0],
            tokenizer_benchmark_report_sha256=report_sha256s[1],
            decontamination_report_sha256=report_sha256s[2],
        )
        _write_payload(manifest.to_dict(), None)
        return 0
    if args.command == "checkpoint-archive":
        manager = StorageLifecycleManager(args.root)
        archive = FilesystemCheckpointArchive(
            args.archive_root,
            namespace=args.namespace,
        )
        receipt = archive.archive_checkpoint_group(manager, args.checkpoint_group)
        _write_payload(receipt.to_dict(), args.report)
        return 0
    if args.command == "checkpoint-restore":
        archive = FilesystemCheckpointArchive(
            args.archive_root,
            namespace=args.namespace,
        )
        receipt = archive.restore_checkpoint_group(
            args.checkpoint_group,
            args.destination,
        )
        _write_payload(
            {
                **receipt.to_dict(),
                "restored_to": str(args.destination.resolve()),
            },
            args.report,
        )
        return 0
    if args.command == "storage-supervise":
        supervisor_report = run_storage_supervisor(
            args.root,
            args.archive_root,
            namespace=args.namespace,
            duration_seconds=args.duration_seconds,
            poll_interval_seconds=args.poll_interval_seconds,
            apply_cleanup=args.apply,
            purge_expired_trash=args.purge_expired_trash,
            report_path=args.report,
            training_report_path=args.training_report,
            training_heartbeat_timeout_seconds=(
                args.training_heartbeat_timeout_seconds
            ),
            resume=args.resume,
        )
        _write_payload(supervisor_report, None)
        qualification_required = args.duration_seconds >= supervisor_report["qualification_seconds"]
        completed = supervisor_report["status"] == "completed"
        qualified = supervisor_report["qualification_passed"] is True
        return 0 if completed and (not qualification_required or qualified) else 5
    if args.command == "m1-soak-supervise":
        from .storage import M1SoakSupervisorConfig, run_m1_soak_supervisor

        training_command = args.training_command
        if training_command and training_command[0] == "--":
            training_command = training_command[1:]
        payload = run_m1_soak_supervisor(
            training_command,
            run_root=args.root,
            archive_root=args.archive_root,
            training_report_path=args.training_report,
            training_supervisor_report_path=args.training_supervisor_report,
            storage_report_path=args.storage_report,
            report_path=args.report,
            resume=args.resume,
            config=M1SoakSupervisorConfig(
                duration_seconds=args.duration_seconds,
                poll_interval_seconds=args.poll_interval_seconds,
                training_heartbeat_timeout_seconds=(
                    args.training_heartbeat_timeout_seconds
                ),
                training_ready_timeout_seconds=args.training_ready_timeout_seconds,
                monitor_interval_seconds=args.monitor_interval_seconds,
                coincident_exit_grace_seconds=args.coincident_exit_grace_seconds,
                post_storage_training_timeout_seconds=(
                    args.post_storage_training_timeout_seconds
                ),
                shutdown_grace_seconds=args.shutdown_grace_seconds,
                archive_namespace=args.archive_namespace,
            ),
        )
        _write_payload(payload, None)
        qualification_required = payload["qualification_required"] is True
        qualified = payload["qualification_passed"] is True
        return 0 if payload["passed"] and (not qualification_required or qualified) else 5
    if args.command == "storage-gc":
        manager = StorageLifecycleManager(args.root)
        purge = (
            manager.purge_trash()
            if args.purge_expired_trash
            else {"schema_version": 1, "deleted_artifact_ids": [], "deleted_bytes": 0}
        )
        disk = DiskSnapshot.from_path(args.root)
        plan = manager.plan_cleanup(disk=disk)
        report = manager.apply_cleanup(plan, dry_run=not args.apply)
        _write_payload(
            {
                "schema_version": 1,
                "mode": "apply" if args.apply else "dry-run",
                "purge": purge,
                "cleanup": report.to_dict(),
            },
            None,
        )
        return 5 if plan.pause_required_after_plan else 0
    if args.command == "m1-train-supervise":
        from .distributed.runtime import PREEMPTION_EXIT_CODE
        from .distributed.supervisor import (
            TrainingRestartSupervisorConfig,
            run_training_restart_supervisor,
        )

        training_command = args.training_command
        if training_command and training_command[0] == "--":
            training_command = training_command[1:]
        payload = run_training_restart_supervisor(
            training_command,
            training_report_path=args.training_report,
            report_path=args.report,
            attempt_report_directory=args.attempt_report_directory,
            preemption_file=args.preemption_file,
            config=TrainingRestartSupervisorConfig(
                max_preemption_restarts=args.max_preemption_restarts,
                restart_backoff_seconds=args.restart_backoff_seconds,
            ),
        )
        _write_payload(payload, None)
        if payload["status"] == "completed":
            return 0
        if payload["status"] == "restart_budget_exhausted":
            return PREEMPTION_EXIT_CODE
        return 5
    if args.command == "m1-train":
        training_config = DistributedTrainingConfig(
            architecture=args.architecture,
            delta_backend=args.delta_backend,
            qualification_id=args.qualification_id,
            code_revision=args.code_revision,
            peak_flops_per_device=args.peak_flops_per_device,
            model_variant=args.model_variant,
            strategy=args.strategy,
            backend=args.backend,
            dtype=args.dtype,
            steps=args.steps,
            total_steps=args.total_steps,
            warmup_steps=args.warmup_steps,
            sequence_length=args.sequence_length,
            micro_batch_size=args.micro_batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            learning_rate=args.learning_rate,
            min_lr_ratio=args.min_lr_ratio,
            weight_decay=args.weight_decay,
            adam_beta1=args.adam_beta1,
            adam_beta2=args.adam_beta2,
            adam_epsilon=args.adam_epsilon,
            max_gradient_norm=args.max_gradient_norm,
            seed=args.seed,
            process_group_timeout_seconds=args.process_group_timeout_seconds,
            checkpoint_every_steps=args.checkpoint_every_steps,
            storage_gc_every_steps=args.storage_gc_every_steps,
            checkpoint_reserve_bytes=args.checkpoint_reserve_bytes,
        )
        if args.auto_resume and training_config.steps != training_config.total_steps:
            raise ValueError("--auto-resume requires --steps to equal --total-steps")
        if args.dry_run:
            from .data.token_shards import MemoryMappedTokenCorpus

            with MemoryMappedTokenCorpus(
                args.manifest,
                sequence_length=training_config.sequence_length,
            ) as corpus:
                if corpus.manifest.vocab_size != training_config.model_config().vocab_size:
                    raise ValueError("token manifest vocabulary does not match the model")
                payload = {
                    "schema_version": 1,
                    "stage": "M1_350m_distributed_smoke",
                    "status": "dry_run_validated",
                    "config": training_config.to_dict(),
                    "data": {
                        "manifest": str(corpus.manifest_path),
                        "manifest_content_sha256": corpus.manifest.content_sha256,
                        "sample_count": corpus.sample_count,
                    },
                    "storage": {
                        "archive_root": (
                            None if args.archive_root is None else str(args.archive_root.resolve())
                        ),
                        "archive_namespace": args.archive_namespace,
                        "preemption_file": (
                            None
                            if args.preemption_file is None
                            else str(args.preemption_file.resolve())
                        ),
                        "auto_resume": args.auto_resume,
                    },
                    "runtime_executed": False,
                }
            _write_payload(payload, args.report)
            return 0

        from .distributed.runtime import PREEMPTION_EXIT_CODE, run_distributed_training

        if args.run_directory is None:
            raise ValueError("--run-directory is required unless --dry-run is used")
        runtime_payload = run_distributed_training(
            training_config,
            manifest_path=args.manifest,
            run_directory=args.run_directory,
            resume_from=args.resume_from,
            report_path=args.report,
            archive_root=args.archive_root,
            archive_namespace=args.archive_namespace,
            preemption_file=args.preemption_file,
            auto_resume=args.auto_resume,
        )
        if runtime_payload is not None:
            _write_payload(runtime_payload, None)
            if runtime_payload.get("status") == "preempted_runtime_smoke":
                return PREEMPTION_EXIT_CODE
        return 0
    if args.command == "data-audit":
        audit_result = audit_inventory(load_inventory(args.inventory))
        payload = {  # type: ignore[no-redef]
            "schema_version": 1,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "inventory_file_sha256": file_sha256(args.inventory),
            **audit_result.to_dict(),
        }
        _write_payload(payload, args.report)
        return 0 if audit_result.passed else 2
    if args.command == "decontaminate":
        decontam_result = compare_corpora_streaming(
            iter_text_records(args.training),
            load_text_records(args.benchmark),
            ngram_size=args.ngram_size,
            similarity_threshold=args.threshold,
            max_reported_matches=args.max_reported_matches,
        )
        total_matches = decontam_result.exact_matches + decontam_result.near_matches
        payload: dict[str, Any] = {  # type: ignore[no-redef]
            "schema_version": 1,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "streaming": True,
            "max_reported_matches": args.max_reported_matches,
            "reported_match_count": len(decontam_result.matches),
            "matches_truncated": total_matches > len(decontam_result.matches),
            "training_file_sha256s": [file_sha256(path) for path in args.training],
            "benchmark_file_sha256": file_sha256(args.benchmark),
            **decontam_result.to_dict(),
        }
        _write_payload(payload, args.report)
        return 0 if decontam_result.clean else 3
    if args.command == "tokenizer-benchmark":
        samples = load_corpus(args.corpus)
        candidates: list[dict[str, Any]] = []
        for value in args.candidate:
            vocab_size, path = _parse_candidate(value)
            tokenizer = _load_tokenizer(path)
            actual_vocab_size = tokenizer.get_vocab_size(with_added_tokens=True)
            if actual_vocab_size != vocab_size:
                raise ValueError(
                    f"{path} declares {vocab_size} tokens but contains {actual_vocab_size}"
                )
            candidates.append(
                {
                    **benchmark_candidate(
                    name=path.stem,
                    vocab_size=vocab_size,
                    encode=lambda text, instance=tokenizer: instance.encode(text).ids,  # type: ignore[misc]
                    samples=samples,
                    ),
                    "tokenizer_sha256": file_sha256(path),
                }
            )
        payload = {  # type: ignore[no-redef]
            "schema_version": 1,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "corpus_sha256": corpus_digest(samples),
            "sample_count": len(samples),
            "candidates": candidates,
            "selection": select_candidate(candidates),
        }
        _write_payload(payload, args.report)
        return 0
    if args.command == "train-smoke":
        if args.steps <= 0 or args.batch_size <= 0:
            raise ValueError("steps and batch-size must be positive")
        if not 2 <= args.sequence_length <= 64:
            raise ValueError("sequence-length must be between 2 and 64")
        if args.learning_rate <= 0:
            raise ValueError("learning-rate must be positive")
        if args.weight_decay < 0:
            raise ValueError("weight-decay must be non-negative")
        if not 0 <= args.adam_beta1 < 1 or not 0 <= args.adam_beta2 < 1:
            raise ValueError("Adam betas must be in [0, 1)")
        if args.adam_epsilon <= 0:
            raise ValueError("adam-epsilon must be positive")
        if args.max_gradient_norm <= 0:
            raise ValueError("max-gradient-norm must be positive")
        if args.resume and args.checkpoint is None:
            raise ValueError("--resume requires --checkpoint")
        if (args.corpus is None) != (args.inventory is None):
            raise ValueError("--corpus and --inventory must be provided together")
        if args.validation_steps <= 0:
            raise ValueError("validation-steps must be positive")
        if args.validation_corpus is not None and args.corpus is None:
            raise ValueError("--validation-corpus requires --corpus and --inventory")

        import torch

        from .experiments import (
            PairedExperimentConfig,
            load_governed_corpus,
            validate_governed_split_isolation,
        )
        from .modeling import TepidH1CausalLM
        from .training import (
            WarmupCosineScheduler,
            causal_lm_train_step,
            evaluate_causal_lm,
            load_checkpoint,
            save_checkpoint,
            validate_resume_contract,
        )

        torch.manual_seed(args.seed)
        config = TepidH1Config.smoke()
        model = TepidH1CausalLM(config)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=args.learning_rate,
            betas=(args.adam_beta1, args.adam_beta2),
            eps=args.adam_epsilon,
            weight_decay=args.weight_decay,
        )
        scheduler = WarmupCosineScheduler(
            optimizer,
            warmup_steps=args.warmup_steps,
            total_steps=args.total_steps,
            min_lr_ratio=args.min_lr_ratio,
        )
        starting_step = 0
        checkpoint_state = None
        if args.resume:
            if not args.checkpoint.exists():
                raise FileNotFoundError(args.checkpoint)
            checkpoint_state = load_checkpoint(
                args.checkpoint,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
            )
            starting_step = checkpoint_state.step
        if starting_step + args.steps > args.total_steps:
            raise ValueError("requested steps exceed the training schedule")

        governed_corpus = (
            load_governed_corpus(
                args.corpus,
                args.inventory,
                PairedExperimentConfig(
                    steps=args.steps,
                    batch_size=args.batch_size,
                    sequence_length=args.sequence_length,
                    learning_rate=args.learning_rate,
                    seed=args.seed,
                ),
                vocab_size=config.vocab_size,
                start_step=starting_step,
            )
            if args.corpus is not None
            else None
        )
        validation_corpus = (
            load_governed_corpus(
                args.validation_corpus,
                args.inventory,
                PairedExperimentConfig(
                    steps=args.validation_steps,
                    batch_size=args.batch_size,
                    sequence_length=args.sequence_length,
                    learning_rate=args.learning_rate,
                    seed=args.seed,
                ),
                vocab_size=config.vocab_size,
            )
            if args.validation_corpus is not None
            else None
        )
        if governed_corpus is not None and validation_corpus is not None:
            validate_governed_split_isolation(governed_corpus, validation_corpus)
        validation_contract = (
            {
                "kind": "governed_fixed_token_corpus",
                "corpus_file_sha256": validation_corpus.file_sha256,
                "inventory_file_sha256": validation_corpus.inventory_file_sha256,
                "inventory_id": validation_corpus.inventory_id,
                "source_id": validation_corpus.source_id,
                "steps": args.validation_steps,
                "batch_sha256": validation_corpus.batch_sha256,
            }
            if validation_corpus is not None
            else None
        )
        data_contract = (
            {
                "kind": "governed_fixed_token_corpus",
                "corpus_file_sha256": governed_corpus.file_sha256,
                "inventory_file_sha256": governed_corpus.inventory_file_sha256,
                "inventory_id": governed_corpus.inventory_id,
                "source_id": governed_corpus.source_id,
                "validation": validation_contract,
            }
            if governed_corpus is not None
            else {"kind": "deterministic_random_tokens"}
        )
        training_contract = {
            "schema_version": 1,
            "batch_size": args.batch_size,
            "sequence_length": args.sequence_length,
            "seed": args.seed,
            "optimizer": {
                "name": "AdamW",
                "learning_rate": args.learning_rate,
                "weight_decay": args.weight_decay,
                "betas": [args.adam_beta1, args.adam_beta2],
                "epsilon": args.adam_epsilon,
                "max_gradient_norm": args.max_gradient_norm,
            },
            "scheduler": {
                "name": "warmup_cosine",
                "warmup_steps": args.warmup_steps,
                "total_steps": args.total_steps,
                "min_lr_ratio": args.min_lr_ratio,
            },
            "data": data_contract,
        }
        if checkpoint_state is not None:
            validate_resume_contract(checkpoint_state.metadata, training_contract)

        validation_before = (
            evaluate_causal_lm(model, validation_corpus.batches)
            if validation_corpus is not None
            else None
        )
        metrics = []
        for step_index in range(args.steps):
            input_ids = (
                governed_corpus.batches[step_index]
                if governed_corpus is not None
                else torch.randint(
                    0,
                    config.vocab_size,
                    (args.batch_size, args.sequence_length),
                )
            )
            metrics.append(
                asdict(
                    causal_lm_train_step(
                        model,
                        input_ids,
                        optimizer,
                        max_gradient_norm=args.max_gradient_norm,
                    )
                )
            )
            scheduler.step()
        validation_after = (
            evaluate_causal_lm(model, validation_corpus.batches)
            if validation_corpus is not None
            else None
        )
        final_step = starting_step + args.steps
        if args.checkpoint is not None:
            save_checkpoint(
                args.checkpoint,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                step=final_step,
                metadata={
                    "command": "train-smoke",
                    "training_contract": training_contract,
                },
            )
        data_report = {
            **data_contract,
            "start_step": starting_step,
            "end_step": final_step,
            "batch_sha256": (
                governed_corpus.batch_sha256 if governed_corpus is not None else None
            ),
            "records": governed_corpus.records if governed_corpus is not None else None,
            "domains": list(governed_corpus.domains) if governed_corpus is not None else None,
        }
        validation_report = (
            {
                **validation_contract,
                "records": validation_corpus.records,
                "domains": list(validation_corpus.domains),
                "before": asdict(validation_before),
                "after": asdict(validation_after),
                "loss_change": validation_after.loss - validation_before.loss,
                "perplexity_change": (
                    validation_after.perplexity - validation_before.perplexity
                ),
            }
            if validation_corpus is not None
            and validation_contract is not None
            and validation_before is not None
            and validation_after is not None
            else None
        )
        _write_payload(
            {
                "schema_version": 1,
                "config": config.to_dict(),
                "training_contract": training_contract,
                "data": data_report,
                "starting_step": starting_step,
                "final_step": final_step,
                "metrics": metrics,
                "validation": validation_report,
                "scheduler_state": scheduler.state_dict(),
                "checkpoint": str(args.checkpoint) if args.checkpoint else None,
            },
            args.report,
        )
        return 0
    if args.command == "retrieval-generate":
        cases = generate_retrieval_suite(
            lengths=tuple(args.lengths or (8192, 32768)),
            positions=tuple(args.positions or (0.1, 0.5, 0.9)),
            seed=args.seed,
        )
        write_retrieval_suite(
            cases,
            prompts_path=args.prompts,
            answers_path=args.answers,
        )
        _write_payload(
            {
                "schema_version": 1,
                "cases": len(cases),
                "lengths": sorted({case.target_tokens for case in cases}),
                "positions": sorted({case.insertion_fraction for case in cases}),
                "prompts": str(args.prompts),
                "answers": str(args.answers),
            },
            None,
        )
        return 0
    if args.command == "retrieval-score":
        payload = score_retrieval(
            load_answer_key(args.answers),
            load_predictions(args.predictions),
            minimum_accuracy=args.minimum_accuracy,
        )
        payload["generated_at"] = datetime.now(timezone.utc).isoformat()
        payload["answer_key_sha256"] = file_sha256(args.answers)
        payload["predictions_sha256"] = file_sha256(args.predictions)
        _write_payload(payload, args.report)
        return 0 if payload["passed"] else 4
    if args.command == "baseline-report":
        from .modeling import comparison_report

        variants = {
            "smoke": TepidH1Config.smoke,
            "prototype": TepidH1Config.prototype,
            "350m": TepidH1Config.m1_350m,
            "reference": TepidH1Config.reference_28b_a7b,
        }
        _write_payload(comparison_report(variants[args.variant]()), None)
        return 0
    if args.command == "delta-validate":
        from .evaluation.delta_backend import (
            DeltaBackendValidationConfig,
            validate_delta_backend,
        )

        payload = validate_delta_backend(
            DeltaBackendValidationConfig(
                candidate=args.candidate,
                backend=args.backend,
                model_variant=args.model_variant,
                device=args.device,
                dtype=args.dtype,
                batch_size=args.batch_size,
                sequence_length=args.sequence_length,
                iterations=args.iterations,
                seed=args.seed,
                target_device_label=args.target_device_label,
                verify_gradients=not args.skip_gradients,
            )
        )
        payload["generated_at"] = datetime.now(timezone.utc).isoformat()
        _write_payload(payload, args.report)
        return 0 if payload["numerical_passed"] else 5
    if args.command == "moe-balance-report":
        if args.batch_size <= 0 or args.sequence_length <= 0 or args.steps <= 0:
            raise ValueError("batch_size, sequence_length and steps must be positive")
        import torch

        from .modeling.layers import MoERouterStats, RoutedMoEReference
        from .modeling.model import TepidH1Model

        config = TepidH1Config.smoke()
        torch.manual_seed(args.seed)
        model = TepidH1Model(config).eval()  # type: ignore[assignment]
        counts: torch.Tensor | None = None
        with torch.no_grad():
            for _ in range(args.steps):
                input_ids = torch.randint(
                    config.vocab_size,
                    (args.batch_size, args.sequence_length),
                )
                model(input_ids)
                step_counts = model.moe_router_counts()  # type: ignore[operator]
                if step_counts is None:
                    raise RuntimeError("smoke model did not produce MoE routing statistics")
                counts = step_counts if counts is None else counts + step_counts
        assert counts is not None
        routing = MoERouterStats(counts, torch.empty(0)).balance_report(max_load_cv=args.max_load_cv)  # type: ignore[arg-type]
        routing["moe_layers"] = sum(
            isinstance(layer.channel_mixer, RoutedMoEReference) for layer in model.layers  # type: ignore[union-attr]
        )
        routing["observed_layers"] = routing["moe_layers"]
        payload = {  # type: ignore[no-redef]
            "schema_version": 1,
            "experiment": "moe_routing_smoke",
            "interpretation": (
                "Local smoke routing evidence; expert-parallel communication and production "
                "batch behavior require a distributed target-hardware run."
            ),
            "config": {
                "batch_size": args.batch_size,
                "sequence_length": args.sequence_length,
                "steps": args.steps,
                "seed": args.seed,
                "max_load_cv": args.max_load_cv,
            },
            "routing": routing,
        }
        _write_payload(payload, args.report)
        return 0 if payload["routing"]["passed"] else 4
    if args.command == "compare-smoke":
        from .experiments import (
            PairedExperimentConfig,
            load_governed_corpus,
            run_paired_smoke,
        )

        if (args.corpus is None) != (args.inventory is None):
            raise ValueError("--corpus and --inventory must be provided together")
        experiment_config = PairedExperimentConfig(
            steps=args.steps,
            trials=args.trials,
            batch_size=args.batch_size,
            sequence_length=args.sequence_length,
            learning_rate=args.learning_rate,
            max_gradient_norm=args.max_gradient_norm,
            seed=args.seed,
            device=args.device,
            dtype=args.dtype,
        )
        governed_corpus = (
            load_governed_corpus(
                args.corpus,
                args.inventory,
                experiment_config,
                vocab_size=TepidH1Config.smoke().vocab_size,
            )
            if args.corpus is not None
            else None
        )
        payload = run_paired_smoke(experiment_config, corpus=governed_corpus)
        payload["generated_at"] = datetime.now(timezone.utc).isoformat()
        _write_payload(payload, args.report)
        return 0
    if args.command == "corpus-stats":
        stats = summarize_paired_corpus(args.corpus)
        payload: dict[str, Any] = {  # type: ignore[no-redef]
            "schema_version": 1,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "corpus_file_sha256": file_sha256(args.corpus),
            **stats.to_dict(),
        }
        _write_payload(payload, args.report)
        return 0 if not stats.duplicate_record_ids else 6
    if args.command == "corpus-compare":
        isolation_report = check_paired_corpus_isolation(args.training, args.validation)
        payload: dict[str, Any] = {  # type: ignore[no-redef]
            "schema_version": 1,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "training_file_sha256": file_sha256(args.training),
            "validation_file_sha256": file_sha256(args.validation),
            **isolation_report.to_dict(),
        }
        _write_payload(payload, args.report)
        return 0 if isolation_report.clean else 7
    raise AssertionError(f"unsupported command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
