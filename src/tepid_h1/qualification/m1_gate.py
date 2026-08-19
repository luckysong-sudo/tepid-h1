"""Fail-closed aggregation of the evidence required to complete M1."""
from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from itertools import pairwise
from pathlib import Path
from typing import Any, TypeGuard

from ..data.decontamination import file_sha256
from .storage_drills import REQUIRED_STORAGE_DRILLS

EXPECTED_PHYSICAL_PARAMETERS = 347_653_152
EXPECTED_FLA_VERSION = "0.5.2"
MINIMUM_WORLD_SIZE = 2
MINIMUM_SEQUENCE_LENGTH = 512
MINIMUM_TARGET_STEPS = 100
MINIMUM_STORAGE_SOAK_SECONDS = 24 * 60 * 60
MAXIMUM_STORAGE_SOAK_CYCLES = 10_000
MAXIMUM_TRAINING_HEARTBEAT_AGE_SECONDS = 5 * 60

REPORT_NAMES = (
    "host",
    "data",
    "delta",
    "dense_training",
    "hybrid_training",
    "storage_soak",
    "soak_supervisor",
    "storage_drills",
)


def build_m1_gate_report(
    *,
    host_report_path: str | Path | None,
    data_report_path: str | Path | None = None,
    delta_report_path: str | Path | None = None,
    dense_training_report_path: str | Path | None = None,
    hybrid_training_report_path: str | Path | None = None,
    storage_soak_report_path: str | Path | None = None,
    soak_supervisor_report_path: str | Path | None = None,
    storage_drill_report_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load evidence reports and return one content-addressed GO/NO-GO report."""
    paths = {
        "host": host_report_path,
        "data": data_report_path,
        "delta": delta_report_path,
        "dense_training": dense_training_report_path,
        "hybrid_training": hybrid_training_report_path,
        "storage_soak": storage_soak_report_path,
        "soak_supervisor": soak_supervisor_report_path,
        "storage_drills": storage_drill_report_path,
    }
    reports: dict[str, dict[str, Any] | None] = {}
    sources: dict[str, dict[str, Any]] = {}
    for name in REPORT_NAMES:
        reports[name], sources[name] = _load_report(paths[name])
    return evaluate_m1_gate_reports(
        host_report=reports["host"],
        data_report=reports["data"],
        delta_report=reports["delta"],
        dense_training_report=reports["dense_training"],
        hybrid_training_report=reports["hybrid_training"],
        storage_soak_report=reports["storage_soak"],
        soak_supervisor_report=reports["soak_supervisor"],
        storage_drill_report=reports["storage_drills"],
        sources=sources,
    )


def evaluate_m1_gate_reports(
    *,
    host_report: dict[str, Any] | None,
    delta_report: dict[str, Any] | None,
    dense_training_report: dict[str, Any] | None,
    hybrid_training_report: dict[str, Any] | None,
    storage_soak_report: dict[str, Any] | None,
    storage_drill_report: dict[str, Any] | None,
    soak_supervisor_report: dict[str, Any] | None = None,
    data_report: dict[str, Any] | None = None,
    sources: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Evaluate report payloads without executing or inferring missing evidence."""
    data_gate = _evaluate_data(data_report)
    qualified_manifest_sha256 = (
        _at(data_report, "manifest", "content_sha256") if data_gate["passed"] else None
    )
    gates = {
        "host_control_plane": _evaluate_host(host_report),
        "data_qualification": data_gate,
        "delta_target_cuda": _evaluate_delta(delta_report),
        "dense_target_fsdp": _evaluate_training(
            dense_training_report,
            architecture="dense-baseline",
            delta_backend="eager",
            qualified_manifest_sha256=qualified_manifest_sha256,
        ),
        "hybrid_target_fsdp": _evaluate_training(
            hybrid_training_report,
            architecture="hybrid",
            delta_backend="fla-gdn2",
            qualified_manifest_sha256=qualified_manifest_sha256,
        ),
        "end_to_end_performance": _evaluate_end_to_end_performance(
            dense_training_report,
            hybrid_training_report,
        ),
        "storage_24h_cleanup": _evaluate_storage(
            storage_soak_report,
            dense_training_report=dense_training_report,
            hybrid_training_report=hybrid_training_report,
            soak_supervisor_report=soak_supervisor_report,
        ),
        "storage_fault_drills": _evaluate_storage_drills(storage_drill_report),
    }
    failed = [name for name, gate in gates.items() if not gate["passed"]]
    source_payload = sources or {
        name: {
            "path": None,
            "provided": False,
            "loaded": False,
            "sha256": None,
            "error": "source metadata was not supplied",
        }
        for name in REPORT_NAMES
    }
    passed = not failed
    return {
        "schema_version": 1,
        "stage": "M1_350m_runtime_go_no_go",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "decision": "GO" if passed else "NO-GO",
        "passed": passed,
        "criteria": {
            "physical_parameters": EXPECTED_PHYSICAL_PARAMETERS,
            "model_vocab_size": 81_920,
            "tokenizer_vocab_size": 80_000,
            "fla_core_version": EXPECTED_FLA_VERSION,
            "minimum_world_size": MINIMUM_WORLD_SIZE,
            "minimum_sequence_length": MINIMUM_SEQUENCE_LENGTH,
            "minimum_target_steps_per_architecture": MINIMUM_TARGET_STEPS,
            "minimum_storage_soak_seconds": MINIMUM_STORAGE_SOAK_SECONDS,
            "maximum_training_heartbeat_age_seconds": (
                MAXIMUM_TRAINING_HEARTBEAT_AGE_SECONDS
            ),
            "joint_training_storage_supervisor_required": True,
            "minimum_end_to_end_speedup": 1.0,
            "required_target_training_metadata": [
                "qualification_id",
                "code_revision",
                "peak_flops_per_device",
                "hardware_signature_sha256",
            ],
            "required_training_safety": [
                "atomic_progress_report",
                "cross_rank_loss_finite_vote",
                "cross_rank_gradient_finite_vote",
                "optimizer_step_after_global_finite_vote",
                "coordinated_preemption_checkpoint",
                "automatic_verified_checkpoint_selection",
                "checkpoint_storage_admission_before_write",
            ],
            "required_storage_fault_drills": list(REQUIRED_STORAGE_DRILLS),
            "target_storage_requires_separate_filesystem_devices": True,
        },
        "sources": source_payload,
        "gates": gates,
        "passed_gate_count": len(gates) - len(failed),
        "required_gate_count": len(gates),
        "missing_or_failed_gates": failed,
        "limitations": [
            "The decision applies only to the content-addressed input reports.",
            "GO closes this data/runtime/storage evidence set, not the complete M1 stage.",
            "Long-context quality, multi-node failure recovery and remaining kernel gates are separate.",
            "Later scale and production-release stages remain outside this report.",
        ],
    }


def _load_report(path_value: str | Path | None) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    if path_value is None:
        return None, {
            "path": None,
            "provided": False,
            "loaded": False,
            "sha256": None,
            "error": "report path was not provided",
        }
    path = Path(path_value).expanduser().resolve()
    source: dict[str, Any] = {
        "path": str(path),
        "provided": True,
        "loaded": False,
        "sha256": None,
        "error": None,
    }
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise TypeError("report root must be a JSON object")
        source["sha256"] = file_sha256(path)
        source["loaded"] = True
        return payload, source
    except (json.JSONDecodeError, OSError, TypeError, UnicodeError) as error:
        source["error"] = f"{type(error).__name__}: {error}"
        return None, source


def _evaluate_host(report: dict[str, Any] | None) -> dict[str, Any]:
    reasons: list[str] = []
    if report is None:
        return _gate(reasons=["host qualification report is missing"])
    _require(reasons, report.get("schema_version") == 1, "schema_version must be 1")
    _require(
        reasons,
        report.get("stage") == "M1_350m_host_qualification",
        "stage must be M1_350m_host_qualification",
    )
    _require(reasons, report.get("status") == "passed", "host status must be passed")
    _require(reasons, report.get("passed") is True, "host report must pass")

    models = _mapping(_at(report, "static_validation", "models"))
    hybrid = _mapping(models.get("hybrid"))
    dense = _mapping(models.get("dense-baseline"))
    _require(
        reasons,
        hybrid.get("actual_parameters") == EXPECTED_PHYSICAL_PARAMETERS,
        f"hybrid model must have {EXPECTED_PHYSICAL_PARAMETERS} parameters",
    )
    _require(reasons, hybrid.get("matched") is True, "hybrid meta sizing must match")
    _require(reasons, dense.get("matched") is True, "dense meta sizing must match")

    architectures = _mapping(report.get("architectures"))
    for architecture in ("hybrid", "dense-baseline"):
        evidence = _mapping(architectures.get(architecture))
        _require(reasons, evidence.get("passed") is True, f"{architecture} host run must pass")
        _require(
            reasons,
            _at(evidence, "exact_recovery", "passed") is True,
            f"{architecture} exact recovery must pass",
        )
        _require(
            reasons,
            _at(evidence, "archive_restore", "passed") is True,
            f"{architecture} archive restore must pass",
        )
        _require(
            reasons,
            _at(evidence, "runtime_telemetry", "passed") is True,
            f"{architecture} host runtime telemetry must pass",
        )
        _require(
            reasons,
            _at(evidence, "preemption", "passed") is True,
            f"{architecture} coordinated preemption must pass",
        )
        _require(
            reasons,
            _at(evidence, "automatic_recovery", "passed") is True,
            f"{architecture} automatic recovery must pass",
        )
        _require(
            reasons,
            _at(evidence, "restart_supervisor", "passed") is True,
            f"{architecture} restart supervisor must pass",
        )

    storage = _mapping(report.get("storage"))
    _require(reasons, storage.get("cleanup_passed") is True, "host workspace cleanup must pass")
    _require(
        reasons,
        storage.get("workspace_retained") is False,
        "host workspace must not be retained",
    )
    return _gate(
        reasons=reasons,
        observed={
            "hybrid_parameters": hybrid.get("actual_parameters"),
            "architectures": sorted(architectures),
            "workspace_retained": storage.get("workspace_retained"),
        },
    )


def _evaluate_delta(report: dict[str, Any] | None) -> dict[str, Any]:
    reasons: list[str] = []
    if report is None:
        return _gate(reasons=["target-CUDA Delta qualification report is missing"])
    config = _mapping(report.get("config"))
    qualification = _mapping(report.get("qualification"))
    timing = _mapping(report.get("timing"))
    environment = _mapping(report.get("environment"))
    fla = _mapping(environment.get("fla_gdn2"))

    _require(reasons, report.get("schema_version") == 1, "schema_version must be 1")
    _require(
        reasons,
        report.get("experiment") == "delta_backend_qualification",
        "experiment must be delta_backend_qualification",
    )
    _require(reasons, config.get("candidate") == "fla-gdn2", "candidate must be fla-gdn2")
    _require(reasons, config.get("model_variant") == "350m", "Delta model variant must be 350m")
    _require(reasons, config.get("device") == "cuda", "Delta qualification must run on CUDA")
    _require(
        reasons,
        config.get("dtype") in {"bfloat16", "float16"},
        "Delta qualification must use bfloat16 or float16",
    )
    _require(
        reasons,
        _integer_at_least(config.get("sequence_length"), MINIMUM_SEQUENCE_LENGTH),
        f"Delta sequence length must be at least {MINIMUM_SEQUENCE_LENGTH}",
    )
    _require(
        reasons,
        isinstance(config.get("target_device_label"), str)
        and bool(config["target_device_label"].strip()),
        "target_device_label must identify the qualified GPU",
    )
    _require(reasons, report.get("numerical_passed") is True, "Delta numerical parity must pass")
    for field in (
        "m1_width_evidence",
        "m1_training_sequence_evidence",
        "target_hardware_evidence",
        "optimization_qualified",
    ):
        _require(reasons, qualification.get(field) is True, f"qualification.{field} must be true")
    _require(reasons, fla.get("eligible") is True, "FLA GDN-2 runtime must be eligible")
    _require(
        reasons,
        fla.get("required_version") == EXPECTED_FLA_VERSION
        and fla.get("installed_version") == EXPECTED_FLA_VERSION,
        f"fla-core must be pinned and installed at {EXPECTED_FLA_VERSION}",
    )
    speedup = timing.get("candidate_over_reference_speedup")
    _require(reasons, _finite_above(speedup, 1.0), "Delta candidate speedup must be greater than 1")
    return _gate(
        reasons=reasons,
        observed={
            "target_device_label": config.get("target_device_label"),
            "sequence_length": config.get("sequence_length"),
            "candidate_over_reference_speedup": speedup,
        },
    )


def _evaluate_data(report: dict[str, Any] | None) -> dict[str, Any]:
    reasons: list[str] = []
    if report is None:
        return _gate(reasons=["M1 data qualification report is missing"])
    criteria = _mapping(report.get("criteria"))
    manifest = _mapping(report.get("manifest"))
    checks = _mapping(report.get("checks"))
    sources = _mapping(report.get("sources"))
    _require(reasons, report.get("schema_version") == 1, "data schema_version must be 1")
    _require(
        reasons,
        report.get("stage") == "M1_350m_data_qualification",
        "data stage must be M1_350m_data_qualification",
    )
    _require(reasons, report.get("status") == "passed", "data qualification status must pass")
    _require(reasons, report.get("passed") is True, "data qualification report must pass")
    _require(reasons, criteria.get("model_vocab_size") == 81_920, "model vocab must be 81920")
    _require(
        reasons,
        criteria.get("tokenizer_vocab_size") == 80_000,
        "tokenizer vocab must be 80000",
    )
    _require(reasons, manifest.get("schema_version") == 2, "token manifest schema must be 2")
    _require(
        reasons,
        manifest.get("model_vocab_size") == 81_920
        and manifest.get("tokenizer_vocab_size") == 80_000,
        "qualified manifest must implement the frozen M1 vocabulary contract",
    )
    _require(
        reasons,
        _is_sha256(manifest.get("content_sha256")),
        "qualified token manifest digest must be a valid SHA-256",
    )
    required_checks = {
        "inventory_audit",
        "tokenizer_selection",
        "decontamination",
        "manifest_integrity",
        "lineage_binding",
        "m1_vocabulary_contract",
    }
    _require(
        reasons,
        set(checks) == required_checks
        and all(_mapping(checks[name]).get("passed") is True for name in required_checks),
        "every M1 data qualification check must pass",
    )
    required_sources = {
        "audit_report",
        "tokenizer_report",
        "decontamination_report",
        "token_manifest",
    }
    _require(
        reasons,
        set(sources) == required_sources
        and all(
            _mapping(sources[name]).get("loaded") is True
            and _is_sha256(_mapping(sources[name]).get("sha256"))
            for name in required_sources
        ),
        "data report must retain content-addressed metadata for every source",
    )
    _require(
        reasons,
        report.get("failed_checks") == [],
        "data qualification failed_checks must be empty",
    )
    return _gate(
        reasons=reasons,
        observed={
            "corpus_id": manifest.get("corpus_id"),
            "manifest_content_sha256": manifest.get("content_sha256"),
            "total_tokens": manifest.get("total_tokens"),
            "shard_count": manifest.get("shard_count"),
        },
    )


def _evaluate_training(
    report: dict[str, Any] | None,
    *,
    architecture: str,
    delta_backend: str,
    qualified_manifest_sha256: str | None,
) -> dict[str, Any]:
    reasons: list[str] = []
    if report is None:
        return _gate(reasons=[f"{architecture} target FSDP training report is missing"])
    config = _mapping(report.get("config"))
    distributed = _mapping(report.get("distributed"))
    environment = _mapping(report.get("environment"))
    topology = _mapping(environment.get("topology"))
    telemetry = _mapping(report.get("telemetry"))
    safety = _mapping(report.get("safety"))
    steps = report.get("steps")
    archives = report.get("checkpoint_archives")

    _require(reasons, report.get("schema_version") == 1, "schema_version must be 1")
    _require(
        reasons,
        report.get("stage") == "M1_350m_distributed_smoke",
        "training stage must be M1_350m_distributed_smoke",
    )
    _require(
        reasons,
        report.get("status") == "completed_runtime_smoke",
        "training runtime must complete",
    )
    _require(reasons, config.get("architecture") == architecture, f"architecture must be {architecture}")
    _require(reasons, config.get("delta_backend") == delta_backend, f"delta_backend must be {delta_backend}")
    _require(reasons, config.get("model_variant") == "350m", "model variant must be 350m")
    _require(
        reasons,
        isinstance(config.get("qualification_id"), str)
        and bool(config["qualification_id"].strip()),
        "qualification_id must identify the paired target experiment",
    )
    _require(
        reasons,
        isinstance(config.get("code_revision"), str) and bool(config["code_revision"].strip()),
        "code_revision must identify the executed source revision",
    )
    _require(
        reasons,
        _finite_above(config.get("peak_flops_per_device"), 0.0),
        "peak_flops_per_device must declare the hardware MFU denominator",
    )
    _require(reasons, config.get("strategy") == "fsdp", "strategy must be fsdp")
    _require(reasons, config.get("dtype") == "bfloat16", "training dtype must be bfloat16")
    _require(
        reasons,
        _integer_at_least(config.get("sequence_length"), MINIMUM_SEQUENCE_LENGTH),
        f"training sequence length must be at least {MINIMUM_SEQUENCE_LENGTH}",
    )
    _require(reasons, distributed.get("backend") == "nccl", "runtime backend must be nccl")
    _require(
        reasons,
        _integer_at_least(distributed.get("world_size"), MINIMUM_WORLD_SIZE),
        f"world size must be at least {MINIMUM_WORLD_SIZE}",
    )
    _require(
        reasons,
        distributed.get("multi_process_evidence") is True,
        "multi-process evidence must be true",
    )
    _require(
        reasons,
        isinstance(distributed.get("device"), str)
        and distributed["device"].startswith("cuda"),
        "runtime device must be CUDA",
    )
    _require(
        reasons,
        environment.get("target_hardware_evidence") is True,
        "environment.target_hardware_evidence must be true",
    )
    _require(
        reasons,
        _is_sha256(environment.get("hardware_signature_sha256")),
        "hardware_signature_sha256 must be a valid SHA-256",
    )
    _require(
        reasons,
        topology.get("world_size") == distributed.get("world_size")
        and topology.get("rank_count") == distributed.get("world_size"),
        "environment topology must contain every distributed rank",
    )
    _require(
        reasons,
        topology.get("cuda_rank_count") == distributed.get("world_size"),
        "every distributed rank must use CUDA",
    )
    _require(
        reasons,
        topology.get("homogeneous_accelerators") is True,
        "target qualification requires homogeneous accelerators",
    )
    _require(
        reasons,
        _is_sha256(_at(report, "data", "manifest_content_sha256")),
        "training data manifest_content_sha256 must be a valid SHA-256",
    )
    _require(
        reasons,
        qualified_manifest_sha256 is not None
        and _at(report, "data", "manifest_content_sha256") == qualified_manifest_sha256,
        "training data manifest must match the qualified M1 data manifest",
    )
    for field in (
        "atomic_progress_report",
        "cross_rank_loss_finite_vote",
        "cross_rank_gradient_finite_vote",
        "optimizer_step_after_global_finite_vote",
        "coordinated_preemption_checkpoint",
        "automatic_verified_checkpoint_selection",
        "checkpoint_storage_admission_before_write",
    ):
        _require(reasons, safety.get(field) is True, f"training safety.{field} must be true")

    admissions = report.get("checkpoint_admission")
    if not isinstance(admissions, list) or not admissions:
        reasons.append("checkpoint admission evidence is required")
    elif not all(_valid_checkpoint_admission(item) for item in admissions):
        reasons.append(
            "every checkpoint storage admission must prove real free-space headroom"
        )

    if not isinstance(steps, list):
        reasons.append("steps must be a list")
        step_count = 0
    else:
        step_count = len(steps)
        _require(
            reasons,
            step_count >= MINIMUM_TARGET_STEPS,
            f"training report must contain at least {MINIMUM_TARGET_STEPS} steps",
        )
        for index, step_value in enumerate(steps):
            step = _mapping(step_value)
            if not all(
                _finite_above(step.get(field), 0.0)
                for field in ("loss", "gradient_norm", "tokens_per_second", "step_seconds")
            ):
                reasons.append(f"step {index} contains non-finite or non-positive metrics")
                break

    if not isinstance(report.get("checkpoints"), list) or not report["checkpoints"]:
        reasons.append("at least one distributed checkpoint is required")
    if not isinstance(archives, list) or not archives:
        reasons.append("at least one durable checkpoint archive is required")
    elif not all(_mapping(receipt).get("restore_probe_passed") is True for receipt in archives):
        reasons.append("every checkpoint archive must pass its restore probe")
    _require(
        reasons,
        telemetry.get("step_count") == step_count,
        "telemetry step_count must match the reported steps",
    )
    _require(
        reasons,
        telemetry.get("checkpoint_admission_count")
        == telemetry.get("checkpoint_count")
        == len(admissions if isinstance(admissions, list) else []),
        "checkpoint admission count must match checkpoint writes",
    )
    _require(
        reasons,
        _finite_above(telemetry.get("effective_tokens_per_second"), 0.0),
        "effective end-to-end throughput must be positive",
    )
    _require(
        reasons,
        _finite_between(telemetry.get("model_flops_utilization_proxy"), 0.0, 1.0),
        "MFU proxy must be finite and in (0, 1]",
    )
    _require(
        reasons,
        _finite_above(telemetry.get("peak_memory_reserved_bytes_per_rank_max"), 0.0),
        "peak reserved CUDA memory must be measured",
    )
    _require(
        reasons,
        _integer_at_least(telemetry.get("checkpoint_count"), 1),
        "checkpoint timing evidence is required",
    )
    _require(
        reasons,
        _integer_at_least(telemetry.get("archive_count"), 1),
        "archive timing evidence is required",
    )
    _require(
        reasons,
        _integer_at_least(telemetry.get("storage_cleanup_count"), 1),
        "storage cleanup timing evidence is required",
    )

    return _gate(
        reasons=reasons,
        observed={
            "architecture": config.get("architecture"),
            "delta_backend": config.get("delta_backend"),
            "world_size": distributed.get("world_size"),
            "sequence_length": config.get("sequence_length"),
            "step_count": step_count,
            "archive_count": len(archives) if isinstance(archives, list) else 0,
            "qualification_id": config.get("qualification_id"),
            "hardware_signature_sha256": environment.get("hardware_signature_sha256"),
            "effective_tokens_per_second": telemetry.get("effective_tokens_per_second"),
            "model_flops_utilization_proxy": telemetry.get("model_flops_utilization_proxy"),
            "peak_memory_reserved_bytes_per_rank_max": telemetry.get(
                "peak_memory_reserved_bytes_per_rank_max"
            ),
        },
    )


def _evaluate_end_to_end_performance(
    dense_report: dict[str, Any] | None,
    hybrid_report: dict[str, Any] | None,
) -> dict[str, Any]:
    reasons: list[str] = []
    if dense_report is None or hybrid_report is None:
        return _gate(reasons=["both target training reports are required for throughput comparison"])
    dense_config = _mapping(dense_report.get("config"))
    hybrid_config = _mapping(hybrid_report.get("config"))
    dense_distributed = _mapping(dense_report.get("distributed"))
    hybrid_distributed = _mapping(hybrid_report.get("distributed"))
    dense_environment = _mapping(dense_report.get("environment"))
    hybrid_environment = _mapping(hybrid_report.get("environment"))
    dense_telemetry = _mapping(dense_report.get("telemetry"))
    hybrid_telemetry = _mapping(hybrid_report.get("telemetry"))
    recipe_fields = (
        "model_variant",
        "strategy",
        "dtype",
        "sequence_length",
        "micro_batch_size",
        "gradient_accumulation_steps",
        "steps",
        "checkpoint_every_steps",
        "storage_gc_every_steps",
        "qualification_id",
        "code_revision",
        "peak_flops_per_device",
    )
    for field in recipe_fields:
        _require(
            reasons,
            dense_config.get(field) == hybrid_config.get(field),
            f"Dense and Hybrid {field} must match",
        )
    _require(
        reasons,
        dense_distributed.get("world_size") == hybrid_distributed.get("world_size"),
        "Dense and Hybrid world size must match",
    )
    _require(
        reasons,
        dense_distributed.get("backend") == hybrid_distributed.get("backend") == "nccl",
        "Dense and Hybrid runtime backend must both be nccl",
    )
    _require(
        reasons,
        dense_environment.get("hardware_signature_sha256")
        == hybrid_environment.get("hardware_signature_sha256"),
        "Dense and Hybrid hardware signatures must match",
    )
    _require(
        reasons,
        _at(dense_report, "data", "manifest_content_sha256")
        == _at(hybrid_report, "data", "manifest_content_sha256"),
        "Dense and Hybrid token manifests must match",
    )

    dense_throughput = dense_telemetry.get("effective_tokens_per_second")
    hybrid_throughput = hybrid_telemetry.get("effective_tokens_per_second")
    speedup = (
        hybrid_throughput / dense_throughput
        if dense_throughput is not None
        and hybrid_throughput is not None
        and dense_throughput > 0
        else None
    )
    _require(
        reasons,
        dense_throughput is not None and hybrid_throughput is not None,
        "both reports must contain valid steady-state throughput",
    )
    _require(
        reasons,
        _finite_above(speedup, 1.0),
        "Hybrid end-to-end throughput must exceed the matched Dense baseline",
    )
    return _gate(
        reasons=reasons,
        observed={
            "method": "total tokens / runtime including setup, checkpoint, archive and storage GC",
            "dense_tokens_per_second": dense_throughput,
            "hybrid_tokens_per_second": hybrid_throughput,
            "hybrid_over_dense_speedup": speedup,
        },
    )


def _evaluate_storage(
    report: dict[str, Any] | None,
    *,
    dense_training_report: dict[str, Any] | None,
    hybrid_training_report: dict[str, Any] | None,
    soak_supervisor_report: dict[str, Any] | None,
) -> dict[str, Any]:
    reasons: list[str] = []
    if report is None:
        return _gate(reasons=["24-hour storage soak report is missing"])
    cycles = report.get("cycles")
    cycle_items = cycles if isinstance(cycles, list) else []
    telemetry = _mapping(report.get("telemetry"))
    continuity = _mapping(report.get("continuity"))
    training_heartbeats = [
        _mapping(_mapping(cycle).get("training_heartbeat"))
        for cycle in cycle_items
    ]
    training_contract = _mapping(telemetry.get("training_contract"))
    training_steps = [
        heartbeat.get("current_global_step") for heartbeat in training_heartbeats
    ]
    training_digests = [heartbeat.get("report_sha256") for heartbeat in training_heartbeats]
    archives = [
        _mapping(receipt)
        for cycle_value in cycle_items
        for receipt in _list(_mapping(cycle_value).get("archives"))
    ]
    trashed_ids = [
        artifact_id
        for cycle_value in cycle_items
        for artifact_id in _list(
            _at(_mapping(cycle_value), "cleanup", "trashed_artifact_ids")
        )
    ]
    purged_ids = [
        artifact_id
        for cycle_value in cycle_items
        for artifact_id in _list(_at(_mapping(cycle_value), "purge", "deleted_artifact_ids"))
    ]

    _require(reasons, report.get("schema_version") == 1, "schema_version must be 1")
    _require(
        reasons,
        report.get("stage") == "M1_storage_supervisor",
        "stage must be M1_storage_supervisor",
    )
    _require(reasons, report.get("status") == "completed", "storage supervisor must complete")
    _require(reasons, report.get("qualification_passed") is True, "storage qualification must pass")
    _require(
        reasons,
        _valid_storage_continuity(
            continuity,
            elapsed_seconds=report.get("elapsed_seconds"),
        ),
        "storage supervisor continuity evidence must be complete and qualification-eligible",
    )
    cycle_count = report.get("cycle_count")
    _require(
        reasons,
        _integer_at_least(cycle_count, 1)
        and cycle_count == len(cycle_items)
        and cycle_count <= MAXIMUM_STORAGE_SOAK_CYCLES
        and report.get("maximum_recorded_cycles") == MAXIMUM_STORAGE_SOAK_CYCLES
        and all(
            _mapping(cycle).get("cycle") == index
            for index, cycle in enumerate(cycle_items, 1)
        ),
        "storage supervisor cycles must be ordered, complete and bounded",
    )
    _require(
        reasons,
        isinstance(report.get("errors"), list) and not report["errors"],
        "storage supervisor must contain no cycle errors",
    )
    _require(
        reasons,
        _finite_at_least(report.get("elapsed_seconds"), MINIMUM_STORAGE_SOAK_SECONDS),
        f"storage soak must run for at least {MINIMUM_STORAGE_SOAK_SECONDS} seconds",
    )
    heartbeat_timeout = report.get("training_heartbeat_timeout_seconds")
    _require(
        reasons,
        isinstance(report.get("training_report_path"), str)
        and bool(report["training_report_path"].strip()),
        "storage soak must identify the sampled training report",
    )
    _require(
        reasons,
        _finite_above(heartbeat_timeout, 0.0)
        and float(heartbeat_timeout) <= MAXIMUM_TRAINING_HEARTBEAT_AGE_SECONDS
        and report.get("maximum_qualification_training_heartbeat_age_seconds")
        == MAXIMUM_TRAINING_HEARTBEAT_AGE_SECONDS,
        "training heartbeat timeout must be positive and no greater than 300 seconds",
    )
    _require(
        reasons,
        _finite_above(report.get("poll_interval_seconds"), 0.0)
        and _finite_above(heartbeat_timeout, 0.0)
        and float(report["poll_interval_seconds"]) <= float(heartbeat_timeout),
        "storage poll interval must not exceed the training heartbeat timeout",
    )
    _require(reasons, report.get("apply_cleanup") is True, "storage cleanup must be applied")
    _require(
        reasons,
        report.get("purge_expired_trash") is True,
        "expired trash purge must be enabled",
    )
    _require(reasons, bool(report.get("archived_checkpoint_groups")), "checkpoint groups must be archived")
    _require(reasons, bool(archives), "at least one archive receipt is required")
    _require(
        reasons,
        bool(archives) and all(receipt.get("restore_probe_passed") is True for receipt in archives),
        "every storage archive must pass its restore probe",
    )
    _require(reasons, bool(trashed_ids), "the soak must move old artifacts into controlled trash")
    _require(reasons, bool(purged_ids), "the soak must permanently purge expired trash")
    _require(
        reasons,
        telemetry.get("disk_sample_count") == report.get("cycle_count"),
        "storage telemetry must contain one disk sample per cycle",
    )
    _require(
        reasons,
        telemetry.get("training_heartbeat_sample_count") == report.get("cycle_count")
        and len(training_heartbeats) == report.get("cycle_count")
        and all(
            _valid_storage_training_heartbeat(
                heartbeat,
                contract=training_contract,
                timeout_seconds=heartbeat_timeout,
            )
            for heartbeat in training_heartbeats
        ),
        "every storage cycle must contain a fresh target-training heartbeat",
    )
    unique_training_digests = {
        digest for digest in training_digests if _is_sha256(digest)
    }
    _require(
        reasons,
        telemetry.get("training_heartbeat_unique_report_count")
        == len(unique_training_digests)
        and len(unique_training_digests) >= 2,
        "storage soak must observe at least two distinct training heartbeats",
    )
    valid_training_steps = [
        int(step) for step in training_steps if _integer_at_least(step, 0)
    ]
    _require(
        reasons,
        len(valid_training_steps) == len(training_heartbeats)
        and bool(valid_training_steps)
        and telemetry.get("minimum_training_global_step") == min(valid_training_steps)
        and telemetry.get("maximum_training_global_step") == max(valid_training_steps)
        and telemetry.get("training_step_advanced") is True
        and max(valid_training_steps) > min(valid_training_steps)
        and all(
            current >= previous
            for previous, current in pairwise(valid_training_steps)
        ),
        "training global step must advance during the storage soak",
    )
    _require(
        reasons,
        _finite_at_least(telemetry.get("maximum_training_heartbeat_age_seconds"), 0.0)
        and _finite_above(heartbeat_timeout, 0.0)
        and float(telemetry["maximum_training_heartbeat_age_seconds"])
        <= float(heartbeat_timeout),
        "training heartbeat age must remain within the declared timeout",
    )
    linked_training_report = (
        hybrid_training_report
        if training_contract.get("architecture") == "hybrid"
        else dense_training_report
        if training_contract.get("architecture") == "dense-baseline"
        else None
    )
    _require(
        reasons,
        bool(training_contract)
        and _training_contract_from_report(linked_training_report) == training_contract,
        "storage soak training contract must match a submitted target training report",
    )
    joint = _mapping(soak_supervisor_report)
    joint_evidence = _mapping(joint.get("evidence"))
    joint_processes = _mapping(joint.get("processes"))
    joint_training_process = _mapping(joint_processes.get("training"))
    joint_storage_process = _mapping(joint_processes.get("storage"))
    joint_safety = _mapping(joint.get("safety"))
    joint_ready = _mapping(joint.get("training_ready_heartbeat"))
    joint_continuity = _mapping(joint.get("continuity"))
    _require(
        reasons,
        joint.get("schema_version") == 1
        and joint.get("stage") == "M1_joint_training_storage_soak"
        and joint.get("status") == "completed"
        and joint.get("passed") is True
        and joint.get("qualification_required") is True
        and joint.get("qualification_passed") is True,
        "joint training/storage supervisor must publish qualified completion evidence",
    )
    _require(
        reasons,
        _valid_completed_joint_process(joint_training_process)
        and _valid_completed_joint_process(joint_storage_process)
        and isinstance(joint.get("terminations"), list)
        and not joint["terminations"],
        "joint supervisor children must exit cleanly without forced peer termination",
    )
    _require(
        reasons,
        all(
            joint_safety.get(field) is True
            for field in (
                "training_ready_before_storage_start",
                "single_archive_owner",
                "peer_failure_stops_process_group",
                "bounded_training_readiness",
                "bounded_post_storage_training_wait",
                "atomic_joint_heartbeat",
                "crash_resume_fails_closed",
                "orphan_process_groups_rejected",
                "unobserved_time_excluded",
            )
        ),
        "joint supervisor safety contract must be complete",
    )
    _require(
        reasons,
        _valid_joint_soak_continuity(
            joint_continuity,
            storage_continuity=continuity,
        ),
        "joint supervisor continuity evidence must be complete and qualification-eligible",
    )
    _require(
        reasons,
        joint_ready.get("target_eligible") is True
        and joint_ready.get("contract") == training_contract,
        "joint supervisor readiness heartbeat must match the storage training contract",
    )
    _require(
        reasons,
        joint_evidence.get("storage_report_payload_sha256")
        == _payload_sha256(report)
        and linked_training_report is not None
        and joint_evidence.get("training_report_payload_sha256")
        == _payload_sha256(linked_training_report)
        and _is_sha256(
            joint_evidence.get("training_supervisor_report_payload_sha256")
        ),
        "joint supervisor must bind the submitted storage and training report payloads",
    )
    _require(
        reasons,
        _valid_joint_event_order(joint.get("events")),
        "joint supervisor event order must prove training readiness before storage start",
    )
    _require(
        reasons,
        _finite_above(telemetry.get("archived_bytes"), 0.0),
        "storage telemetry must record archived bytes",
    )
    _require(
        reasons,
        telemetry.get("archive_restore_probe_count") == len(archives),
        "every archive receipt must be represented by a restore probe",
    )
    _require(
        reasons,
        _finite_above(telemetry.get("trashed_bytes"), 0.0),
        "storage telemetry must record trashed bytes",
    )
    _require(
        reasons,
        _finite_above(telemetry.get("purged_bytes"), 0.0),
        "storage telemetry must record permanently released bytes",
    )
    _require(
        reasons,
        _finite_at_least(telemetry.get("maximum_disk_used_fraction"), 0.0),
        "storage telemetry must record maximum disk utilization",
    )
    return _gate(
        reasons=reasons,
        observed={
            "elapsed_seconds": report.get("elapsed_seconds"),
            "cycle_count": report.get("cycle_count"),
            "archived_checkpoint_group_count": len(_list(report.get("archived_checkpoint_groups"))),
            "restore_probe_count": len(archives),
            "trashed_artifact_count": len(trashed_ids),
            "purged_artifact_count": len(purged_ids),
            "archived_bytes": telemetry.get("archived_bytes"),
            "trashed_bytes": telemetry.get("trashed_bytes"),
            "purged_bytes": telemetry.get("purged_bytes"),
            "maximum_disk_used_fraction": telemetry.get("maximum_disk_used_fraction"),
            "archive_lag_seconds_p95": telemetry.get("archive_lag_seconds_p95"),
            "training_heartbeat_sample_count": telemetry.get(
                "training_heartbeat_sample_count"
            ),
            "training_heartbeat_unique_report_count": telemetry.get(
                "training_heartbeat_unique_report_count"
            ),
            "training_step_range": [
                telemetry.get("minimum_training_global_step"),
                telemetry.get("maximum_training_global_step"),
            ],
            "maximum_training_heartbeat_age_seconds": telemetry.get(
                "maximum_training_heartbeat_age_seconds"
            ),
            "training_contract": training_contract,
            "joint_supervisor_status": joint.get("status"),
            "joint_supervisor_payload_sha256": (
                None if not joint else _payload_sha256(joint)
            ),
        },
    )


def _training_contract_from_report(
    report: dict[str, Any] | None,
) -> dict[str, Any]:
    if report is None:
        return {}
    config = _mapping(report.get("config"))
    distributed = _mapping(report.get("distributed"))
    data = _mapping(report.get("data"))
    return {
        "architecture": config.get("architecture"),
        "delta_backend": config.get("delta_backend"),
        "model_variant": config.get("model_variant"),
        "strategy": config.get("strategy"),
        "dtype": config.get("dtype"),
        "sequence_length": config.get("sequence_length"),
        "micro_batch_size": config.get("micro_batch_size"),
        "gradient_accumulation_steps": config.get("gradient_accumulation_steps"),
        "total_steps": config.get("total_steps"),
        "checkpoint_every_steps": config.get("checkpoint_every_steps"),
        "storage_gc_every_steps": config.get("storage_gc_every_steps"),
        "qualification_id": config.get("qualification_id"),
        "code_revision": config.get("code_revision"),
        "backend": distributed.get("backend"),
        "world_size": distributed.get("world_size"),
        "device": distributed.get("device"),
        "manifest_content_sha256": data.get("manifest_content_sha256"),
    }


def _valid_storage_training_heartbeat(
    value: dict[str, Any],
    *,
    contract: dict[str, Any],
    timeout_seconds: Any,
) -> bool:
    return (
        value.get("schema_version") == 1
        and _is_sha256(value.get("report_sha256"))
        and isinstance(value.get("generated_at"), str)
        and bool(value["generated_at"])
        and _finite_at_least(value.get("generated_timestamp"), 0.0)
        and isinstance(value.get("observed_at"), str)
        and bool(value["observed_at"])
        and _finite_at_least(value.get("age_seconds"), 0.0)
        and _finite_above(timeout_seconds, 0.0)
        and float(value["age_seconds"]) <= float(timeout_seconds)
        and value.get("status") == "running"
        and value.get("runtime_executed") is True
        and _integer_at_least(value.get("current_global_step"), 0)
        and value.get("target_eligible") is True
        and bool(contract)
        and value.get("contract") == contract
    )


def _valid_joint_event_order(value: Any) -> bool:
    events = _list(value)
    names = [
        item.get("event")
        for event in events
        if isinstance(event, dict)
        for item in [event]
    ]
    try:
        starting = names.index("starting_training")
        ready = names.index("training_heartbeat_ready")
        storage_started = names.index("storage_supervisor_started")
        training_exited = names.index("training_supervisor_exited")
        storage_exited = names.index("storage_supervisor_exited")
        completed = names.index("completed")
    except ValueError:
        return False
    return (
        starting < ready < storage_started < training_exited < completed
        and storage_started < storage_exited < completed
    )


def _valid_completed_joint_process(value: dict[str, Any]) -> bool:
    return (
        _integer_at_least(value.get("pid"), 1)
        and value.get("process_group_id") == value.get("pid")
        and isinstance(value.get("boot_id"), str)
        and bool(value["boot_id"])
        and _integer_at_least(value.get("start_ticks"), 1)
        and value.get("returncode") == 0
        and value.get("process_group_isolated") is True
    )


def _valid_joint_soak_continuity(
    value: dict[str, Any],
    *,
    storage_continuity: dict[str, Any],
) -> bool:
    session_count = value.get("session_count")
    hashes = value.get("prior_report_sha256s")
    statuses = value.get("prior_session_statuses")
    storage_hashes = value.get("prior_storage_report_sha256s")
    recovery_checks = value.get("recovery_checks")
    expected_prior = session_count - 1 if _integer_at_least(session_count, 1) else -1
    if not (
        value.get("schema_version") == 1
        and _integer_at_least(session_count, 1)
        and session_count <= 100
        and isinstance(value.get("resumed"), bool)
        and value.get("resumed") is (session_count > 1)
        and value.get("qualification_eligible") is True
        and value.get("unobserved_time_counted") is False
        and isinstance(hashes, list)
        and len(hashes) == expected_prior
        and all(_is_sha256(item) for item in hashes)
        and isinstance(statuses, list)
        and len(statuses) == expected_prior
        and all(item == "running" for item in statuses)
        and isinstance(storage_hashes, list)
        and len(storage_hashes) == expected_prior
        and all(_is_sha256(item) for item in storage_hashes)
        and storage_hashes == storage_continuity.get("prior_report_sha256s")
        and isinstance(recovery_checks, list)
        and len(recovery_checks) == expected_prior
    ):
        return False
    return all(
        _valid_joint_recovery_check(check, hashes[index], storage_hashes[index])
        for index, check in enumerate(recovery_checks)
    )


def _valid_joint_recovery_check(
    value: Any,
    joint_sha256: str,
    storage_sha256: str,
) -> bool:
    if not isinstance(value, dict):
        return False
    processes = value.get("processes")
    if not isinstance(processes, list) or len(processes) != 2:
        return False
    names = {
        process.get("process")
        for process in processes
        if isinstance(process, dict)
    }
    return (
        value.get("prior_joint_report_sha256") == joint_sha256
        and value.get("prior_storage_report_sha256") == storage_sha256
        and value.get("prior_process_groups_stopped") is True
        and value.get("storage_resume_requested") is True
        and value.get("unobserved_time_counted") is False
        and names == {"training", "storage"}
        and all(
            isinstance(process, dict)
            and _integer_at_least(process.get("pid"), 1)
            and process.get("process_group_id") == process.get("pid")
            and isinstance(process.get("boot_id"), str)
            and bool(process["boot_id"])
            and _integer_at_least(process.get("start_ticks"), 1)
            and process.get("stopped") is True
            for process in processes
        )
    )


def _payload_sha256(payload: Any) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _evaluate_storage_drills(report: dict[str, Any] | None) -> dict[str, Any]:
    reasons: list[str] = []
    if report is None:
        return _gate(reasons=["target storage fault-drill report is missing"])
    config = _mapping(report.get("config"))
    environment = _mapping(report.get("environment"))
    checks = _mapping(report.get("checks"))
    storage = _mapping(report.get("storage"))
    _require(reasons, report.get("schema_version") == 1, "schema_version must be 1")
    _require(
        reasons,
        report.get("stage") == "M1_storage_fault_qualification",
        "stage must be M1_storage_fault_qualification",
    )
    _require(reasons, report.get("status") == "passed", "storage fault drills must pass")
    _require(reasons, report.get("passed") is True, "storage fault-drill report must pass")
    _require(
        reasons,
        config.get("environment_scope") == "target",
        "storage fault drills must run with target environment scope",
    )
    _require(
        reasons,
        isinstance(config.get("storage_label"), str) and bool(config["storage_label"].strip()),
        "storage_label must identify the qualified target",
    )
    _require(
        reasons,
        environment.get("separate_filesystem_devices") is True,
        "scratch and durable archive drills must use separate filesystem devices",
    )
    _require(
        reasons,
        environment.get("target_storage_evidence") is True,
        "target_storage_evidence must be true",
    )
    for name in REQUIRED_STORAGE_DRILLS:
        _require(
            reasons,
            _at(checks, name, "passed") is True,
            f"storage drill {name} must pass",
        )
    _require(reasons, storage.get("cleanup_passed") is True, "drill workspace cleanup must pass")
    _require(
        reasons,
        storage.get("workspace_retained") is False,
        "drill workspaces must not be retained",
    )
    return _gate(
        reasons=reasons,
        observed={
            "storage_label": config.get("storage_label"),
            "environment_scope": config.get("environment_scope"),
            "separate_filesystem_devices": environment.get("separate_filesystem_devices"),
            "passed_drill_count": report.get("passed_drill_count"),
            "required_drill_count": report.get("required_drill_count"),
        },
    )


def _mapping(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _at(value: Any, *path: str) -> Any:
    current = value
    for field in path:
        if not isinstance(current, dict):
            return None
        current = current.get(field)
    return current


def _integer_at_least(value: Any, minimum: int) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool) and value >= minimum


def _valid_checkpoint_admission(value: Any) -> bool:
    admission = _mapping(value)
    disk_after = _mapping(admission.get("disk_after"))
    reserve = admission.get("checkpoint_reserve_bytes")
    hard_floor = admission.get("hard_watermark_free_floor_bytes")
    required = admission.get("required_free_bytes")
    total = disk_after.get("total_bytes")
    used = disk_after.get("used_bytes")
    free = disk_after.get("free_bytes")
    hard_fraction = admission.get("hard_fraction")
    return (
        admission.get("schema_version") == 1
        and admission.get("stage") == "M1_checkpoint_storage_admission"
        and admission.get("admitted") is True
        and _integer_at_least(reserve, 1)
        and _integer_at_least(hard_floor, 1)
        and _integer_at_least(required, 1)
        and required == reserve + hard_floor
        and _integer_at_least(total, 1)
        and _integer_at_least(used, 0)
        and _integer_at_least(free, 0)
        and used <= total
        and free <= total
        and free >= required
        and _finite_between(hard_fraction, 0.0, 1.0)
        and used / total < hard_fraction
    )


def _valid_storage_continuity(value: Any, *, elapsed_seconds: Any) -> bool:
    continuity = _mapping(value)
    session_count = continuity.get("session_count")
    hashes = continuity.get("prior_report_sha256s")
    statuses = continuity.get("prior_session_statuses")
    accumulated = continuity.get("accumulated_elapsed_at_session_start")
    return (
        continuity.get("schema_version") == 1
        and _integer_at_least(session_count, 1)
        and isinstance(continuity.get("resumed"), bool)
        and continuity.get("resumed") is (session_count > 1)
        and continuity.get("qualification_eligible") is True
        and continuity.get("unobserved_time_counted") is False
        and _finite_at_least(accumulated, 0.0)
        and _finite_at_least(continuity.get("session_started_at"), 0.0)
        and _finite_at_least(elapsed_seconds, float(accumulated))
        and isinstance(hashes, list)
        and len(hashes) == session_count - 1
        and all(_is_sha256(item) for item in hashes)
        and isinstance(statuses, list)
        and len(statuses) == session_count - 1
        and all(item == "running" for item in statuses)
    )


def _finite_at_least(value: Any, minimum: float) -> TypeGuard[int | float]:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        and float(value) >= minimum
    )


def _finite_above(value: Any, minimum: float) -> TypeGuard[int | float]:
    return _finite_at_least(value, minimum) and float(value) > minimum


def _finite_between(
    value: Any,
    minimum_exclusive: float,
    maximum_inclusive: float,
) -> TypeGuard[int | float]:
    return _finite_above(value, minimum_exclusive) and float(value) <= maximum_inclusive


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _require(reasons: list[str], condition: bool, reason: str) -> None:
    if not condition:
        reasons.append(reason)


def _gate(*, reasons: list[str], observed: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "passed": not reasons,
        "reasons": reasons,
        "observed": observed or {},
    }
