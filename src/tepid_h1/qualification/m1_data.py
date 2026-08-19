"""Fail-closed qualification for the governed M1 token corpus."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..data.decontamination import file_sha256
from ..data.token_shards import TokenCorpusManifest, load_token_manifest

M1_MODEL_VOCAB_SIZE = 81_920
M1_TOKENIZER_VOCAB_SIZE = 80_000
M1_RESERVED_TOKEN_IDS = M1_MODEL_VOCAB_SIZE - M1_TOKENIZER_VOCAB_SIZE
REQUIRED_TOKENIZER_CANDIDATES = {64_000, 80_000, 96_000}


def build_m1_data_qualification_report(
    *,
    audit_report_path: str | Path,
    tokenizer_report_path: str | Path,
    decontamination_report_path: str | Path,
    manifest_path: str | Path,
) -> dict[str, Any]:
    """Load all data evidence and bind it to one immutable token manifest."""
    audit, audit_source = _load_json(audit_report_path)
    tokenizer, tokenizer_source = _load_json(tokenizer_report_path)
    decontamination, decontamination_source = _load_json(decontamination_report_path)
    manifest, manifest_source = _load_manifest(manifest_path)

    checks = {
        "inventory_audit": _evaluate_inventory_audit(audit),
        "tokenizer_selection": _evaluate_tokenizer_selection(tokenizer),
        "decontamination": _evaluate_decontamination(decontamination),
        "manifest_integrity": _evaluate_manifest_integrity(manifest),
        "lineage_binding": _evaluate_lineage_binding(
            manifest,
            audit_source=audit_source,
            tokenizer_source=tokenizer_source,
            decontamination_source=decontamination_source,
            decontamination_report=decontamination,
        ),
        "m1_vocabulary_contract": _evaluate_m1_vocabulary_contract(manifest, tokenizer),
    }
    failed = [name for name, check in checks.items() if not check["passed"]]
    passed = not failed
    return {
        "schema_version": 1,
        "stage": "M1_350m_data_qualification",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "status": "passed" if passed else "failed",
        "passed": passed,
        "criteria": {
            "model_vocab_size": M1_MODEL_VOCAB_SIZE,
            "tokenizer_vocab_size": M1_TOKENIZER_VOCAB_SIZE,
            "reserved_token_id_count": M1_RESERVED_TOKEN_IDS,
            "required_tokenizer_candidate_sizes": sorted(REQUIRED_TOKENIZER_CANDIDATES),
            "manifest_schema_version": 2,
        },
        "sources": {
            "audit_report": audit_source,
            "tokenizer_report": tokenizer_source,
            "decontamination_report": decontamination_source,
            "token_manifest": manifest_source,
        },
        "manifest": {
            "schema_version": manifest.schema_version if manifest is not None else None,
            "corpus_id": manifest.corpus_id if manifest is not None else None,
            "content_sha256": manifest.content_sha256 if manifest is not None else None,
            "model_vocab_size": manifest.vocab_size if manifest is not None else None,
            "tokenizer_vocab_size": (
                manifest.tokenizer_vocab_size if manifest is not None else None
            ),
            "tokenizer_name": manifest.tokenizer_name if manifest is not None else None,
            "tokenizer_sha256": manifest.tokenizer_sha256 if manifest is not None else None,
            "total_tokens": manifest.total_tokens if manifest is not None else None,
            "shard_count": len(manifest.shards) if manifest is not None else 0,
        },
        "checks": checks,
        "failed_checks": failed,
        "limitations": [
            "Qualification proves content-addressed lineage for the supplied source files and reports.",
            "It does not replace target-GPU convergence, quality or throughput evidence.",
        ],
    }


def _load_json(path_value: str | Path) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    path = Path(path_value).expanduser().resolve()
    source: dict[str, Any] = {
        "path": str(path),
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


def _load_manifest(
    path_value: str | Path,
) -> tuple[TokenCorpusManifest | None, dict[str, Any]]:
    path = Path(path_value).expanduser().resolve()
    source: dict[str, Any] = {
        "path": str(path),
        "loaded": False,
        "sha256": None,
        "error": None,
    }
    try:
        manifest = load_token_manifest(path, verify_checksums=True)
        source["sha256"] = file_sha256(path)
        source["loaded"] = True
        return manifest, source
    except (OSError, TypeError, ValueError, UnicodeError) as error:
        source["error"] = f"{type(error).__name__}: {error}"
        return None, source


def _evaluate_inventory_audit(report: dict[str, Any] | None) -> dict[str, Any]:
    reasons: list[str] = []
    if report is None:
        return _check(["data-audit report is missing or invalid"])
    _require(reasons, report.get("schema_version") == 1, "data-audit schema_version must be 1")
    _require(reasons, report.get("passed") is True, "data inventory audit must pass")
    source_count = report.get("source_count")
    _require(reasons, _positive_int(source_count), "data inventory must contain approved sources")
    _require(
        reasons,
        report.get("approved_source_count") == source_count,
        "every inventory source must be approved",
    )
    _require(
        reasons,
        _is_sha256(report.get("inventory_file_sha256")),
        "inventory_file_sha256 must bind the audited inventory",
    )
    _require(
        reasons,
        isinstance(report.get("findings"), list) and not report["findings"],
        "data inventory audit must contain no findings",
    )
    return _check(reasons, {"inventory_id": report.get("inventory_id"), "source_count": source_count})


def _evaluate_tokenizer_selection(report: dict[str, Any] | None) -> dict[str, Any]:
    reasons: list[str] = []
    if report is None:
        return _check(["tokenizer benchmark report is missing or invalid"])
    candidates = report.get("candidates")
    selection = _mapping(report.get("selection"))
    candidate_items = candidates if isinstance(candidates, list) else []
    sizes = {_mapping(candidate).get("vocab_size") for candidate in candidate_items}
    _require(reasons, report.get("schema_version") == 1, "tokenizer schema_version must be 1")
    _require(
        reasons,
        len(candidate_items) == 3 and sizes == REQUIRED_TOKENIZER_CANDIDATES,
        "tokenizer benchmark must compare exactly 64K, 80K and 96K",
    )
    _require(
        reasons,
        selection.get("selected_vocab_size") == M1_TOKENIZER_VOCAB_SIZE,
        f"M1 requires the selected tokenizer vocabulary to be {M1_TOKENIZER_VOCAB_SIZE}",
    )
    selected = _selected_candidate(report)
    _require(reasons, selected is not None, "selected tokenizer candidate must be present")
    _require(
        reasons,
        _is_sha256(_mapping(selected).get("tokenizer_sha256")),
        "selected tokenizer artifact must have a SHA-256",
    )
    return _check(
        reasons,
        {
            "selected": selection.get("selected"),
            "selected_vocab_size": selection.get("selected_vocab_size"),
            "tokenizer_sha256": _mapping(selected).get("tokenizer_sha256"),
        },
    )


def _evaluate_decontamination(report: dict[str, Any] | None) -> dict[str, Any]:
    reasons: list[str] = []
    if report is None:
        return _check(["decontamination report is missing or invalid"])
    _require(reasons, report.get("schema_version") == 1, "decontamination schema_version must be 1")
    _require(reasons, report.get("clean") is True, "training corpus must be contamination-free")
    _require(
        reasons,
        report.get("contaminated_training_records") == 0,
        "contaminated_training_records must be zero",
    )
    _require(reasons, report.get("contamination_rate") == 0.0, "contamination_rate must be zero")
    _require(
        reasons,
        report.get("streaming") is True,
        "decontamination must scan training files in streaming mode",
    )
    max_reported_matches = report.get("max_reported_matches")
    _require(
        reasons,
        isinstance(max_reported_matches, int)
        and not isinstance(max_reported_matches, bool)
        and 0 <= max_reported_matches <= 1_000,
        "max_reported_matches must bound retained details to at most 1000",
    )
    _require(
        reasons,
        report.get("reported_match_count") == 0
        and report.get("matches_truncated") is False
        and report.get("exact_matches") == 0
        and report.get("near_matches") == 0
        and report.get("matches") == [],
        "a clean report must contain zero aggregate or retained matches",
    )
    hashes = report.get("training_file_sha256s")
    _require(
        reasons,
        isinstance(hashes, list) and bool(hashes) and all(_is_sha256(item) for item in hashes),
        "training_file_sha256s must bind every decontaminated source file",
    )
    return _check(
        reasons,
        {
            "training_records": report.get("training_records"),
            "file_count": len(hashes) if isinstance(hashes, list) else 0,
            "streaming": report.get("streaming"),
            "max_reported_matches": max_reported_matches,
        },
    )


def _evaluate_manifest_integrity(manifest: TokenCorpusManifest | None) -> dict[str, Any]:
    reasons: list[str] = []
    if manifest is None:
        return _check(["token manifest or a referenced shard is missing, invalid or corrupted"])
    _require(reasons, manifest.schema_version == 2, "M1 data requires token manifest schema v2")
    _require(reasons, bool(manifest.shards), "token manifest must contain shards")
    _require(reasons, manifest.total_tokens > 0, "token manifest must contain tokens")
    _require(
        reasons,
        all(shard.max_token_id is not None for shard in manifest.shards),
        "every shard must declare a content-addressed max_token_id",
    )
    return _check(
        reasons,
        {
            "content_sha256": manifest.content_sha256,
            "shard_count": len(manifest.shards),
            "total_tokens": manifest.total_tokens,
        },
    )


def _evaluate_lineage_binding(
    manifest: TokenCorpusManifest | None,
    *,
    audit_source: dict[str, Any],
    tokenizer_source: dict[str, Any],
    decontamination_source: dict[str, Any],
    decontamination_report: dict[str, Any] | None,
) -> dict[str, Any]:
    reasons: list[str] = []
    if manifest is None:
        return _check(["token manifest is unavailable for lineage validation"])
    _require(
        reasons,
        manifest.data_audit_report_sha256 == audit_source.get("sha256"),
        "manifest data-audit report digest must match the supplied report",
    )
    _require(
        reasons,
        manifest.tokenizer_benchmark_report_sha256 == tokenizer_source.get("sha256"),
        "manifest tokenizer benchmark digest must match the supplied report",
    )
    _require(
        reasons,
        manifest.decontamination_report_sha256 == decontamination_source.get("sha256"),
        "manifest decontamination report digest must match the supplied report",
    )
    training_hashes = (
        decontamination_report.get("training_file_sha256s")
        if decontamination_report is not None
        else None
    )
    _require(
        reasons,
        isinstance(training_hashes, list)
        and tuple(training_hashes) == manifest.source_file_sha256s,
        "manifest source files must exactly match the decontaminated files in order",
    )
    return _check(reasons, {"source_file_count": len(manifest.source_file_sha256s)})


def _evaluate_m1_vocabulary_contract(
    manifest: TokenCorpusManifest | None,
    tokenizer_report: dict[str, Any] | None,
) -> dict[str, Any]:
    reasons: list[str] = []
    if manifest is None:
        return _check(["token manifest is unavailable for M1 vocabulary validation"])
    selected = _selected_candidate(tokenizer_report)
    selection = _mapping(_mapping(tokenizer_report).get("selection"))
    _require(
        reasons,
        manifest.vocab_size == M1_MODEL_VOCAB_SIZE,
        f"model embedding capacity must be {M1_MODEL_VOCAB_SIZE}",
    )
    _require(
        reasons,
        manifest.tokenizer_vocab_size == M1_TOKENIZER_VOCAB_SIZE,
        f"tokenizer vocabulary must be {M1_TOKENIZER_VOCAB_SIZE}",
    )
    _require(
        reasons,
        manifest.tokenizer_name == selection.get("selected"),
        "manifest tokenizer name must match the selected candidate",
    )
    _require(
        reasons,
        manifest.tokenizer_sha256 == _mapping(selected).get("tokenizer_sha256"),
        "manifest tokenizer artifact digest must match the selected candidate",
    )
    _require(
        reasons,
        all(
            shard.max_token_id is not None and shard.max_token_id < M1_TOKENIZER_VOCAB_SIZE
            for shard in manifest.shards
        ),
        "shards must not emit model-reserved token IDs",
    )
    return _check(
        reasons,
        {
            "model_vocab_size": manifest.vocab_size,
            "tokenizer_vocab_size": manifest.tokenizer_vocab_size,
            "reserved_token_id_count": M1_RESERVED_TOKEN_IDS,
            "maximum_emitted_token_id": max(
                (shard.max_token_id or 0 for shard in manifest.shards),
                default=None,
            ),
        },
    )


def _selected_candidate(report: dict[str, Any] | None) -> dict[str, Any] | None:
    if report is None:
        return None
    selection = _mapping(report.get("selection"))
    selected_name = selection.get("selected")
    selected_vocab_size = selection.get("selected_vocab_size")
    candidates = report.get("candidates")
    if not isinstance(candidates, list):
        return None
    matches = [
        candidate
        for candidate in candidates
        if isinstance(candidate, dict)
        and candidate.get("name") == selected_name
        and candidate.get("vocab_size") == selected_vocab_size
    ]
    return matches[0] if len(matches) == 1 else None


def _mapping(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _positive_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _require(reasons: list[str], condition: bool, reason: str) -> None:
    if not condition:
        reasons.append(reason)


def _check(reasons: list[str], observed: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"passed": not reasons, "reasons": reasons, "observed": observed or {}}
