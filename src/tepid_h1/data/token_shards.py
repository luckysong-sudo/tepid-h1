"""Immutable token shards and deterministic distributed batch cursors."""
from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from bisect import bisect_right
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Self, cast

import numpy as np

from .decontamination import file_sha256

TOKEN_SHARD_FORMAT = "uint32_le_v1"


@dataclass(frozen=True)
class TokenShard:
    path: str
    sha256: str
    token_count: int
    byte_count: int
    format: str = TOKEN_SHARD_FORMAT
    max_token_id: int | None = None

    def to_dict(self, *, schema_version: int = 2) -> dict[str, Any]:
        payload = {
            "path": self.path,
            "sha256": self.sha256,
            "token_count": self.token_count,
            "byte_count": self.byte_count,
            "format": self.format,
        }
        if schema_version >= 2:
            payload["max_token_id"] = self.max_token_id
        return payload


@dataclass(frozen=True)
class TokenCorpusManifest:
    schema_version: int
    corpus_id: str
    vocab_size: int
    eos_token_id: int
    shards: tuple[TokenShard, ...]
    total_tokens: int
    content_sha256: str
    tokenizer_vocab_size: int | None = None
    tokenizer_name: str | None = None
    tokenizer_sha256: str | None = None
    source_file_sha256s: tuple[str, ...] = ()
    data_audit_report_sha256: str | None = None
    tokenizer_benchmark_report_sha256: str | None = None
    decontamination_report_sha256: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "schema_version": self.schema_version,
            "corpus_id": self.corpus_id,
            "vocab_size": self.vocab_size,
            "eos_token_id": self.eos_token_id,
            "shards": [
                shard.to_dict(schema_version=self.schema_version) for shard in self.shards
            ],
            "total_tokens": self.total_tokens,
            "content_sha256": self.content_sha256,
        }
        if self.schema_version >= 2:
            payload.update(
                {
                    "tokenizer_vocab_size": self.tokenizer_vocab_size,
                    "tokenizer_name": self.tokenizer_name,
                    "tokenizer_sha256": self.tokenizer_sha256,
                    "source_file_sha256s": list(self.source_file_sha256s),
                    "data_audit_report_sha256": self.data_audit_report_sha256,
                    "tokenizer_benchmark_report_sha256": (
                        self.tokenizer_benchmark_report_sha256
                    ),
                    "decontamination_report_sha256": self.decontamination_report_sha256,
                }
            )
        return payload


@dataclass(frozen=True)
class DistributedBatchConfig:
    sequence_length: int
    micro_batch_size: int
    gradient_accumulation_steps: int
    world_size: int
    rank: int
    seed: int

    def __post_init__(self) -> None:
        for name in (
            "sequence_length",
            "micro_batch_size",
            "gradient_accumulation_steps",
            "world_size",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if isinstance(self.rank, bool) or not isinstance(self.rank, int):
            raise TypeError("rank must be an integer")
        if not 0 <= self.rank < self.world_size:
            raise ValueError("rank must be in [0, world_size)")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed must be a non-negative integer")

    @property
    def global_sequences_per_step(self) -> int:
        return self.micro_batch_size * self.gradient_accumulation_steps * self.world_size


def write_token_shard(
    records: Iterable[Sequence[int]],
    destination: str | Path,
    *,
    vocab_size: int,
    eos_token_id: int,
) -> TokenShard:
    """Write tokenized records atomically with one EOS separator per document."""
    _validate_vocab(vocab_size, eos_token_id)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.",
        suffix=".partial",
        dir=destination.parent,
    )
    token_count = 0
    record_count = 0
    max_token_id = -1
    try:
        with os.fdopen(descriptor, "wb") as handle:
            for record_index, record in enumerate(records):
                tokens = _validated_record(record, record_index=record_index, vocab_size=vocab_size)
                if tokens[-1] != eos_token_id:
                    tokens.append(eos_token_id)
                np.asarray(tokens, dtype="<u4").tofile(handle)
                token_count += len(tokens)
                record_count += 1
                max_token_id = max(max_token_id, max(tokens))
            handle.flush()
            os.fsync(handle.fileno())
        if record_count == 0:
            raise ValueError("token shard requires at least one record")
        os.replace(temporary_name, destination)
    except BaseException:
        Path(temporary_name).unlink(missing_ok=True)
        raise

    byte_count = destination.stat().st_size
    if byte_count != token_count * 4:
        raise RuntimeError("token shard byte count does not match uint32 token count")
    return TokenShard(
        path=str(destination.resolve()),
        sha256=file_sha256(destination),
        token_count=token_count,
        byte_count=byte_count,
        max_token_id=max_token_id,
    )


def write_token_manifest(
    destination: str | Path,
    *,
    corpus_id: str,
    vocab_size: int,
    eos_token_id: int,
    shard_paths: Sequence[str | Path],
    tokenizer_vocab_size: int | None = None,
    tokenizer_name: str | None = None,
    tokenizer_sha256: str | None = None,
    source_file_sha256s: Sequence[str] = (),
    data_audit_report_sha256: str | None = None,
    tokenizer_benchmark_report_sha256: str | None = None,
    decontamination_report_sha256: str | None = None,
) -> TokenCorpusManifest:
    """Validate local shards and publish an immutable, content-addressed manifest."""
    tokenizer_vocab_size = vocab_size if tokenizer_vocab_size is None else tokenizer_vocab_size
    _validate_tokenizer_contract(vocab_size, tokenizer_vocab_size, eos_token_id)
    validated_vocab_size = cast(int, vocab_size)
    validated_tokenizer_vocab_size = cast(int, tokenizer_vocab_size)
    validated_eos_token_id = cast(int, eos_token_id)
    if not isinstance(corpus_id, str) or not corpus_id.strip():
        raise ValueError("corpus_id must be a non-empty string")
    if not shard_paths:
        raise ValueError("manifest requires at least one shard")

    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    root = destination.parent.resolve()
    shards: list[TokenShard] = []
    for shard_path in shard_paths:
        resolved = Path(shard_path).resolve(strict=True)
        try:
            relative = resolved.relative_to(root)
        except ValueError as error:
            raise ValueError("token shards must be below the manifest directory") from error
        byte_count = resolved.stat().st_size
        if byte_count <= 0 or byte_count % 4:
            raise ValueError(f"token shard {resolved} must contain complete uint32 values")
        values = np.memmap(resolved, mode="r", dtype="<u4")
        try:
            max_token_id = int(values.max())
        finally:
            mmap = getattr(values, "_mmap", None)
            if mmap is not None:
                mmap.close()
        if max_token_id >= validated_tokenizer_vocab_size:
            raise ValueError(
                f"token shard {resolved} contains token {max_token_id} outside tokenizer "
                f"vocabulary [0, {validated_tokenizer_vocab_size})"
            )
        shards.append(
            TokenShard(
                path=relative.as_posix(),
                sha256=file_sha256(resolved),
                token_count=byte_count // 4,
                byte_count=byte_count,
                max_token_id=max_token_id,
            )
        )

    validated_sources = _validate_sha256_sequence(
        source_file_sha256s,
        field="source_file_sha256s",
    )
    for field, value in (
        ("tokenizer_sha256", tokenizer_sha256),
        ("data_audit_report_sha256", data_audit_report_sha256),
        ("tokenizer_benchmark_report_sha256", tokenizer_benchmark_report_sha256),
        ("decontamination_report_sha256", decontamination_report_sha256),
    ):
        _validate_optional_sha256(value, field=field)
    if tokenizer_name is not None and (not isinstance(tokenizer_name, str) or not tokenizer_name.strip()):
        raise ValueError("tokenizer_name must be a non-empty string when supplied")

    total_tokens = sum(shard.token_count for shard in shards)
    content = _manifest_content(
        schema_version=2,
        corpus_id=corpus_id.strip(),
        vocab_size=validated_vocab_size,
        tokenizer_vocab_size=validated_tokenizer_vocab_size,
        tokenizer_name=tokenizer_name.strip() if tokenizer_name is not None else None,
        tokenizer_sha256=tokenizer_sha256,
        eos_token_id=validated_eos_token_id,
        shards=tuple(shards),
        total_tokens=total_tokens,
        source_file_sha256s=validated_sources,
        data_audit_report_sha256=data_audit_report_sha256,
        tokenizer_benchmark_report_sha256=tokenizer_benchmark_report_sha256,
        decontamination_report_sha256=decontamination_report_sha256,
    )
    manifest = TokenCorpusManifest(
        **content,
        content_sha256=_canonical_sha256(content),
    )
    _atomic_write_json(destination, manifest.to_dict())
    return manifest


def pack_jsonl_token_corpus(
    input_paths: Sequence[str | Path],
    output_directory: str | Path,
    *,
    corpus_id: str,
    vocab_size: int,
    eos_token_id: int,
    manifest_name: str = "manifest.json",
    tokenizer_vocab_size: int | None = None,
    tokenizer_name: str | None = None,
    tokenizer_sha256: str | None = None,
    data_audit_report_sha256: str | None = None,
    tokenizer_benchmark_report_sha256: str | None = None,
    decontamination_report_sha256: str | None = None,
) -> TokenCorpusManifest:
    """Stream pre-tokenized JSONL files into one immutable shard per input file."""
    if not input_paths:
        raise ValueError("at least one input JSONL file is required")
    if not manifest_name or Path(manifest_name).name != manifest_name:
        raise ValueError("manifest_name must be a file name without directories")
    output_directory = Path(output_directory)
    if output_directory.exists() and any(output_directory.iterdir()):
        raise FileExistsError("output directory must be empty")
    output_directory.mkdir(parents=True, exist_ok=True)
    tokenizer_vocab_size = vocab_size if tokenizer_vocab_size is None else tokenizer_vocab_size
    _validate_tokenizer_contract(vocab_size, tokenizer_vocab_size, eos_token_id)

    generated: list[Path] = []
    source_file_sha256s: list[str] = []
    try:
        for index, input_path in enumerate(input_paths):
            source = Path(input_path).resolve(strict=True)
            source_file_sha256s.append(file_sha256(source))
            destination = output_directory / f"tokens-{index:05d}.bin"
            write_token_shard(
                _iter_jsonl_tokens(source),
                destination,
                vocab_size=tokenizer_vocab_size,
                eos_token_id=eos_token_id,
            )
            generated.append(destination)
        return write_token_manifest(
            output_directory / manifest_name,
            corpus_id=corpus_id,
            vocab_size=vocab_size,
            eos_token_id=eos_token_id,
            shard_paths=generated,
            tokenizer_vocab_size=tokenizer_vocab_size,
            tokenizer_name=tokenizer_name,
            tokenizer_sha256=tokenizer_sha256,
            source_file_sha256s=source_file_sha256s,
            data_audit_report_sha256=data_audit_report_sha256,
            tokenizer_benchmark_report_sha256=tokenizer_benchmark_report_sha256,
            decontamination_report_sha256=decontamination_report_sha256,
        )
    except BaseException:
        for generated_path in generated:
            generated_path.unlink(missing_ok=True)
        (output_directory / manifest_name).unlink(missing_ok=True)
        raise


def load_token_manifest(
    path: str | Path,
    *,
    verify_checksums: bool = True,
) -> TokenCorpusManifest:
    """Load a manifest, reject path escape and optionally verify every shard digest."""
    path = Path(path)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid token manifest JSON: {path}") from error
    if not isinstance(payload, dict) or payload.get("schema_version") not in {1, 2}:
        raise ValueError("unsupported token manifest schema")

    schema_version = cast(int, payload["schema_version"])
    corpus_id = payload.get("corpus_id")
    vocab_size = payload.get("vocab_size")
    eos_token_id = payload.get("eos_token_id")
    total_tokens = payload.get("total_tokens")
    content_sha256 = payload.get("content_sha256")
    if not isinstance(corpus_id, str) or not corpus_id.strip():
        raise ValueError("manifest corpus_id must be a non-empty string")
    tokenizer_vocab_size = payload.get("tokenizer_vocab_size") if schema_version >= 2 else None
    if schema_version == 1:
        _validate_vocab(vocab_size, eos_token_id)
    else:
        _validate_tokenizer_contract(vocab_size, tokenizer_vocab_size, eos_token_id)
    validated_vocab_size = cast(int, vocab_size)
    validated_tokenizer_vocab_size = cast(int | None, tokenizer_vocab_size)
    validated_eos_token_id = cast(int, eos_token_id)
    if isinstance(total_tokens, bool) or not isinstance(total_tokens, int) or total_tokens <= 0:
        raise ValueError("manifest total_tokens must be a positive integer")
    if not isinstance(content_sha256, str) or len(content_sha256) != 64:
        raise ValueError("manifest content_sha256 must be a SHA-256 hex digest")

    root = path.parent.resolve()
    raw_shards = payload.get("shards")
    if not isinstance(raw_shards, list) or not raw_shards:
        raise ValueError("manifest shards must be a non-empty list")
    shards: list[TokenShard] = []
    for index, raw in enumerate(raw_shards):
        shard = _load_shard_entry(raw, index=index, schema_version=schema_version)
        relative = Path(shard.path)
        if relative.is_absolute():
            raise ValueError("manifest shard paths must be relative")
        resolved = (root / relative).resolve(strict=True)
        try:
            resolved.relative_to(root)
        except ValueError as error:
            raise ValueError("manifest shard path escapes its root") from error
        if resolved.stat().st_size != shard.byte_count:
            raise ValueError(f"token shard size mismatch: {shard.path}")
        if verify_checksums and file_sha256(resolved) != shard.sha256:
            raise ValueError(f"token shard checksum mismatch: {shard.path}")
        if (
            validated_tokenizer_vocab_size is not None
            and shard.max_token_id is not None
            and shard.max_token_id >= validated_tokenizer_vocab_size
        ):
            raise ValueError(f"token shard max_token_id exceeds tokenizer vocabulary: {shard.path}")
        shards.append(shard)

    if sum(shard.token_count for shard in shards) != total_tokens:
        raise ValueError("manifest total_tokens does not match shard entries")
    if schema_version >= 2:
        tokenizer_name = _optional_non_empty_text(payload.get("tokenizer_name"), "tokenizer_name")
        tokenizer_sha256 = _optional_sha256(payload.get("tokenizer_sha256"), "tokenizer_sha256")
        source_file_sha256s = _validate_sha256_sequence(
            payload.get("source_file_sha256s"),
            field="source_file_sha256s",
        )
        data_audit_report_sha256 = _optional_sha256(
            payload.get("data_audit_report_sha256"),
            "data_audit_report_sha256",
        )
        tokenizer_benchmark_report_sha256 = _optional_sha256(
            payload.get("tokenizer_benchmark_report_sha256"),
            "tokenizer_benchmark_report_sha256",
        )
        decontamination_report_sha256 = _optional_sha256(
            payload.get("decontamination_report_sha256"),
            "decontamination_report_sha256",
        )
    else:
        tokenizer_name = None
        tokenizer_sha256 = None
        source_file_sha256s = ()
        data_audit_report_sha256 = None
        tokenizer_benchmark_report_sha256 = None
        decontamination_report_sha256 = None

    content = _manifest_content(
        schema_version=schema_version,
        corpus_id=corpus_id,
        vocab_size=validated_vocab_size,
        tokenizer_vocab_size=validated_tokenizer_vocab_size,
        tokenizer_name=tokenizer_name,
        tokenizer_sha256=tokenizer_sha256,
        eos_token_id=validated_eos_token_id,
        shards=tuple(shards),
        total_tokens=total_tokens,
        source_file_sha256s=source_file_sha256s,
        data_audit_report_sha256=data_audit_report_sha256,
        tokenizer_benchmark_report_sha256=tokenizer_benchmark_report_sha256,
        decontamination_report_sha256=decontamination_report_sha256,
    )
    if _canonical_sha256(content) != content_sha256:
        raise ValueError("token manifest content digest mismatch")
    return TokenCorpusManifest(**content, content_sha256=content_sha256)


class MemoryMappedTokenCorpus:
    """Read fixed packed sequences from immutable memory-mapped shards."""

    def __init__(
        self,
        manifest_path: str | Path,
        *,
        sequence_length: int,
        verify_checksums: bool = True,
    ) -> None:
        if isinstance(sequence_length, bool) or not isinstance(sequence_length, int):
            raise TypeError("sequence_length must be an integer")
        if sequence_length <= 0:
            raise ValueError("sequence_length must be positive")
        self.manifest_path = Path(manifest_path).resolve(strict=True)
        self.manifest = load_token_manifest(
            self.manifest_path,
            verify_checksums=verify_checksums,
        )
        self.sequence_length = sequence_length
        self._sample_width = sequence_length + 1
        root = self.manifest_path.parent
        self._arrays = tuple(
            np.memmap(root / shard.path, mode="r", dtype="<u4") for shard in self.manifest.shards
        )
        shard_samples = tuple(len(array) // self._sample_width for array in self._arrays)
        self._cumulative_samples: tuple[int, ...] = tuple(
            sum(shard_samples[: index + 1]) for index in range(len(shard_samples))
        )
        self.sample_count = self._cumulative_samples[-1]
        if self.sample_count == 0:
            self.close()
            raise ValueError("token corpus has no complete packed sequence")

    def read_sequence(self, index: int) -> np.ndarray:
        if isinstance(index, bool) or not isinstance(index, int):
            raise TypeError("sequence index must be an integer")
        if not 0 <= index < self.sample_count:
            raise IndexError("sequence index out of range")
        shard_index = bisect_right(self._cumulative_samples, index)
        previous = 0 if shard_index == 0 else self._cumulative_samples[shard_index - 1]
        local_index = index - previous
        offset = local_index * self._sample_width
        values = self._arrays[shard_index][offset : offset + self._sample_width]
        return np.asarray(values, dtype=np.int64).copy()

    def close(self) -> None:
        arrays = getattr(self, "_arrays", ())
        for array in arrays:
            mmap = getattr(array, "_mmap", None)
            if mmap is not None:
                mmap.close()
        self._arrays = ()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class DeterministicBatchCursor:
    """Map optimizer steps to disjoint per-rank batches without stored shuffle arrays."""

    def __init__(
        self,
        corpus: MemoryMappedTokenCorpus,
        config: DistributedBatchConfig,
        *,
        global_step: int = 0,
    ) -> None:
        if corpus.sequence_length != config.sequence_length:
            raise ValueError("corpus and batch cursor sequence lengths must match")
        self.corpus = corpus
        self.config = config
        self.global_step = _non_negative_step(global_step)

    def sample_indices_for_step(self, step: int | None = None) -> tuple[tuple[int, ...], ...]:
        step = self.global_step if step is None else _non_negative_step(step)
        global_base = step * self.config.global_sequences_per_step
        batches: list[tuple[int, ...]] = []
        for accumulation_index in range(self.config.gradient_accumulation_steps):
            accumulation_base = (
                global_base
                + accumulation_index * self.config.world_size * self.config.micro_batch_size
                + self.config.rank * self.config.micro_batch_size
            )
            batches.append(
                tuple(
                    self._permuted_index(accumulation_base + offset)
                    for offset in range(self.config.micro_batch_size)
                )
            )
        return tuple(batches)

    def batches_for_step(self, step: int | None = None) -> tuple[np.ndarray, ...]:
        return tuple(
            np.stack([self.corpus.read_sequence(index) for index in batch_indices])
            for batch_indices in self.sample_indices_for_step(step)
        )

    def advance(self) -> None:
        self.global_step += 1

    def state_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "manifest_content_sha256": self.corpus.manifest.content_sha256,
            "global_step": self.global_step,
            "batch_config": asdict(self.config),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if not isinstance(state, dict) or state.get("schema_version") != 1:
            raise ValueError("unsupported data cursor state schema")
        if state.get("manifest_content_sha256") != self.corpus.manifest.content_sha256:
            raise ValueError("data cursor manifest digest does not match")
        if state.get("batch_config") != asdict(self.config):
            raise ValueError("data cursor batch configuration does not match")
        self.global_step = _non_negative_step(state.get("global_step"))

    def _permuted_index(self, sample_ordinal: int) -> int:
        epoch, within_epoch = divmod(sample_ordinal, self.corpus.sample_count)
        multiplier, offset = _affine_permutation(
            size=self.corpus.sample_count,
            seed=self.config.seed,
            epoch=epoch,
        )
        return (multiplier * within_epoch + offset) % self.corpus.sample_count


def _validated_record(
    record: Sequence[int],
    *,
    record_index: int,
    vocab_size: int,
) -> list[int]:
    if isinstance(record, (str, bytes)) or not isinstance(record, Sequence) or not record:
        raise ValueError(f"record {record_index} must be a non-empty token sequence")
    tokens = list(record)
    if not all(
        isinstance(token, int)
        and not isinstance(token, bool)
        and 0 <= token < vocab_size
        for token in tokens
    ):
        raise ValueError(f"record {record_index} contains a token outside [0, {vocab_size})")
    return tokens


def _iter_jsonl_tokens(path: Path) -> Iterable[Sequence[int]]:
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"invalid JSON on line {line_number} of {path}") from error
            if not isinstance(item, dict):
                raise TypeError(f"line {line_number} of {path} must be a JSON object")
            token_ids = item.get("token_ids")
            if not isinstance(token_ids, list):
                raise TypeError(f"line {line_number} of {path} must contain list field 'token_ids'")
            yield token_ids


def _validate_vocab(vocab_size: object, eos_token_id: object) -> None:
    if isinstance(vocab_size, bool) or not isinstance(vocab_size, int) or vocab_size <= 0:
        raise ValueError("vocab_size must be a positive integer")
    if (
        isinstance(eos_token_id, bool)
        or not isinstance(eos_token_id, int)
        or not 0 <= eos_token_id < vocab_size
    ):
        raise ValueError("eos_token_id must be in [0, vocab_size)")


def _manifest_content(
    *,
    schema_version: int,
    corpus_id: str,
    vocab_size: int,
    tokenizer_vocab_size: int | None,
    tokenizer_name: str | None,
    tokenizer_sha256: str | None,
    eos_token_id: int,
    shards: tuple[TokenShard, ...],
    total_tokens: int,
    source_file_sha256s: tuple[str, ...],
    data_audit_report_sha256: str | None,
    tokenizer_benchmark_report_sha256: str | None,
    decontamination_report_sha256: str | None,
) -> dict[str, Any]:
    content: dict[str, Any] = {
        "schema_version": schema_version,
        "corpus_id": corpus_id,
        "vocab_size": vocab_size,
        "eos_token_id": eos_token_id,
        "shards": shards,
        "total_tokens": total_tokens,
    }
    if schema_version >= 2:
        content.update(
            {
                "tokenizer_vocab_size": tokenizer_vocab_size,
                "tokenizer_name": tokenizer_name,
                "tokenizer_sha256": tokenizer_sha256,
                "source_file_sha256s": source_file_sha256s,
                "data_audit_report_sha256": data_audit_report_sha256,
                "tokenizer_benchmark_report_sha256": tokenizer_benchmark_report_sha256,
                "decontamination_report_sha256": decontamination_report_sha256,
            }
        )
    return content


def _canonical_sha256(payload: dict[str, Any]) -> str:
    serializable = {
        **payload,
        "shards": [
            shard.to_dict(schema_version=payload["schema_version"])
            for shard in payload["shards"]
        ],
    }
    encoded = json.dumps(
        serializable,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".partial",
        dir=path.parent,
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, sort_keys=True, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    except BaseException:
        Path(temporary_name).unlink(missing_ok=True)
        raise


def _load_shard_entry(raw: object, *, index: int, schema_version: int) -> TokenShard:
    if not isinstance(raw, dict):
        raise TypeError(f"manifest shard {index} must be an object")
    try:
        shard = TokenShard(
            path=raw["path"],
            sha256=raw["sha256"],
            token_count=raw["token_count"],
            byte_count=raw["byte_count"],
            format=raw["format"],
            max_token_id=raw.get("max_token_id"),
        )
    except KeyError as error:
        raise ValueError(f"manifest shard {index} is missing {error.args[0]!r}") from error
    if not isinstance(shard.path, str) or not shard.path:
        raise ValueError(f"manifest shard {index} path must be non-empty")
    if not isinstance(shard.sha256, str) or len(shard.sha256) != 64:
        raise ValueError(f"manifest shard {index} sha256 is invalid")
    if shard.format != TOKEN_SHARD_FORMAT:
        raise ValueError(f"manifest shard {index} has unsupported format")
    if (
        isinstance(shard.token_count, bool)
        or not isinstance(shard.token_count, int)
        or shard.token_count <= 0
        or isinstance(shard.byte_count, bool)
        or not isinstance(shard.byte_count, int)
        or shard.byte_count != shard.token_count * 4
    ):
        raise ValueError(f"manifest shard {index} token/byte count is invalid")
    if schema_version >= 2 and (
        isinstance(shard.max_token_id, bool)
        or not isinstance(shard.max_token_id, int)
        or not 0 <= shard.max_token_id
    ):
        raise ValueError(f"manifest shard {index} max_token_id is invalid")
    if schema_version == 1 and shard.max_token_id is not None:
        raise ValueError(f"manifest shard {index} v1 entry cannot declare max_token_id")
    return shard


def _validate_tokenizer_contract(
    vocab_size: object,
    tokenizer_vocab_size: object,
    eos_token_id: object,
) -> None:
    _validate_vocab(vocab_size, eos_token_id)
    if (
        isinstance(tokenizer_vocab_size, bool)
        or not isinstance(tokenizer_vocab_size, int)
        or tokenizer_vocab_size <= 0
        or not isinstance(vocab_size, int)
        or tokenizer_vocab_size > vocab_size
    ):
        raise ValueError("tokenizer_vocab_size must be in (0, vocab_size]")
    if not isinstance(eos_token_id, int) or eos_token_id >= tokenizer_vocab_size:
        raise ValueError("eos_token_id must be in [0, tokenizer_vocab_size)")


def _validate_optional_sha256(value: object, *, field: str) -> None:
    if value is not None and (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{field} must be a lowercase SHA-256 digest when supplied")


def _optional_sha256(value: object, field: str) -> str | None:
    _validate_optional_sha256(value, field=field)
    return cast(str | None, value)


def _validate_sha256_sequence(value: object, *, field: str) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"{field} must be an array of SHA-256 digests")
    values = tuple(value)
    for digest in values:
        _validate_optional_sha256(digest, field=field)
        if digest is None:
            raise ValueError(f"{field} must not contain null")
    return cast(tuple[str, ...], values)


def _optional_non_empty_text(value: object, field: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string when supplied")
    return value.strip()


def _affine_permutation(*, size: int, seed: int, epoch: int) -> tuple[int, int]:
    if size == 1:
        return 0, 0
    material = hashlib.sha256(f"{seed}:{epoch}".encode()).digest()
    multiplier = int.from_bytes(material[:8], "little") % size
    if multiplier == 0:
        multiplier = 1
    while math.gcd(multiplier, size) != 1:
        multiplier = (multiplier + 1) % size
        if multiplier == 0:
            multiplier = 1
    offset = int.from_bytes(material[8:16], "little") % size
    return multiplier, offset


def _non_negative_step(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("global_step must be a non-negative integer")
    return value
