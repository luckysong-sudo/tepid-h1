"""Atomic checkpoint archival with checksum verification and restore probes."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse
from uuid import uuid4

from ..data.decontamination import file_sha256
from .lifecycle import ArtifactRecord, StorageLifecycleManager

_NAMESPACE_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")


@dataclass(frozen=True)
class ArchiveObject:
    artifact_id: str
    source_relative_path: str
    archive_relative_path: str
    byte_count: int
    sha256: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ArchiveReceipt:
    schema_version: int
    namespace: str
    checkpoint_group: str
    checkpoint_step: int
    archive_uri: str
    created_at: float
    objects: tuple[ArchiveObject, ...]
    total_bytes: int
    content_sha256: str
    restore_probe_passed: bool
    reused_existing: bool

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        archive_root = _path_from_file_uri(self.archive_uri)
        payload["objects"] = [
            {
                **item.to_dict(),
                "durable_uri": (archive_root / item.archive_relative_path).as_uri(),
            }
            for item in self.objects
        ]
        return payload

    def durable_objects(self) -> dict[str, tuple[str, str]]:
        archive_root = _path_from_file_uri(self.archive_uri)
        return {
            item.artifact_id: (
                (archive_root / item.archive_relative_path).as_uri(),
                item.sha256,
            )
            for item in self.objects
        }


class FilesystemCheckpointArchive:
    """Archive immutable checkpoint groups onto a separate durable filesystem."""

    def __init__(self, root: str | Path, *, namespace: str = "m1") -> None:
        if not _NAMESPACE_PATTERN.fullmatch(namespace) or namespace in {".", ".."}:
            raise ValueError("archive namespace must be a safe path segment")
        requested_root = Path(root)
        if requested_root.is_symlink():
            raise ValueError("archive root cannot be a symbolic link")
        requested_root.mkdir(parents=True, exist_ok=True)
        self.root = requested_root.resolve(strict=True)
        if self.root == Path(self.root.anchor) or len(self.root.parts) < 3:
            raise ValueError("archive root is too broad")
        self.namespace = namespace
        self.namespace_root = self.root / namespace
        self.namespace_root.mkdir(parents=True, exist_ok=True)

    def archive_checkpoint_group(
        self,
        manager: StorageLifecycleManager,
        checkpoint_group: str,
        *,
        lease_ttl_seconds: float = 3600.0,
        now: float | None = None,
    ) -> ArchiveReceipt:
        """Copy, verify, probe and atomically publish one complete checkpoint group."""
        self.validate_storage_boundary(manager)
        if lease_ttl_seconds <= 0:
            raise ValueError("lease_ttl_seconds must be positive")
        records = manager.artifacts(kind="checkpoint", checkpoint_group=checkpoint_group)
        self._validate_checkpoint_records(records, checkpoint_group=checkpoint_group)
        checkpoint_step = records[0].checkpoint_step
        assert checkpoint_step is not None
        created_at = time.time() if now is None else now
        destination = self._archive_directory(checkpoint_group)
        lease_owner = f"archive-{uuid4().hex}"
        leased: list[str] = []
        partial: Path | None = None
        try:
            for record in records:
                manager.acquire_lease(
                    record.artifact_id,
                    owner=lease_owner,
                    ttl_seconds=lease_ttl_seconds,
                    now=created_at,
                )
                leased.append(record.artifact_id)

            if destination.exists():
                receipt = self._verified_receipt(
                    destination,
                    restore_probe=True,
                    reused_existing=True,
                )
                self._ensure_receipt_matches(receipt, records)
            else:
                partial = self.namespace_root / f".{destination.name}.{uuid4().hex}.partial"
                partial.mkdir()
                objects = self._copy_objects(
                    manager,
                    records,
                    partial=partial,
                )
                content = {
                    "schema_version": 1,
                    "namespace": self.namespace,
                    "checkpoint_group": checkpoint_group,
                    "checkpoint_step": checkpoint_step,
                    "created_at": created_at,
                    "objects": [item.to_dict() for item in objects],
                    "total_bytes": sum(item.byte_count for item in objects),
                }
                manifest = {**content, "content_sha256": _canonical_sha256(content)}
                _atomic_write_json(partial / "archive-manifest.json", manifest)
                self._verified_receipt(
                    partial,
                    restore_probe=True,
                    reused_existing=False,
                    published_directory=destination,
                )
                os.replace(partial, destination)
                partial = None
                _fsync_directory(self.namespace_root)
                receipt = self._verified_receipt(
                    destination,
                    restore_probe=True,
                    reused_existing=False,
                )

            manager.mark_checkpoint_group_durable(
                checkpoint_group,
                receipt.durable_objects(),
                now=created_at,
            )
            return receipt
        finally:
            if partial is not None:
                shutil.rmtree(partial, ignore_errors=True)
            for artifact_id in reversed(leased):
                try:
                    manager.release_lease(artifact_id, owner=lease_owner, now=created_at)
                except (KeyError, ValueError):
                    pass

    def verify_checkpoint_group(self, checkpoint_group: str) -> ArchiveReceipt:
        return self._verified_receipt(
            self._archive_directory(checkpoint_group),
            restore_probe=False,
            reused_existing=True,
        )

    def probe_checkpoint_restore(self, checkpoint_group: str) -> ArchiveReceipt:
        return self._verified_receipt(
            self._archive_directory(checkpoint_group),
            restore_probe=True,
            reused_existing=True,
        )

    def restore_checkpoint_group(
        self,
        checkpoint_group: str,
        destination: str | Path,
    ) -> ArchiveReceipt:
        """Restore a verified archive into a newly published checkpoint directory."""
        archive_directory = self._archive_directory(checkpoint_group)
        receipt = self._verified_receipt(
            archive_directory,
            restore_probe=False,
            reused_existing=True,
        )
        destination = Path(destination)
        if destination.exists() or destination.is_symlink():
            raise FileExistsError("restore destination must not exist")
        destination.parent.mkdir(parents=True, exist_ok=True)
        partial = Path(
            tempfile.mkdtemp(
                prefix=f".{destination.name}.",
                suffix=".partial",
                dir=destination.parent,
            )
        )
        try:
            self._restore_into(archive_directory, receipt.objects, partial)
            os.replace(partial, destination)
            _fsync_directory(destination.parent)
        except BaseException:
            shutil.rmtree(partial, ignore_errors=True)
            raise
        return ArchiveReceipt(
            **{
                **asdict(receipt),
                "objects": receipt.objects,
                "restore_probe_passed": True,
            }
        )

    def _verified_receipt(
        self,
        directory: Path,
        *,
        restore_probe: bool,
        reused_existing: bool,
        published_directory: Path | None = None,
    ) -> ArchiveReceipt:
        if directory.is_symlink():
            raise ValueError("archive directory cannot be a symbolic link")
        directory = directory.resolve(strict=True)
        try:
            directory.relative_to(self.namespace_root.resolve(strict=True))
        except ValueError as error:
            raise ValueError("archive directory escapes its namespace") from error
        manifest_path = directory / "archive-manifest.json"
        if manifest_path.is_symlink() or not manifest_path.is_file():
            raise ValueError("archive manifest must be a regular non-symlink file")
        try:
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            raise ValueError("invalid archive manifest JSON") from error
        objects = _validate_archive_manifest(payload)
        if payload["namespace"] != self.namespace:
            raise ValueError("archive namespace does not match")
        actual_paths = {
            path.relative_to(directory).as_posix()
            for path in directory.rglob("*")
            if path.is_file() and path.name != "archive-manifest.json"
        }
        expected_paths = {item.archive_relative_path for item in objects}
        if actual_paths != expected_paths:
            raise ValueError("archive contains missing or untracked objects")
        for item in objects:
            path = _resolved_archive_object(directory, item.archive_relative_path)
            if path.stat().st_size != item.byte_count or file_sha256(path) != item.sha256:
                raise ValueError(f"archive object verification failed: {item.artifact_id}")

        if restore_probe:
            probe_root = self.root / ".restore-probes"
            probe_root.mkdir(exist_ok=True)
            with tempfile.TemporaryDirectory(prefix="probe-", dir=probe_root) as temporary:
                self._restore_into(directory, objects, Path(temporary))
        published = directory if published_directory is None else published_directory
        return ArchiveReceipt(
            schema_version=1,
            namespace=payload["namespace"],
            checkpoint_group=payload["checkpoint_group"],
            checkpoint_step=payload["checkpoint_step"],
            archive_uri=published.resolve().as_uri(),
            created_at=payload["created_at"],
            objects=objects,
            total_bytes=payload["total_bytes"],
            content_sha256=payload["content_sha256"],
            restore_probe_passed=restore_probe,
            reused_existing=reused_existing,
        )

    def _copy_objects(
        self,
        manager: StorageLifecycleManager,
        records: tuple[ArtifactRecord, ...],
        *,
        partial: Path,
    ) -> tuple[ArchiveObject, ...]:
        source_parents = [Path(record.relative_path).parent for record in records]
        common_parent = Path(os.path.commonpath([str(path) for path in source_parents]))
        objects: list[ArchiveObject] = []
        for record in records:
            source = (manager.root / record.relative_path).resolve(strict=True)
            if source.is_symlink() or not source.is_file():
                raise ValueError("checkpoint source must be a regular non-symlink file")
            if source.stat().st_size != record.byte_count or file_sha256(source) != record.sha256:
                raise ValueError("checkpoint source changed after registration")
            relative = Path(record.relative_path).relative_to(common_parent)
            archive_relative = Path("objects") / relative
            target = partial / archive_relative
            target.parent.mkdir(parents=True, exist_ok=True)
            _copy_verified(source, target, expected_sha256=record.sha256)
            objects.append(
                ArchiveObject(
                    artifact_id=record.artifact_id,
                    source_relative_path=record.relative_path,
                    archive_relative_path=archive_relative.as_posix(),
                    byte_count=record.byte_count,
                    sha256=record.sha256,
                )
            )
        if len({item.archive_relative_path for item in objects}) != len(objects):
            raise ValueError("checkpoint files collapse to duplicate archive paths")
        return tuple(objects)

    @staticmethod
    def _restore_into(
        archive_directory: Path,
        objects: tuple[ArchiveObject, ...],
        destination: Path,
    ) -> None:
        for item in objects:
            source = _resolved_archive_object(
                archive_directory,
                item.archive_relative_path,
            )
            relative = Path(item.archive_relative_path).relative_to("objects")
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            _copy_verified(source, target, expected_sha256=item.sha256)
            if target.stat().st_size != item.byte_count:
                raise ValueError("restored checkpoint object has an unexpected size")

    def _archive_directory(self, checkpoint_group: str) -> Path:
        if not isinstance(checkpoint_group, str) or not checkpoint_group.strip():
            raise ValueError("checkpoint_group must be a non-empty string")
        digest = hashlib.sha256(
            f"{self.namespace}\0{checkpoint_group}".encode()
        ).hexdigest()[:24]
        return self.namespace_root / f"checkpoint-{digest}"

    def validate_storage_boundary(self, manager: StorageLifecycleManager) -> None:
        """Reject archives that share a directory tree with managed scratch storage."""
        if self.root.is_relative_to(manager.root) or manager.root.is_relative_to(self.root):
            raise ValueError("archive and managed storage roots must be separate trees")

    @staticmethod
    def _validate_checkpoint_records(
        records: tuple[ArtifactRecord, ...],
        *,
        checkpoint_group: str,
    ) -> None:
        if not records:
            raise KeyError(checkpoint_group)
        steps = {record.checkpoint_step for record in records}
        if len(steps) != 1 or None in steps:
            raise ValueError("checkpoint group must have one non-negative step")
        if any(
            not record.recoverable or record.state not in {"complete", "durable"}
            for record in records
        ):
            raise ValueError("checkpoint group is not complete and recoverable")

    @staticmethod
    def _ensure_receipt_matches(
        receipt: ArchiveReceipt,
        records: tuple[ArtifactRecord, ...],
    ) -> None:
        expected = {
            record.artifact_id: (
                record.relative_path,
                record.byte_count,
                record.sha256,
                record.checkpoint_step,
                record.checkpoint_group,
            )
            for record in records
        }
        actual = {
            item.artifact_id: (
                item.source_relative_path,
                item.byte_count,
                item.sha256,
                receipt.checkpoint_step,
                receipt.checkpoint_group,
            )
            for item in receipt.objects
        }
        if actual != expected:
            raise ValueError("existing archive does not match the checkpoint manifest")


def _validate_archive_manifest(payload: object) -> tuple[ArchiveObject, ...]:
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise ValueError("unsupported archive manifest schema")
    content_sha256 = payload.get("content_sha256")
    if not isinstance(content_sha256, str) or not re.fullmatch(
        r"[0-9a-f]{64}", content_sha256
    ):
        raise ValueError("archive content checksum is invalid")
    content = {key: value for key, value in payload.items() if key != "content_sha256"}
    if _canonical_sha256(content) != content_sha256:
        raise ValueError("archive manifest checksum does not match")
    namespace = payload.get("namespace")
    if not isinstance(namespace, str) or not _NAMESPACE_PATTERN.fullmatch(namespace):
        raise ValueError("archive namespace is invalid")
    checkpoint_group = payload.get("checkpoint_group")
    if not isinstance(checkpoint_group, str) or not checkpoint_group:
        raise ValueError("archive checkpoint_group is invalid")
    checkpoint_step = payload.get("checkpoint_step")
    if (
        isinstance(checkpoint_step, bool)
        or not isinstance(checkpoint_step, int)
        or checkpoint_step < 0
    ):
        raise ValueError("archive checkpoint_step must be a non-negative integer")
    created_at = payload.get("created_at")
    if (
        isinstance(created_at, bool)
        or not isinstance(created_at, (int, float))
        or not math.isfinite(created_at)
    ):
        raise ValueError("archive created_at must be finite and numeric")
    raw_objects = payload.get("objects")
    if not isinstance(raw_objects, list) or not raw_objects:
        raise ValueError("archive objects must be a non-empty list")
    objects: list[ArchiveObject] = []
    for raw in raw_objects:
        if not isinstance(raw, dict):
            raise TypeError("archive object entry must be an object")
        if set(raw) != {
            "artifact_id",
            "source_relative_path",
            "archive_relative_path",
            "byte_count",
            "sha256",
        }:
            raise ValueError("archive object entry fields are invalid")
        artifact_id = raw["artifact_id"]
        source_relative_path = raw["source_relative_path"]
        archive_relative_path = raw["archive_relative_path"]
        byte_count = raw["byte_count"]
        sha256 = raw["sha256"]
        if (
            not isinstance(artifact_id, str)
            or not artifact_id
            or not isinstance(source_relative_path, str)
            or not isinstance(archive_relative_path, str)
            or isinstance(byte_count, bool)
            or not isinstance(byte_count, int)
            or byte_count < 0
            or not isinstance(sha256, str)
            or not re.fullmatch(r"[0-9a-f]{64}", sha256)
        ):
            raise ValueError("archive object metadata is invalid")
        item = ArchiveObject(
            artifact_id=artifact_id,
            source_relative_path=source_relative_path,
            archive_relative_path=archive_relative_path,
            byte_count=byte_count,
            sha256=sha256,
        )
        _safe_relative_path(item.archive_relative_path)
        if Path(item.archive_relative_path).parts[0] != "objects":
            raise ValueError("archive objects must be below the objects directory")
        _safe_relative_path(item.source_relative_path)
        objects.append(item)
    if len({item.artifact_id for item in objects}) != len(objects):
        raise ValueError("archive artifact identifiers must be unique")
    if len({item.archive_relative_path for item in objects}) != len(objects):
        raise ValueError("archive object paths must be unique")
    total_bytes = payload.get("total_bytes")
    if (
        isinstance(total_bytes, bool)
        or not isinstance(total_bytes, int)
        or total_bytes != sum(item.byte_count for item in objects)
    ):
        raise ValueError("archive total_bytes does not match its objects")
    return tuple(objects)


def _resolved_archive_object(directory: Path, relative_path: str) -> Path:
    _safe_relative_path(relative_path)
    path = (directory / relative_path).resolve(strict=True)
    try:
        path.relative_to(directory)
    except ValueError as error:
        raise ValueError("archive object escapes its archive directory") from error
    if path.is_symlink() or not path.is_file():
        raise ValueError("archive objects must be regular non-symlink files")
    return path


def _safe_relative_path(value: str) -> Path:
    path = Path(value)
    if not value or path.is_absolute() or ".." in path.parts or "." in path.parts:
        raise ValueError("archive paths must be normalized relative paths")
    return path


def _path_from_file_uri(uri: str) -> Path:
    parsed = urlparse(uri)
    if parsed.scheme != "file" or parsed.netloc not in {"", "localhost"}:
        raise ValueError("archive URI must be a local file URI")
    return Path(unquote(parsed.path))


def _copy_verified(source: Path, destination: Path, *, expected_sha256: str) -> None:
    with source.open("rb") as input_handle, destination.open("xb") as output_handle:
        shutil.copyfileobj(input_handle, output_handle, length=1024 * 1024)
        output_handle.flush()
        os.fsync(output_handle.fileno())
    if file_sha256(destination) != expected_sha256:
        raise ValueError("copied checkpoint object failed checksum verification")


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
        _fsync_directory(path.parent)
    except BaseException:
        Path(temporary_name).unlink(missing_ok=True)
        raise


def _canonical_sha256(payload: dict[str, Any]) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
