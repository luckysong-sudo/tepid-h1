"""Safe two-phase garbage collection for training artifacts."""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
import tempfile
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from ..data.decontamination import file_sha256

_ARTIFACT_KINDS = {
    "checkpoint",
    "cache",
    "log",
    "profile",
    "evaluation",
    "partial",
    "export",
}
_ARTIFACT_STATES = {"writing", "complete", "durable", "trash", "deleted"}


@dataclass(frozen=True)
class DiskSnapshot:
    total_bytes: int
    used_bytes: int
    free_bytes: int

    def __post_init__(self) -> None:
        if self.total_bytes <= 0:
            raise ValueError("total_bytes must be positive")
        if self.used_bytes < 0 or self.free_bytes < 0:
            raise ValueError("used_bytes and free_bytes must be non-negative")
        if self.used_bytes > self.total_bytes or self.free_bytes > self.total_bytes:
            raise ValueError("disk snapshot values cannot exceed total_bytes")

    @property
    def used_fraction(self) -> float:
        return self.used_bytes / self.total_bytes

    @classmethod
    def from_path(cls, path: str | Path) -> DiskSnapshot:
        usage = shutil.disk_usage(path)
        return cls(total_bytes=usage.total, used_bytes=usage.used, free_bytes=usage.free)


@dataclass(frozen=True)
class StoragePolicy:
    target_fraction: float = 0.65
    soft_fraction: float = 0.70
    high_fraction: float = 0.80
    critical_fraction: float = 0.90
    hard_fraction: float = 0.95
    retain_recent_checkpoints: int = 3
    stale_writing_seconds: float = 3600.0
    cache_ttl_seconds: float = 86400.0
    diagnostic_ttl_seconds: float = 604800.0
    trash_grace_seconds: float = 3600.0

    def __post_init__(self) -> None:
        fractions = (
            self.target_fraction,
            self.soft_fraction,
            self.high_fraction,
            self.critical_fraction,
            self.hard_fraction,
        )
        if not all(0 < value < 1 for value in fractions):
            raise ValueError("storage watermarks must be in (0, 1)")
        if tuple(sorted(fractions)) != fractions or len(set(fractions)) != len(fractions):
            raise ValueError("storage watermarks must be strictly increasing")
        if self.retain_recent_checkpoints < 1:
            raise ValueError("retain_recent_checkpoints must be at least one")
        for name in (
            "stale_writing_seconds",
            "cache_ttl_seconds",
            "diagnostic_ttl_seconds",
            "trash_grace_seconds",
        ):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be non-negative")


@dataclass(frozen=True)
class ArtifactRecord:
    artifact_id: str
    relative_path: str
    kind: str
    state: str
    byte_count: int
    sha256: str
    created_at: float
    updated_at: float
    pinned: bool = False
    recoverable: bool = False
    checkpoint_step: int | None = None
    lease_owner: str | None = None
    lease_expires_at: float | None = None
    durable_uri: str | None = None
    trash_path: str | None = None
    trashed_at: float | None = None
    deleted_at: float | None = None
    checkpoint_group: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CleanupPlan:
    schema_version: int
    manifest_generation: int
    created_at: float
    disk: DiskSnapshot
    required_free_bytes: int
    target_release_bytes: int
    selected_artifact_ids: tuple[str, ...]
    selected_bytes: int
    eventual_free_bytes_after_purge: int
    protected_artifact_ids: tuple[str, ...]
    pause_required_after_plan: bool

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["disk"] = asdict(self.disk)
        return payload


@dataclass(frozen=True)
class CleanupReport:
    schema_version: int
    dry_run: bool
    plan: CleanupPlan
    trashed_artifact_ids: tuple[str, ...]
    trashed_bytes: int

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["plan"] = self.plan.to_dict()
        return payload


class StorageLifecycleManager:
    """Track owned files and move eligible artifacts through a trash grace period."""

    def __init__(self, root: str | Path, *, policy: StoragePolicy | None = None) -> None:
        requested_root = Path(root)
        requested_root.mkdir(parents=True, exist_ok=True)
        self.root = requested_root.resolve(strict=True)
        if self.root == Path(self.root.anchor) or len(self.root.parts) < 3:
            raise ValueError("storage root is too broad")
        self.policy = policy or StoragePolicy()
        self.control = self.root / ".tepid-storage"
        self.trash = self.control / "trash"
        self.manifest_path = self.control / "manifest.json"
        self.lock_path = self.control / "manifest.lock"
        self.trash.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("a+") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            if not self.manifest_path.exists():
                self._atomic_write_manifest(
                    {"schema_version": 1, "generation": 0, "artifacts": {}}
                )
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)

    def register(
        self,
        artifact_id: str,
        path: str | Path,
        *,
        kind: str,
        state: str = "complete",
        recoverable: bool = False,
        checkpoint_step: int | None = None,
        checkpoint_group: str | None = None,
        created_at: float | None = None,
    ) -> ArtifactRecord:
        if not isinstance(artifact_id, str) or not artifact_id.strip():
            raise ValueError("artifact_id must be a non-empty string")
        if kind not in _ARTIFACT_KINDS:
            raise ValueError(f"unsupported artifact kind: {kind}")
        if state not in {"writing", "complete"}:
            raise ValueError("new artifact state must be writing or complete")
        if checkpoint_step is not None and (
            isinstance(checkpoint_step, bool)
            or not isinstance(checkpoint_step, int)
            or checkpoint_step < 0
        ):
            raise ValueError("checkpoint_step must be a non-negative integer")
        if kind != "checkpoint" and (
            recoverable or checkpoint_step is not None or checkpoint_group is not None
        ):
            raise ValueError("recovery metadata is only valid for checkpoints")
        if kind == "checkpoint":
            checkpoint_group = checkpoint_group or (
                f"checkpoint-step-{checkpoint_step}"
                if checkpoint_step is not None
                else artifact_id.strip()
            )
            if not checkpoint_group.strip():
                raise ValueError("checkpoint_group must be non-empty")

        resolved, relative = self._managed_file(path)
        now = time.time() if created_at is None else float(created_at)
        record = ArtifactRecord(
            artifact_id=artifact_id.strip(),
            relative_path=relative,
            kind=kind,
            state=state,
            byte_count=resolved.stat().st_size,
            sha256=file_sha256(resolved),
            created_at=now,
            updated_at=now,
            recoverable=recoverable,
            checkpoint_step=checkpoint_step,
            checkpoint_group=checkpoint_group,
        )
        with self._locked_manifest() as manifest:
            artifacts = manifest["artifacts"]
            if record.artifact_id in artifacts:
                raise ValueError(f"artifact already registered: {record.artifact_id}")
            if any(item["relative_path"] == relative for item in artifacts.values()):
                raise ValueError(f"artifact path already registered: {relative}")
            artifacts[record.artifact_id] = record.to_dict()
            self._commit_manifest(manifest)
        return record

    def acquire_lease(
        self,
        artifact_id: str,
        *,
        owner: str,
        ttl_seconds: float,
        now: float | None = None,
    ) -> ArtifactRecord:
        if not owner or ttl_seconds <= 0:
            raise ValueError("lease owner and ttl_seconds must be positive")
        now = time.time() if now is None else now

        def acquire(record: ArtifactRecord) -> ArtifactRecord:
            if (
                record.lease_owner is not None
                and record.lease_owner != owner
                and record.lease_expires_at is not None
                and record.lease_expires_at > now
            ):
                raise RuntimeError("artifact already has an active lease")
            return self._replace_record(
                record,
                lease_owner=owner,
                lease_expires_at=now + ttl_seconds,
                updated_at=now,
            )

        return self._update_record(
            artifact_id,
            acquire,
            allowed_states={"writing", "complete", "durable"},
        )

    def release_lease(self, artifact_id: str, *, owner: str, now: float | None = None) -> None:
        now = time.time() if now is None else now

        def release(record: ArtifactRecord) -> ArtifactRecord:
            if record.lease_owner != owner:
                raise ValueError("lease owner does not match")
            return self._replace_record(
                record,
                lease_owner=None,
                lease_expires_at=None,
                updated_at=now,
            )

        self._update_record(
            artifact_id,
            release,
            allowed_states={"writing", "complete", "durable"},
        )

    def mark_durable(
        self,
        artifact_id: str,
        *,
        durable_uri: str,
        durable_sha256: str,
        now: float | None = None,
    ) -> ArtifactRecord:
        if not durable_uri:
            raise ValueError("durable_uri must be non-empty")
        now = time.time() if now is None else now

        def durable(record: ArtifactRecord) -> ArtifactRecord:
            resolved, _ = self._managed_file(self.root / record.relative_path)
            local_sha256 = file_sha256(resolved)
            if local_sha256 != record.sha256 or durable_sha256 != record.sha256:
                raise ValueError("durable checksum does not match the registered artifact")
            return self._replace_record(
                record,
                state="durable",
                durable_uri=durable_uri,
                updated_at=now,
            )

        return self._update_record(
            artifact_id,
            durable,
            allowed_states={"complete"},
        )

    def mark_checkpoint_group_durable(
        self,
        checkpoint_group: str,
        durable_objects: Mapping[str, tuple[str, str]],
        *,
        now: float | None = None,
    ) -> tuple[ArtifactRecord, ...]:
        """Atomically mark every file in one recoverable checkpoint group durable."""
        if not isinstance(checkpoint_group, str) or not checkpoint_group.strip():
            raise ValueError("checkpoint_group must be a non-empty string")
        if not durable_objects:
            raise ValueError("durable_objects must not be empty")
        now = time.time() if now is None else now
        with self._locked_manifest() as manifest:
            group = {
                artifact_id: ArtifactRecord(**raw)
                for artifact_id, raw in manifest["artifacts"].items()
                if raw.get("kind") == "checkpoint"
                and raw.get("checkpoint_group") == checkpoint_group
                and raw.get("state") not in {"trash", "deleted"}
            }
            if not group:
                raise KeyError(checkpoint_group)
            if set(group) != set(durable_objects):
                raise ValueError("durable object set does not match the checkpoint group")

            updated_records: list[ArtifactRecord] = []
            for artifact_id in sorted(group):
                record = group[artifact_id]
                if not record.recoverable or record.state not in {"complete", "durable"}:
                    raise ValueError("checkpoint group is not complete and recoverable")
                durable_uri, durable_sha256 = durable_objects[artifact_id]
                if not durable_uri:
                    raise ValueError("durable URI must be non-empty")
                resolved, _ = self._managed_file(self.root / record.relative_path)
                if (
                    resolved.stat().st_size != record.byte_count
                    or file_sha256(resolved) != record.sha256
                    or durable_sha256 != record.sha256
                ):
                    raise ValueError("durable checkpoint object does not match its source")
                if record.state == "durable" and record.durable_uri != durable_uri:
                    raise ValueError("durable checkpoint URI changed across archive retries")
                updated = self._replace_record(
                    record,
                    state="durable",
                    durable_uri=durable_uri,
                    updated_at=now,
                )
                manifest["artifacts"][artifact_id] = updated.to_dict()
                updated_records.append(updated)
            self._commit_manifest(manifest)
            return tuple(updated_records)

    def mark_complete(self, artifact_id: str, *, now: float | None = None) -> ArtifactRecord:
        """Publish a fully written file before upload to durable storage."""
        now = time.time() if now is None else now

        def complete(record: ArtifactRecord) -> ArtifactRecord:
            resolved, _ = self._managed_file(self.root / record.relative_path)
            return self._replace_record(
                record,
                state="complete",
                byte_count=resolved.stat().st_size,
                sha256=file_sha256(resolved),
                updated_at=now,
                lease_owner=None,
                lease_expires_at=None,
            )

        return self._update_record(
            artifact_id,
            complete,
            allowed_states={"writing"},
        )

    def set_pinned(
        self,
        artifact_id: str,
        *,
        pinned: bool,
        now: float | None = None,
    ) -> ArtifactRecord:
        if not isinstance(pinned, bool):
            raise TypeError("pinned must be boolean")
        now = time.time() if now is None else now
        return self._update_record(
            artifact_id,
            lambda record: self._replace_record(record, pinned=pinned, updated_at=now),
            allowed_states={"writing", "complete", "durable"},
        )

    def plan_cleanup(
        self,
        *,
        disk: DiskSnapshot | None = None,
        required_free_bytes: int = 0,
        now: float | None = None,
    ) -> CleanupPlan:
        disk = DiskSnapshot.from_path(self.root) if disk is None else disk
        if (
            isinstance(required_free_bytes, bool)
            or not isinstance(required_free_bytes, int)
            or required_free_bytes < 0
        ):
            raise ValueError("required_free_bytes must be a non-negative integer")
        now = time.time() if now is None else now
        with self._locked_manifest(write=False) as manifest:
            records = tuple(
                ArtifactRecord(**raw) for raw in manifest["artifacts"].values()
            )
            protected = self._protected_checkpoint_ids(records)
            blocked_checkpoint_groups = self._blocked_checkpoint_groups(
                records,
                protected=protected,
                now=now,
            )
            candidates = sorted(
                (
                    record
                    for record in records
                    if self._eligible(
                        record,
                        protected=protected,
                        blocked_checkpoint_groups=blocked_checkpoint_groups,
                        disk=disk,
                        space_required=disk.free_bytes < required_free_bytes,
                        now=now,
                    )
                ),
                key=lambda record: self._cleanup_sort_key(record, now=now),
            )
            watermark_target = (
                max(0, disk.used_bytes - int(disk.total_bytes * self.policy.target_fraction))
                if disk.used_fraction >= self.policy.soft_fraction
                else 0
            )
            reservation_target = max(0, required_free_bytes - disk.free_bytes)
            target = max(watermark_target, reservation_target)
            selected: list[ArtifactRecord] = []
            selected_ids: set[str] = set()
            selected_bytes = 0
            for candidate in candidates:
                if candidate.artifact_id in selected_ids:
                    continue
                is_stale_writer = candidate.state == "writing"
                if target > 0 and selected_bytes >= target and not is_stale_writer:
                    break
                batch = (
                    [
                        record
                        for record in candidates
                        if record.kind == "checkpoint"
                        and record.checkpoint_group == candidate.checkpoint_group
                    ]
                    if candidate.kind == "checkpoint"
                    else [candidate]
                )
                for record in batch:
                    if record.artifact_id not in selected_ids:
                        selected.append(record)
                        selected_ids.add(record.artifact_id)
                        selected_bytes += record.byte_count
            eventual_free = min(disk.total_bytes, disk.free_bytes + selected_bytes)
            return CleanupPlan(
                schema_version=1,
                manifest_generation=manifest["generation"],
                created_at=now,
                disk=disk,
                required_free_bytes=required_free_bytes,
                target_release_bytes=target,
                selected_artifact_ids=tuple(record.artifact_id for record in selected),
                selected_bytes=selected_bytes,
                eventual_free_bytes_after_purge=eventual_free,
                protected_artifact_ids=tuple(sorted(protected)),
                pause_required_after_plan=(
                    disk.used_fraction >= self.policy.hard_fraction
                    or disk.free_bytes < required_free_bytes
                ),
            )

    def apply_cleanup(self, plan: CleanupPlan, *, dry_run: bool = True) -> CleanupReport:
        if plan.schema_version != 1:
            raise ValueError("unsupported cleanup plan schema")
        if dry_run:
            return CleanupReport(
                schema_version=1,
                dry_run=True,
                plan=plan,
                trashed_artifact_ids=(),
                trashed_bytes=0,
            )

        trashed: list[str] = []
        trashed_bytes = 0
        with self._locked_manifest() as manifest:
            if manifest["generation"] != plan.manifest_generation:
                raise RuntimeError("cleanup plan is stale; generate a new plan")
            for artifact_id in plan.selected_artifact_ids:
                raw = manifest["artifacts"].get(artifact_id)
                if raw is None:
                    raise RuntimeError(f"cleanup artifact disappeared: {artifact_id}")
                record = ArtifactRecord(**raw)
                source, _ = self._managed_file(self.root / record.relative_path)
                if (
                    source.stat().st_size != record.byte_count
                    or file_sha256(source) != record.sha256
                ):
                    raise RuntimeError(f"artifact changed after registration: {artifact_id}")
                trash_name = f"{_safe_artifact_name(artifact_id)}-{source.name}"
                destination = self.trash / trash_name
                if destination.exists():
                    raise FileExistsError(f"trash destination already exists: {destination}")
                os.replace(source, destination)
                updated = self._replace_record(
                    record,
                    state="trash",
                    trash_path=destination.relative_to(self.root).as_posix(),
                    trashed_at=plan.created_at,
                    updated_at=plan.created_at,
                    lease_owner=None,
                    lease_expires_at=None,
                )
                manifest["artifacts"][artifact_id] = updated.to_dict()
                trashed.append(artifact_id)
                trashed_bytes += record.byte_count
            self._commit_manifest(manifest)
        return CleanupReport(
            schema_version=1,
            dry_run=False,
            plan=plan,
            trashed_artifact_ids=tuple(trashed),
            trashed_bytes=trashed_bytes,
        )

    def purge_trash(self, *, now: float | None = None) -> dict[str, Any]:
        """Permanently unlink tracked trash files after the configured grace period."""
        now = time.time() if now is None else now
        deleted: list[str] = []
        deleted_bytes = 0
        with self._locked_manifest() as manifest:
            for artifact_id, raw in manifest["artifacts"].items():
                record = ArtifactRecord(**raw)
                if record.state != "trash" or record.trashed_at is None:
                    continue
                if now - record.trashed_at < self.policy.trash_grace_seconds:
                    continue
                if record.trash_path is None:
                    raise RuntimeError(f"trash artifact has no trash_path: {artifact_id}")
                path = (self.root / record.trash_path).resolve(strict=True)
                try:
                    path.relative_to(self.trash.resolve(strict=True))
                except ValueError as error:
                    raise RuntimeError("tracked trash path escapes the trash root") from error
                if path.is_symlink() or not path.is_file():
                    raise RuntimeError("tracked trash object must be a regular non-symlink file")
                path.unlink()
                manifest["artifacts"][artifact_id] = self._replace_record(
                    record,
                    state="deleted",
                    deleted_at=now,
                    updated_at=now,
                    trash_path=None,
                ).to_dict()
                deleted.append(artifact_id)
                deleted_bytes += record.byte_count
            if deleted:
                self._commit_manifest(manifest)
        return {
            "schema_version": 1,
            "deleted_artifact_ids": deleted,
            "deleted_bytes": deleted_bytes,
        }

    def artifact(self, artifact_id: str) -> ArtifactRecord:
        with self._locked_manifest(write=False) as manifest:
            raw = manifest["artifacts"].get(artifact_id)
            if raw is None:
                raise KeyError(artifact_id)
            return ArtifactRecord(**raw)

    def artifacts(
        self,
        *,
        kind: str | None = None,
        checkpoint_group: str | None = None,
        states: set[str] | None = None,
    ) -> tuple[ArtifactRecord, ...]:
        """Return a stable manifest snapshot filtered by ownership metadata."""
        if kind is not None and kind not in _ARTIFACT_KINDS:
            raise ValueError(f"unsupported artifact kind: {kind}")
        if states is not None and not states <= _ARTIFACT_STATES:
            raise ValueError("states contains an unsupported artifact state")
        with self._locked_manifest(write=False) as manifest:
            records = (
                ArtifactRecord(**raw) for raw in manifest["artifacts"].values()
            )
            return tuple(
                sorted(
                    (
                        record
                        for record in records
                        if (kind is None or record.kind == kind)
                        and (
                            checkpoint_group is None
                            or record.checkpoint_group == checkpoint_group
                        )
                        and (states is None or record.state in states)
                    ),
                    key=lambda record: record.artifact_id,
                )
            )

    def _eligible(
        self,
        record: ArtifactRecord,
        *,
        protected: set[str],
        blocked_checkpoint_groups: set[str],
        disk: DiskSnapshot,
        space_required: bool,
        now: float,
    ) -> bool:
        if record.state in {"trash", "deleted"} or record.pinned:
            return False
        if record.lease_expires_at is not None and record.lease_expires_at > now:
            return False
        if (
            record.kind == "checkpoint"
            and record.checkpoint_group in blocked_checkpoint_groups
        ):
            return False
        age = max(0.0, now - record.updated_at)
        if record.state == "writing":
            return age >= self.policy.stale_writing_seconds
        if record.kind == "checkpoint":
            return (
                record.state == "durable"
                and record.artifact_id not in protected
                and record.checkpoint_group not in blocked_checkpoint_groups
                and (disk.used_fraction >= self.policy.high_fraction or space_required)
            )
        if record.kind == "cache":
            return (
                age >= self.policy.cache_ttl_seconds
                or disk.used_fraction >= self.policy.soft_fraction
                or space_required
            )
        if record.kind in {"log", "profile", "evaluation"}:
            return record.state == "durable" and (
                age >= self.policy.diagnostic_ttl_seconds
                or disk.used_fraction >= self.policy.high_fraction
                or space_required
            )
        return record.state == "durable" and (
            disk.used_fraction >= self.policy.critical_fraction or space_required
        )

    def _protected_checkpoint_ids(self, records: tuple[ArtifactRecord, ...]) -> set[str]:
        groups: dict[str, list[ArtifactRecord]] = {}
        for record in records:
            if (
                record.kind == "checkpoint"
                and record.state in {"complete", "durable"}
                and record.recoverable
                and record.checkpoint_group is not None
            ):
                groups.setdefault(record.checkpoint_group, []).append(record)
        ordered_groups = sorted(
            groups.values(),
            key=lambda group: (
                max(-1 if item.checkpoint_step is None else item.checkpoint_step for item in group),
                max(item.created_at for item in group),
            ),
            reverse=True,
        )
        return {
            record.artifact_id
            for group in ordered_groups[: self.policy.retain_recent_checkpoints]
            for record in group
        }

    @staticmethod
    def _blocked_checkpoint_groups(
        records: tuple[ArtifactRecord, ...],
        *,
        protected: set[str],
        now: float,
    ) -> set[str]:
        blocked: set[str] = set()
        for record in records:
            if record.kind != "checkpoint" or record.checkpoint_group is None:
                continue
            if (
                record.artifact_id in protected
                or record.pinned
                or record.state != "durable"
                or (record.lease_expires_at is not None and record.lease_expires_at > now)
            ):
                blocked.add(record.checkpoint_group)
        return blocked

    @staticmethod
    def _cleanup_sort_key(record: ArtifactRecord, *, now: float) -> tuple[int, float, str]:
        priority = {
            "partial": 0,
            "cache": 1,
            "profile": 2,
            "log": 3,
            "evaluation": 4,
            "export": 5,
            "checkpoint": 6,
        }[record.kind]
        return priority, record.updated_at, record.artifact_id

    def _managed_file(self, path: str | Path) -> tuple[Path, str]:
        requested = Path(path)
        if requested.is_symlink():
            raise ValueError("managed artifacts cannot be symbolic links")
        resolved = requested.resolve(strict=True)
        try:
            relative = resolved.relative_to(self.root)
        except ValueError as error:
            raise ValueError("managed artifact is outside the storage root") from error
        if relative.parts and relative.parts[0] == self.control.name:
            raise ValueError("storage control files cannot be managed artifacts")
        if not resolved.is_file() or resolved.is_symlink():
            raise ValueError("managed artifact must be a regular non-symlink file")
        return resolved, relative.as_posix()

    def _update_record(
        self,
        artifact_id: str,
        update: Any,
        *,
        allowed_states: set[str],
    ) -> ArtifactRecord:
        with self._locked_manifest() as manifest:
            raw = manifest["artifacts"].get(artifact_id)
            if raw is None:
                raise KeyError(artifact_id)
            record = ArtifactRecord(**raw)
            if record.state not in allowed_states:
                raise ValueError(f"artifact state does not allow this transition: {record.state}")
            updated = update(record)
            manifest["artifacts"][artifact_id] = updated.to_dict()
            self._commit_manifest(manifest)
            return updated

    @staticmethod
    def _replace_record(record: ArtifactRecord, **changes: Any) -> ArtifactRecord:
        payload = record.to_dict()
        payload.update(changes)
        state = payload["state"]
        if state not in _ARTIFACT_STATES:
            raise ValueError(f"unsupported artifact state: {state}")
        return ArtifactRecord(**payload)

    @contextmanager
    def _locked_manifest(self, *, write: bool = True) -> Iterator[dict[str, Any]]:
        self.control.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("a+") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX if write else fcntl.LOCK_SH)
            manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            self._validate_manifest(manifest)
            try:
                yield manifest
            finally:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)

    def _commit_manifest(self, manifest: dict[str, Any]) -> None:
        manifest["generation"] += 1
        self._atomic_write_manifest(manifest)

    def _atomic_write_manifest(self, manifest: dict[str, Any]) -> None:
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=".manifest.",
            suffix=".partial",
            dir=self.control,
        )
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                json.dump(manifest, handle, sort_keys=True, indent=2)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_name, self.manifest_path)
        except BaseException:
            Path(temporary_name).unlink(missing_ok=True)
            raise

    @staticmethod
    def _validate_manifest(manifest: object) -> None:
        if not isinstance(manifest, dict) or manifest.get("schema_version") != 1:
            raise ValueError("unsupported storage manifest schema")
        generation = manifest.get("generation")
        artifacts = manifest.get("artifacts")
        if isinstance(generation, bool) or not isinstance(generation, int) or generation < 0:
            raise ValueError("storage manifest generation is invalid")
        if not isinstance(artifacts, dict):
            raise TypeError("storage manifest artifacts must be an object")


def _safe_artifact_name(value: str) -> str:
    digest = hashlib.sha256(value.encode()).hexdigest()[:16]
    return f"artifact-{digest}"
