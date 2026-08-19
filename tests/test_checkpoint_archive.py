import tempfile
import unittest
from pathlib import Path

from tepid_h1.storage import (
    DiskSnapshot,
    FilesystemCheckpointArchive,
    StorageLifecycleManager,
    StoragePolicy,
)


class FilesystemCheckpointArchiveTests(unittest.TestCase):
    def _register_group(
        self,
        manager: StorageLifecycleManager,
        *,
        step: int,
    ) -> dict[str, bytes]:
        checkpoint = manager.root / "checkpoints" / f"step-{step:08d}"
        checkpoint.mkdir(parents=True)
        contents = {
            "bundle-manifest.json": f"bundle-{step}".encode(),
            ".metadata": f"metadata-{step}".encode(),
            "rank-00000.distcp": f"rank-{step}".encode(),
        }
        for relative, content in contents.items():
            path = checkpoint / relative
            path.write_bytes(content)
            manager.register(
                f"step-{step:08d}:{relative}",
                path,
                kind="checkpoint",
                recoverable=True,
                checkpoint_step=step,
                checkpoint_group=f"step-{step:08d}",
                created_at=float(step),
            )
        return contents

    def test_archive_is_verified_durable_recoverable_and_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as run_directory, tempfile.TemporaryDirectory() as archive_directory:
            manager = StorageLifecycleManager(run_directory)
            contents = self._register_group(manager, step=1)
            archive = FilesystemCheckpointArchive(archive_directory, namespace="run-1")

            receipt = archive.archive_checkpoint_group(manager, "step-00000001", now=10)

            self.assertTrue(receipt.restore_probe_passed)
            self.assertFalse(receipt.reused_existing)
            self.assertEqual(receipt.total_bytes, sum(map(len, contents.values())))
            records = manager.artifacts(checkpoint_group="step-00000001")
            self.assertTrue(all(record.state == "durable" for record in records))
            self.assertTrue(all(record.lease_owner is None for record in records))
            verified = archive.verify_checkpoint_group("step-00000001")
            self.assertEqual(verified.content_sha256, receipt.content_sha256)

            restored = Path(run_directory) / "restored" / "step-00000001"
            archive.restore_checkpoint_group("step-00000001", restored)
            self.assertEqual(
                {
                    path.relative_to(restored).as_posix(): path.read_bytes()
                    for path in restored.rglob("*")
                    if path.is_file()
                },
                contents,
            )

            retried = archive.archive_checkpoint_group(manager, "step-00000001", now=11)
            self.assertTrue(retried.reused_existing)
            self.assertTrue(retried.restore_probe_passed)

    def test_old_local_checkpoint_can_be_deleted_then_restored(self) -> None:
        with tempfile.TemporaryDirectory() as run_directory, tempfile.TemporaryDirectory() as archive_directory:
            policy = StoragePolicy(
                target_fraction=0.5,
                soft_fraction=0.6,
                high_fraction=0.7,
                critical_fraction=0.8,
                hard_fraction=0.9,
                retain_recent_checkpoints=1,
                trash_grace_seconds=0,
            )
            manager = StorageLifecycleManager(run_directory, policy=policy)
            first_contents = self._register_group(manager, step=1)
            self._register_group(manager, step=2)
            archive = FilesystemCheckpointArchive(archive_directory, namespace="run-1")
            archive.archive_checkpoint_group(manager, "step-00000001", now=10)
            archive.archive_checkpoint_group(manager, "step-00000002", now=11)

            plan = manager.plan_cleanup(
                disk=DiskSnapshot(total_bytes=1000, used_bytes=850, free_bytes=150),
                now=20,
            )
            self.assertEqual(
                set(plan.selected_artifact_ids),
                {
                    "step-00000001:.metadata",
                    "step-00000001:bundle-manifest.json",
                    "step-00000001:rank-00000.distcp",
                },
            )
            manager.apply_cleanup(plan, dry_run=False)
            manager.purge_trash(now=21)
            original = Path(run_directory) / "checkpoints" / "step-00000001"
            original.rmdir()

            archive.restore_checkpoint_group("step-00000001", original)

            self.assertEqual(
                {
                    path.relative_to(original).as_posix(): path.read_bytes()
                    for path in original.rglob("*")
                    if path.is_file()
                },
                first_contents,
            )

    def test_archive_corruption_is_detected(self) -> None:
        with tempfile.TemporaryDirectory() as run_directory, tempfile.TemporaryDirectory() as archive_directory:
            manager = StorageLifecycleManager(run_directory)
            self._register_group(manager, step=1)
            archive = FilesystemCheckpointArchive(archive_directory, namespace="run-1")
            receipt = archive.archive_checkpoint_group(manager, "step-00000001")
            object_path = Path(receipt.archive_uri.removeprefix("file://")) / receipt.objects[0].archive_relative_path
            object_path.write_bytes(b"corrupt")

            with self.assertRaisesRegex(ValueError, "verification failed"):
                archive.verify_checkpoint_group("step-00000001")

    def test_changed_source_and_overlapping_storage_roots_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as run_directory, tempfile.TemporaryDirectory() as archive_directory:
            manager = StorageLifecycleManager(run_directory)
            self._register_group(manager, step=1)
            source = Path(run_directory) / "checkpoints" / "step-00000001" / ".metadata"
            source.write_bytes(b"changed")
            archive = FilesystemCheckpointArchive(archive_directory, namespace="run-1")

            with self.assertRaisesRegex(ValueError, "changed after registration"):
                archive.archive_checkpoint_group(manager, "step-00000001")
            self.assertEqual(list(archive.namespace_root.glob("checkpoint-*")), [])
            self.assertTrue(
                all(
                    record.lease_owner is None
                    for record in manager.artifacts(checkpoint_group="step-00000001")
                )
            )

            nested_archive = FilesystemCheckpointArchive(
                Path(run_directory) / "durable-archive",
                namespace="run-1",
            )
            with self.assertRaisesRegex(ValueError, "separate trees"):
                nested_archive.archive_checkpoint_group(manager, "step-00000001")

    def test_atomic_group_transition_rejects_missing_archive_object(self) -> None:
        with tempfile.TemporaryDirectory() as run_directory:
            manager = StorageLifecycleManager(run_directory)
            self._register_group(manager, step=1)
            records = manager.artifacts(checkpoint_group="step-00000001")
            incomplete = {
                records[0].artifact_id: ("file:///durable/object", records[0].sha256)
            }

            with self.assertRaisesRegex(ValueError, "object set"):
                manager.mark_checkpoint_group_durable("step-00000001", incomplete)
            self.assertTrue(all(record.state == "complete" for record in records))


if __name__ == "__main__":
    unittest.main()
