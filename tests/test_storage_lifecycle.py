import tempfile
import unittest
from pathlib import Path

from tepid_h1.data.decontamination import file_sha256
from tepid_h1.storage import DiskSnapshot, StorageLifecycleManager, StoragePolicy


class StorageLifecycleTests(unittest.TestCase):
    def _policy(self, **overrides):
        values = {
            "target_fraction": 0.50,
            "soft_fraction": 0.60,
            "high_fraction": 0.70,
            "critical_fraction": 0.80,
            "hard_fraction": 0.90,
            "retain_recent_checkpoints": 2,
            "stale_writing_seconds": 10,
            "cache_ttl_seconds": 10,
            "diagnostic_ttl_seconds": 10,
            "trash_grace_seconds": 0,
        }
        values.update(overrides)
        return StoragePolicy(**values)

    def test_cache_cleanup_is_dry_run_then_two_phase_delete(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / "compile.cache"
            cache.write_bytes(b"cache-data")
            manager = StorageLifecycleManager(root, policy=self._policy())
            manager.register("cache-1", cache, kind="cache", created_at=0)
            disk = DiskSnapshot(total_bytes=1000, used_bytes=700, free_bytes=300)

            plan = manager.plan_cleanup(disk=disk, now=20)
            dry_run = manager.apply_cleanup(plan, dry_run=True)

            self.assertEqual(plan.selected_artifact_ids, ("cache-1",))
            self.assertTrue(cache.exists())
            self.assertEqual(dry_run.trashed_bytes, 0)

            applied = manager.apply_cleanup(plan, dry_run=False)
            self.assertFalse(cache.exists())
            self.assertEqual(applied.trashed_bytes, len(b"cache-data"))
            self.assertEqual(manager.artifact("cache-1").state, "trash")

            purged = manager.purge_trash(now=21)
            self.assertEqual(purged["deleted_artifact_ids"], ["cache-1"])
            self.assertEqual(manager.artifact("cache-1").state, "deleted")

    def test_checkpoint_reservation_selects_cache_but_requires_real_purge(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / "compile.cache"
            cache.write_bytes(b"x" * 250)
            manager = StorageLifecycleManager(root, policy=self._policy())
            manager.register("cache", cache, kind="cache", created_at=20)

            plan = manager.plan_cleanup(
                disk=DiskSnapshot(total_bytes=1000, used_bytes=500, free_bytes=100),
                required_free_bytes=300,
                now=20,
            )

            self.assertEqual(plan.selected_artifact_ids, ("cache",))
            self.assertEqual(plan.target_release_bytes, 200)
            self.assertEqual(plan.eventual_free_bytes_after_purge, 350)
            self.assertTrue(plan.pause_required_after_plan)

    def test_trash_move_does_not_clear_an_immediate_hard_watermark_pause(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / "compile.cache"
            cache.write_bytes(b"x" * 500)
            manager = StorageLifecycleManager(root, policy=self._policy())
            manager.register("cache", cache, kind="cache", created_at=0)

            plan = manager.plan_cleanup(
                disk=DiskSnapshot(total_bytes=1000, used_bytes=950, free_bytes=50),
                now=20,
            )

            self.assertEqual(plan.selected_artifact_ids, ("cache",))
            self.assertTrue(plan.pause_required_after_plan)

    def test_checkpoint_reservation_must_be_a_non_negative_integer(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            manager = StorageLifecycleManager(directory, policy=self._policy())
            for value in (-1, True, 1.5):
                with self.subTest(value=value), self.assertRaisesRegex(
                    ValueError,
                    "required_free_bytes",
                ):
                    manager.plan_cleanup(required_free_bytes=value)  # type: ignore[arg-type]

    def test_recent_pinned_and_leased_checkpoints_are_protected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manager = StorageLifecycleManager(
                root,
                policy=self._policy(retain_recent_checkpoints=3),
            )
            for step in range(5):
                checkpoint = root / f"step-{step}.pt"
                checkpoint.write_bytes(f"checkpoint-{step}".encode())
                artifact_id = f"checkpoint-{step}"
                manager.register(
                    artifact_id,
                    checkpoint,
                    kind="checkpoint",
                    recoverable=True,
                    checkpoint_step=step,
                    created_at=float(step),
                )
                manager.mark_durable(
                    artifact_id,
                    durable_uri=f"object://run/{checkpoint.name}",
                    durable_sha256=file_sha256(checkpoint),
                    now=float(step),
                )
            manager.set_pinned("checkpoint-0", pinned=True, now=10)
            manager.acquire_lease(
                "checkpoint-1",
                owner="evaluation",
                ttl_seconds=100,
                now=10,
            )

            plan = manager.plan_cleanup(
                disk=DiskSnapshot(total_bytes=1000, used_bytes=850, free_bytes=150),
                now=20,
            )

            self.assertEqual(plan.selected_artifact_ids, ())
            self.assertEqual(
                set(plan.protected_artifact_ids),
                {"checkpoint-2", "checkpoint-3", "checkpoint-4"},
            )
            self.assertTrue((root / "step-0.pt").exists())
            self.assertTrue((root / "step-1.pt").exists())

    def test_released_old_durable_checkpoint_becomes_eligible(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manager = StorageLifecycleManager(root, policy=self._policy(retain_recent_checkpoints=1))
            for step in range(2):
                checkpoint = root / f"step-{step}.pt"
                checkpoint.write_bytes(f"checkpoint-{step}".encode())
                artifact_id = f"checkpoint-{step}"
                manager.register(
                    artifact_id,
                    checkpoint,
                    kind="checkpoint",
                    recoverable=True,
                    checkpoint_step=step,
                    created_at=float(step),
                )
                manager.mark_durable(
                    artifact_id,
                    durable_uri=f"object://run/{checkpoint.name}",
                    durable_sha256=file_sha256(checkpoint),
                    now=float(step),
                )

            plan = manager.plan_cleanup(
                disk=DiskSnapshot(total_bytes=1000, used_bytes=850, free_bytes=150),
                now=20,
            )

            self.assertEqual(plan.selected_artifact_ids, ("checkpoint-0",))
            self.assertEqual(plan.protected_artifact_ids, ("checkpoint-1",))

    def test_checkpoint_shards_are_protected_and_selected_as_one_group(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manager = StorageLifecycleManager(root, policy=self._policy(retain_recent_checkpoints=1))
            for step in range(2):
                for rank in range(2):
                    shard = root / f"step-{step}-rank-{rank}.distcp"
                    shard.write_bytes(f"checkpoint-{step}-rank-{rank}".encode())
                    artifact_id = f"checkpoint-{step}-rank-{rank}"
                    manager.register(
                        artifact_id,
                        shard,
                        kind="checkpoint",
                        recoverable=True,
                        checkpoint_step=step,
                        checkpoint_group=f"step-{step}",
                        created_at=float(step),
                    )
                    manager.mark_durable(
                        artifact_id,
                        durable_uri=f"object://run/{shard.name}",
                        durable_sha256=file_sha256(shard),
                        now=float(step),
                    )

            plan = manager.plan_cleanup(
                disk=DiskSnapshot(total_bytes=1000, used_bytes=710, free_bytes=290),
                now=20,
            )

            self.assertEqual(
                set(plan.selected_artifact_ids),
                {"checkpoint-0-rank-0", "checkpoint-0-rank-1"},
            )
            self.assertEqual(
                set(plan.protected_artifact_ids),
                {"checkpoint-1-rank-0", "checkpoint-1-rank-1"},
            )

    def test_manifest_change_invalidates_cleanup_plan(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / "cache.bin"
            cache.write_bytes(b"cache")
            manager = StorageLifecycleManager(root, policy=self._policy())
            manager.register("cache", cache, kind="cache", created_at=0)
            plan = manager.plan_cleanup(
                disk=DiskSnapshot(total_bytes=1000, used_bytes=700, free_bytes=300),
                now=20,
            )

            manager.set_pinned("cache", pinned=True, now=21)

            with self.assertRaisesRegex(RuntimeError, "stale"):
                manager.apply_cleanup(plan, dry_run=False)
            self.assertTrue(cache.exists())

    def test_partial_checkpoint_group_is_not_collected_as_stale_writing(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manager = StorageLifecycleManager(root, policy=self._policy())
            checkpoint = root / "step-1"
            checkpoint.mkdir()
            for name, state in (("metadata", "complete"), ("rank.distcp", "writing")):
                path = checkpoint / name
                path.write_bytes(name.encode())
                manager.register(
                    name,
                    path,
                    kind="checkpoint",
                    state=state,
                    recoverable=True,
                    checkpoint_step=1,
                    checkpoint_group="step-1",
                    created_at=0,
                )

            plan = manager.plan_cleanup(
                disk=DiskSnapshot(total_bytes=1000, used_bytes=950, free_bytes=50),
                now=20,
            )

            self.assertEqual(plan.selected_artifact_ids, ())
            self.assertTrue(plan.pause_required_after_plan)
            self.assertTrue(all(path.exists() for path in checkpoint.iterdir()))

    def test_active_lease_and_unknown_file_are_never_collected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / "cache.bin"
            unknown = root / "user-owned.txt"
            cache.write_bytes(b"cache")
            unknown.write_text("keep", encoding="utf-8")
            manager = StorageLifecycleManager(root, policy=self._policy())
            manager.register("cache", cache, kind="cache", created_at=0)
            manager.acquire_lease("cache", owner="trainer", ttl_seconds=100, now=10)

            plan = manager.plan_cleanup(
                disk=DiskSnapshot(total_bytes=1000, used_bytes=950, free_bytes=50),
                now=20,
            )

            self.assertEqual(plan.selected_artifact_ids, ())
            self.assertTrue(plan.pause_required_after_plan)
            self.assertEqual(unknown.read_text(encoding="utf-8"), "keep")

    def test_active_lease_cannot_be_taken_over_by_another_owner(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / "cache.bin"
            cache.write_bytes(b"cache")
            manager = StorageLifecycleManager(root, policy=self._policy())
            manager.register("cache", cache, kind="cache", created_at=0)
            manager.acquire_lease("cache", owner="worker-a", ttl_seconds=100, now=10)

            with self.assertRaisesRegex(RuntimeError, "active lease"):
                manager.acquire_lease("cache", owner="worker-b", ttl_seconds=100, now=20)

            renewed = manager.acquire_lease(
                "cache",
                owner="worker-a",
                ttl_seconds=100,
                now=30,
            )
            self.assertEqual(renewed.lease_expires_at, 130)

    def test_symlinks_and_broad_roots_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "broad"):
            StorageLifecycleManager("/")
        with tempfile.TemporaryDirectory() as directory, tempfile.TemporaryDirectory() as outside:
            root = Path(directory)
            target = Path(outside) / "target.bin"
            target.write_bytes(b"target")
            link = root / "link.bin"
            link.symlink_to(target)
            manager = StorageLifecycleManager(root, policy=self._policy())

            with self.assertRaisesRegex(ValueError, "symbolic"):
                manager.register("link", link, kind="cache")

    def test_durable_transition_requires_matching_checksum(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "checkpoint.pt"
            checkpoint.write_bytes(b"checkpoint")
            manager = StorageLifecycleManager(root, policy=self._policy())
            manager.register(
                "checkpoint",
                checkpoint,
                kind="checkpoint",
                recoverable=True,
                checkpoint_step=1,
            )

            with self.assertRaisesRegex(ValueError, "checksum"):
                manager.mark_durable(
                    "checkpoint",
                    durable_uri="object://checkpoint.pt",
                    durable_sha256="0" * 64,
                )


if __name__ == "__main__":
    unittest.main()
