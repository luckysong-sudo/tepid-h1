import json
import tempfile
import unittest
from pathlib import Path

from tepid_h1.data.decontamination import file_sha256
from tepid_h1.distributed import DistributedTrainingConfig
from tepid_h1.distributed.checkpoint import prepare_automatic_recovery
from tepid_h1.storage import StorageLifecycleManager


def _config() -> DistributedTrainingConfig:
    return DistributedTrainingConfig(
        model_variant="smoke",
        strategy="ddp",
        backend="gloo",
        dtype="float32",
        steps=2,
        total_steps=2,
        warmup_steps=1,
        sequence_length=7,
        gradient_accumulation_steps=1,
    )


def _write_bundle(
    root: Path,
    *,
    step: int,
    config: DistributedTrainingConfig,
    manifest_sha256: str,
    world_size: int = 2,
) -> Path:
    checkpoint = root / "checkpoints" / f"step-{step:08d}"
    checkpoint.mkdir(parents=True)
    payload = checkpoint / "payload.bin"
    payload.write_bytes(f"checkpoint-{step}".encode())
    trainer_state = checkpoint / "trainer-state.json"
    trainer_state.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "step": step,
                "world_size": world_size,
                "training_contract": config.resume_contract(),
                "manifest_content_sha256": manifest_sha256,
            }
        ),
        encoding="utf-8",
    )
    files = [
        {
            "path": path.relative_to(checkpoint).as_posix(),
            "sha256": file_sha256(path),
            "byte_count": path.stat().st_size,
        }
        for path in sorted((payload, trainer_state))
    ]
    (checkpoint / "bundle-manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "step": step,
                "world_size": world_size,
                "files": files,
            }
        ),
        encoding="utf-8",
    )
    return checkpoint


class DistributedRecoveryTests(unittest.TestCase):
    def test_latest_corrupt_candidate_rolls_back_to_verified_checkpoint(self) -> None:
        config = _config()
        manifest_sha256 = "a" * 64
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = _write_bundle(
                root,
                step=1,
                config=config,
                manifest_sha256=manifest_sha256,
            )
            latest = _write_bundle(
                root,
                step=2,
                config=config,
                manifest_sha256=manifest_sha256,
            )
            (latest / "payload.bin").write_bytes(b"corrupt")

            plan = prepare_automatic_recovery(
                root,
                config=config,
                world_size=2,
                manifest_content_sha256=manifest_sha256,
            )
            latest_still_active = latest.exists()
            governed_rejected_files = len(
                StorageLifecycleManager(root).artifacts(kind="partial")
            )

        self.assertEqual(plan["checkpoint"], str(first.resolve()))
        self.assertEqual(plan["checkpoint_step"], 1)
        self.assertEqual(plan["rejected_candidate_count"], 1)
        self.assertEqual(plan["rollback_steps"], 1)
        self.assertEqual(
            plan["abandoned_partials"]["quarantined_rejected_directory_count"],
            1,
        )
        self.assertFalse(latest_still_active)
        self.assertEqual(governed_rejected_files, 3)

    def test_incompatible_candidates_fail_closed(self) -> None:
        config = _config()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _write_bundle(
                root,
                step=1,
                config=config,
                manifest_sha256="b" * 64,
            )

            with self.assertRaisesRegex(ValueError, "token manifest digest"):
                prepare_automatic_recovery(
                    root,
                    config=config,
                    world_size=2,
                    manifest_content_sha256="a" * 64,
                )
            self.assertTrue((root / "checkpoints" / "step-00000001").is_dir())
            self.assertEqual(
                StorageLifecycleManager(root).artifacts(kind="partial"),
                (),
            )

    def test_abandoned_partial_is_moved_and_registered_for_gc(self) -> None:
        config = _config()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            partial = root / "checkpoints" / ".step-00000001.partial"
            partial.mkdir(parents=True)
            (partial / "rank.distcp").write_bytes(b"incomplete")

            plan = prepare_automatic_recovery(
                root,
                config=config,
                world_size=2,
                manifest_content_sha256="a" * 64,
            )
            records = StorageLifecycleManager(root).artifacts(kind="partial")

            self.assertEqual(plan["mode"], "fresh")
            self.assertEqual(
                plan["abandoned_partials"]["newly_registered_file_count"],
                1,
            )
            self.assertFalse(partial.exists())
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0].state, "writing")
            self.assertTrue((root / records[0].relative_path).is_file())


if __name__ == "__main__":
    unittest.main()
