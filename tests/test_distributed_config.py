import json
import sys
import tempfile
import unittest
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from tepid_h1.cli import main
from tepid_h1.data.token_shards import write_token_manifest, write_token_shard
from tepid_h1.distributed import DistributedTrainingConfig


class DistributedTrainingConfigTests(unittest.TestCase):
    def test_preemption_file_is_optional_in_training_cli(self) -> None:
        from tepid_h1.cli import build_parser

        args = build_parser().parse_args(["m1-train", "--manifest", "manifest.json"])

        self.assertIsNone(args.preemption_file)

    def test_auto_resume_is_explicit_and_excludes_manual_resume(self) -> None:
        from tepid_h1.cli import build_parser

        parser = build_parser()
        args = parser.parse_args(
            ["m1-train", "--manifest", "manifest.json", "--auto-resume"]
        )

        self.assertTrue(args.auto_resume)
        with self.assertRaises(SystemExit):
            parser.parse_args(
                [
                    "m1-train",
                    "--manifest",
                    "manifest.json",
                    "--auto-resume",
                    "--resume-from",
                    "checkpoint",
                ]
            )

    def test_default_m1_contract_is_valid(self) -> None:
        config = DistributedTrainingConfig()

        self.assertEqual(config.model_variant, "350m")
        self.assertEqual(config.architecture, "hybrid")
        self.assertEqual(config.strategy, "fsdp")
        self.assertEqual(config.model_config().num_layers, 16)
        self.assertEqual(config.sequence_length, 512)

    def test_smoke_contract_supports_short_ddp_gloo_run(self) -> None:
        config = DistributedTrainingConfig(
            model_variant="smoke",
            strategy="ddp",
            backend="gloo",
            dtype="float32",
            steps=1,
            total_steps=2,
            warmup_steps=1,
            sequence_length=7,
            gradient_accumulation_steps=1,
        )

        self.assertEqual(config.model_config().vocab_size, 128)
        self.assertEqual(config.to_dict()["backend"], "gloo")
        self.assertEqual(config.resume_contract()["total_steps"], 2)
        self.assertNotIn("steps", config.resume_contract())

    def test_reference_context_limit_fails_closed(self) -> None:
        with self.assertRaisesRegex(ValueError, "global attention reference limit"):
            DistributedTrainingConfig(sequence_length=2048)

    def test_dense_baseline_can_use_the_model_position_limit(self) -> None:
        config = DistributedTrainingConfig(
            architecture="dense-baseline",
            sequence_length=2048,
        )

        self.assertEqual(config.architecture, "dense-baseline")
        self.assertEqual(config.model_config().max_position_embeddings, 32768)

    def test_invalid_training_recipe_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "strategy"):
            DistributedTrainingConfig(strategy="zero3")
        with self.assertRaisesRegex(ValueError, "architecture"):
            DistributedTrainingConfig(architecture="recurrent-only")
        with self.assertRaisesRegex(ValueError, "steps cannot exceed"):
            DistributedTrainingConfig(steps=11, total_steps=10, warmup_steps=1)
        with self.assertRaisesRegex(ValueError, "Adam betas"):
            DistributedTrainingConfig(adam_beta2=1.0)
        with self.assertRaisesRegex(ValueError, "checkpoint_reserve_bytes"):
            DistributedTrainingConfig(checkpoint_reserve_bytes=-1)

    def test_fla_backend_is_bound_to_hybrid_cuda_bfloat16_resume_contract(self) -> None:
        config = DistributedTrainingConfig(delta_backend="fla-gdn2")

        self.assertEqual(config.resume_contract()["delta_backend"], "fla-gdn2")
        with self.assertRaisesRegex(ValueError, "hybrid"):
            DistributedTrainingConfig(
                architecture="dense-baseline",
                delta_backend="fla-gdn2",
            )
        with self.assertRaisesRegex(ValueError, "bfloat16"):
            DistributedTrainingConfig(delta_backend="fla-gdn2", dtype="float32")
        with self.assertRaisesRegex(ValueError, "CUDA backend"):
            DistributedTrainingConfig(delta_backend="fla-gdn2", backend="gloo")

    def test_target_evidence_metadata_is_validated_and_peak_flops_is_not_resume_state(self) -> None:
        config = DistributedTrainingConfig(
            qualification_id="m1-paired-run-001",
            code_revision="0123456789abcdef",
            peak_flops_per_device=312e12,
        )

        self.assertEqual(config.resume_contract()["qualification_id"], "m1-paired-run-001")
        self.assertEqual(config.resume_contract()["code_revision"], "0123456789abcdef")
        self.assertNotIn("peak_flops_per_device", config.resume_contract())
        with self.assertRaisesRegex(ValueError, "qualification_id"):
            DistributedTrainingConfig(qualification_id=" ")
        with self.assertRaisesRegex(ValueError, "code_revision"):
            DistributedTrainingConfig(code_revision="")
        with self.assertRaisesRegex(ValueError, "peak_flops_per_device"):
            DistributedTrainingConfig(peak_flops_per_device=float("nan"))

    def test_cli_dry_run_validates_data_without_torch_runtime(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shard = root / "tokens.bin"
            write_token_shard(
                ([1, 2, 3, 4, 5, 6, 7, 2], [8, 9, 10, 11, 12, 13, 14, 2]),
                shard,
                vocab_size=128,
                eos_token_id=2,
            )
            manifest = root / "manifest.json"
            write_token_manifest(
                manifest,
                corpus_id="smoke-v1",
                vocab_size=128,
                eos_token_id=2,
                shard_paths=(shard,),
            )
            argv = [
                "tepid-h1",
                "m1-train",
                "--manifest",
                str(manifest),
                "--model-variant",
                "smoke",
                "--qualification-id",
                "dry-run-pair",
                "--code-revision",
                "0123456789abcdef",
                "--peak-flops-per-device",
                "1000000000000",
                "--strategy",
                "ddp",
                "--backend",
                "gloo",
                "--dtype",
                "float32",
                "--steps",
                "1",
                "--total-steps",
                "2",
                "--warmup-steps",
                "1",
                "--sequence-length",
                "7",
                "--gradient-accumulation-steps",
                "1",
                "--dry-run",
            ]
            with patch.object(sys, "argv", argv), patch(
                "sys.stdout", new=StringIO()
            ) as stdout:
                result = main()
            with patch.object(
                sys,
                "argv",
                [*argv[:-1], "--auto-resume", "--dry-run"],
            ), self.assertRaisesRegex(ValueError, "steps to equal"):
                main()

        report = json.loads(stdout.getvalue())
        self.assertEqual(result, 0)
        self.assertEqual(report["status"], "dry_run_validated")
        self.assertFalse(report["runtime_executed"])
        self.assertEqual(report["config"]["qualification_id"], "dry-run-pair")
        self.assertEqual(report["config"]["code_revision"], "0123456789abcdef")
        self.assertEqual(report["config"]["peak_flops_per_device"], 1e12)


if __name__ == "__main__":
    unittest.main()
