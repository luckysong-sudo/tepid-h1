import json
import tempfile
import unittest
from pathlib import Path


class CLIParserTests(unittest.TestCase):
    def test_plan_command(self):
        from tepid_h1.cli import build_parser

        parser = build_parser()
        args = parser.parse_args(["plan"])
        self.assertEqual(args.command, "plan")
        self.assertEqual(args.variant, "prototype")

        args_reference = parser.parse_args(["plan", "--variant", "reference"])
        self.assertEqual(args_reference.variant, "reference")

        args_350m = parser.parse_args(["plan", "--variant", "350m"])
        self.assertEqual(args_350m.variant, "350m")

    def test_m1_size_report_command(self):
        from tepid_h1.cli import build_parser

        args = build_parser().parse_args(
            ["m1-size-report", "--world-size", "16", "--training-tokens", "1000"]
        )

        self.assertEqual(args.world_size, 16)
        self.assertEqual(args.training_tokens, 1000)

    def test_token_shard_pack_command(self):
        from tepid_h1.cli import build_parser

        args = build_parser().parse_args(
            [
                "token-shard-pack",
                "--input",
                "tokens.jsonl",
                "--output-directory",
                "packed",
                "--corpus-id",
                "corpus-v1",
                "--vocab-size",
                "81920",
                "--eos-token-id",
                "2",
            ]
        )

        self.assertEqual(args.corpus_id, "corpus-v1")
        self.assertEqual(args.vocab_size, 81920)

    def test_storage_gc_defaults_to_dry_run(self):
        from tepid_h1.cli import build_parser

        args = build_parser().parse_args(["storage-gc", "--root", "/tmp/training-storage"])

        self.assertFalse(args.apply)
        self.assertFalse(args.purge_expired_trash)

    def test_m1_train_defaults_to_fsdp(self):
        from tepid_h1.cli import build_parser

        args = build_parser().parse_args(["m1-train", "--manifest", "manifest.json"])

        self.assertEqual(args.model_variant, "350m")
        self.assertEqual(args.delta_backend, "eager")
        self.assertEqual(args.strategy, "fsdp")
        self.assertEqual(args.dtype, "bfloat16")

    def test_delta_gdn2_candidate_and_status_commands(self):
        from tepid_h1.cli import build_parser

        validation = build_parser().parse_args(
            [
                "delta-validate",
                "--candidate",
                "fla-gdn2",
                "--device",
                "cuda",
                "--dtype",
                "bfloat16",
            ]
        )
        status = build_parser().parse_args(["delta-kernel-status"])

        self.assertEqual(validation.candidate, "fla-gdn2")
        self.assertEqual(status.command, "delta-kernel-status")

    def test_data_audit_command(self):
        from tepid_h1.cli import build_parser

        parser = build_parser()
        with tempfile.NamedTemporaryFile(suffix=".json") as f:
            args = parser.parse_args(["data-audit", f.name])
            self.assertEqual(args.command, "data-audit")
            self.assertEqual(Path(args.inventory), Path(f.name))

    def test_decontaminate_command(self):
        from tepid_h1.cli import build_parser

        parser = build_parser()
        with tempfile.NamedTemporaryFile(suffix=".jsonl") as training, tempfile.NamedTemporaryFile(
            suffix=".jsonl"
        ) as benchmark:
            args = parser.parse_args(
                [
                    "decontaminate",
                    "--training",
                    training.name,
                    "--benchmark",
                    benchmark.name,
                ]
            )
            self.assertEqual(args.ngram_size, 5)
            self.assertAlmostEqual(args.threshold, 0.8, places=6)

    def test_tokenizer_benchmark_command(self):
        from tepid_h1.cli import build_parser

        parser = build_parser()
        with tempfile.NamedTemporaryFile(suffix=".jsonl") as corpus:
            args = parser.parse_args(
                [
                    "tokenizer-benchmark",
                    "--corpus",
                    corpus.name,
                    "--candidate",
                    "64000=/fake/64k.json",
                    "--candidate",
                    "80000=/fake/80k.json",
                    "--candidate",
                    "96000=/fake/96k.json",
                ]
            )
            self.assertEqual(len(args.candidate), 3)

    def test_train_smoke_command_validation(self):
        from tepid_h1.cli import build_parser

        parser = build_parser()
        args = parser.parse_args(["train-smoke"])
        self.assertEqual(args.command, "train-smoke")

    def test_corpus_stats_command(self):
        from tepid_h1.cli import build_parser

        parser = build_parser()
        with tempfile.NamedTemporaryFile(suffix=".jsonl") as corpus:
            args = parser.parse_args(["corpus-stats", corpus.name])
            self.assertEqual(args.command, "corpus-stats")

    def test_compare_smoke_command(self):
        from tepid_h1.cli import build_parser

        parser = build_parser()
        args = parser.parse_args(
            [
                "compare-smoke",
                "--steps",
                "1",
                "--device",
                "cpu",
            ]
        )
        self.assertEqual(args.steps, 1)
        self.assertEqual(args.device, "cpu")


class CLIIntegrationTests(unittest.TestCase):
    def test_plan_command_outputs_json(self):
        import sys
        from io import StringIO
        from unittest.mock import patch

        from tepid_h1.cli import main

        with patch.object(sys, "argv", ["tepid-h1", "plan"]), patch(
            "sys.stdout", new=StringIO()
        ) as mock_stdout:
            result = main()
            self.assertEqual(result, 0)
            output = mock_stdout.getvalue()
            plan = json.loads(output)

        self.assertIn("config", plan)
        self.assertIn("module_counts", plan)
        self.assertIn("layers", plan)
        self.assertEqual(plan["config"]["vocab_size"], 4096)
        self.assertEqual(plan["config"]["num_layers"], 8)

    def test_m1_size_report_outputs_static_gate_status(self):
        import sys
        from io import StringIO
        from unittest.mock import patch

        from tepid_h1.cli import main

        with patch.object(
            sys,
            "argv",
            ["tepid-h1", "m1-size-report", "--world-size", "8", "--training-tokens", "1000"],
        ), patch("sys.stdout", new=StringIO()) as mock_stdout:
            result = main()

        report = json.loads(mock_stdout.getvalue())
        self.assertEqual(result, 0)
        self.assertEqual(report["parameters"]["physical_parameters"], 347_653_152)
        self.assertFalse(report["gates"]["model_instantiated"])

    def test_data_audit_requires_inventory(self):
        from tepid_h1.cli import build_parser

        parser = build_parser()
        with self.assertRaises(SystemExit):
            parser.parse_args(["data-audit"])

    def test_moe_balance_report_arguments(self):
        from tepid_h1.cli import build_parser

        args = build_parser().parse_args(
            ["moe-balance-report", "--batch-size", "2", "--steps", "3", "--max-load-cv", "0.3"]
        )

        self.assertEqual(args.batch_size, 2)
        self.assertEqual(args.steps, 3)
        self.assertEqual(args.max_load_cv, 0.3)

    def test_moe_balance_report_produces_valid_json(self):
        import json
        import sys
        import tempfile
        from unittest.mock import patch

        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            report_path = f.name
        try:
            with patch.object(sys, "argv", [
                "tepid-h1", "moe-balance-report",
                "--batch-size", "2", "--sequence-length", "8",
                "--steps", "1", "--seed", "42",
                "--max-load-cv", "0.5",
                "--report", report_path,
            ]):
                from tepid_h1.cli import main
                result = main()

            self.assertEqual(result, 0)
            data = json.loads(Path(report_path).read_text())
            self.assertEqual(data["schema_version"], 1)
            self.assertTrue(data["routing"]["passed"])
            self.assertEqual(data["routing"]["moe_layers"], 2)
            self.assertEqual(data["config"]["steps"], 1)
        finally:
            Path(report_path).unlink(missing_ok=True)

    def test_delta_validate_skip_gradients_argument(self):
        from tepid_h1.cli import build_parser

        args = build_parser().parse_args([
            "delta-validate", "--backend", "eager",
            "--skip-gradients", "--sequence-length", "16",
        ])
        self.assertTrue(args.skip_gradients)

    def test_train_smoke_command_accepts_valid_steps(self):
        from tepid_h1.cli import build_parser

        parser = build_parser()
        args = parser.parse_args(["train-smoke", "--steps", "2"])
        self.assertEqual(args.steps, 2)

    def test_train_smoke_command_accepts_valid_seq_len(self):
        from tepid_h1.cli import build_parser

        parser = build_parser()
        args = parser.parse_args(["train-smoke", "--sequence-length", "16"])
        self.assertEqual(args.sequence_length, 16)

    def test_compare_smoke_command_accepts_corpus_arg(self):
        from tepid_h1.cli import build_parser

        parser = build_parser()
        with tempfile.NamedTemporaryFile(suffix=".jsonl") as corpus:
            args = parser.parse_args(["compare-smoke", "--corpus", corpus.name])
            self.assertEqual(str(args.corpus), corpus.name)

    def test_corpus_stats_command(self):
        from tepid_h1.cli import build_parser

        parser = build_parser()
        with tempfile.NamedTemporaryFile(suffix=".jsonl") as corpus:
            args = parser.parse_args(["corpus-stats", corpus.name])
            self.assertEqual(args.command, "corpus-stats")

    def test_corpus_compare_command(self):
        from tepid_h1.cli import build_parser

        parser = build_parser()
        with tempfile.NamedTemporaryFile(suffix=".jsonl") as training, tempfile.NamedTemporaryFile(suffix=".jsonl") as validation:
            args = parser.parse_args(["corpus-compare", training.name, validation.name])
            self.assertEqual(args.command, "corpus-compare")

    def test_baseline_report_command(self):
        import sys
        from io import StringIO
        from unittest.mock import patch

        from tepid_h1.cli import main

        with patch.object(sys, "argv", ["tepid-h1", "baseline-report", "--variant", "smoke"]), patch(
            "sys.stdout", new=StringIO()
        ) as mock_stdout:
            result = main()

        self.assertEqual(result, 0)
        output = mock_stdout.getvalue()
        self.assertIn("baseline", output)

    def test_retrieval_generate_command(self):
        import sys
        from io import StringIO
        from unittest.mock import patch

        from tepid_h1.cli import main

        with tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False) as prompts, tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False) as answers:
            with patch.object(sys, "argv", [
                "tepid-h1", "retrieval-generate",
                "--prompts", prompts.name,
                "--answers", answers.name,
                "--length", "64",
                "--position", "0.5",
                "--seed", "42",
            ]):
                result = main()

            self.assertEqual(result, 0)
            Path(prompts.name).unlink(missing_ok=True)
            Path(answers.name).unlink(missing_ok=True)

    def test_data_audit_command_valid_inventory(self):
        import sys
        from io import StringIO
        from unittest.mock import patch

        from tepid_h1.cli import main

        with tempfile.NamedTemporaryFile(suffix=".json", delete=False, mode='w') as f:
            f.write(open('configs/data_inventory.example.json').read())
            f.flush()
            inventory_path = f.name

        with patch.object(sys, "argv", ["tepid-h1", "data-audit", inventory_path]):
            result = main()

        self.assertEqual(result, 0)
        Path(inventory_path).unlink(missing_ok=True)

    def test_corpus_stats_command_valid_file(self):
        import sys
        from io import StringIO
        from unittest.mock import patch

        from tepid_h1.cli import main

        with tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False, mode='w') as f:
            f.write('{"id": "1", "source_id": "test", "domain": "en", "token_ids": [1, 2, 3]}\n')
            f.flush()
            corpus_path = f.name

        with patch.object(sys, "argv", ["tepid-h1", "corpus-stats", corpus_path]):
            result = main()

        self.assertEqual(result, 0)
        Path(corpus_path).unlink(missing_ok=True)

    def test_version_command(self):
        import sys
        from unittest.mock import patch

        from tepid_h1.cli import build_parser

        parser = build_parser()
        with self.assertRaises(SystemExit):
            with patch.object(sys, "argv", ["tepid-h1", "--version"]):
                parser.parse_args()

    def test_delta_validate_skip_gradients_produces_report(self):
        import json
        import sys
        import tempfile
        from unittest.mock import patch

        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            report_path = f.name
        try:
            with patch.object(sys, "argv", [
                "tepid-h1", "delta-validate",
                "--backend", "eager", "--device", "cpu",
                "--skip-gradients", "--sequence-length", "8",
                "--iterations", "1", "--seed", "71",
                "--report", report_path,
            ]):
                from tepid_h1.cli import main
                result = main()

            self.assertEqual(result, 0)
            data = json.loads(Path(report_path).read_text())
            self.assertTrue(data["numerical_passed"])
            self.assertEqual(data["config"]["verify_gradients"], False)
        finally:
            Path(report_path).unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
