"""Additional tests for experiments module coverage gaps."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch is not installed")
class PairedExperimentConfigValidationTests(unittest.TestCase):
    """Test additional PairedExperimentConfig validation paths."""

    def test_learning_rate_zero_rejected(self):
        from tepid_h1.experiments import PairedExperimentConfig

        with self.assertRaisesRegex(ValueError, "learning_rate"):
            PairedExperimentConfig(learning_rate=0)

    def test_learning_rate_negative_rejected(self):
        from tepid_h1.experiments import PairedExperimentConfig

        with self.assertRaisesRegex(ValueError, "learning_rate"):
            PairedExperimentConfig(learning_rate=-1)

    def test_max_gradient_norm_zero_rejected(self):
        from tepid_h1.experiments import PairedExperimentConfig

        with self.assertRaisesRegex(ValueError, "max_gradient_norm"):
            PairedExperimentConfig(max_gradient_norm=0)

    def test_trials_too_high_rejected(self):
        from tepid_h1.experiments import PairedExperimentConfig

        with self.assertRaisesRegex(ValueError, "trials"):
            PairedExperimentConfig(trials=21)

    def test_sequence_length_too_high_rejected(self):
        from tepid_h1.experiments import PairedExperimentConfig

        with self.assertRaisesRegex(ValueError, "sequence_length"):
            PairedExperimentConfig(sequence_length=65)

    def test_batches_zero_rejected(self):
        from tepid_h1.experiments import PairedExperimentConfig

        with self.assertRaisesRegex(ValueError, "batch_size"):
            PairedExperimentConfig(batch_size=0)

    def test_invalid_dtype_rejected(self):
        from tepid_h1.experiments import PairedExperimentConfig

        with self.assertRaisesRegex(ValueError, "dtype"):
            PairedExperimentConfig(device="cuda", dtype="int8")

    def test_gpu_with_bf16_without_support_rejected(self):
        from tepid_h1.experiments import PairedExperimentConfig, run_paired_smoke

        if torch.cuda.is_available():
            self.skipTest("CUDA is available in this test environment")
        if not torch.cuda.is_bf16_supported():
            self.skipTest("CUDA but no bf16 support")
        # If we reach here, bf16 IS supported so skip
        with self.assertRaisesRegex(RuntimeError, "bfloat16"):
            run_paired_smoke(
                PairedExperimentConfig(
                    steps=1, sequence_length=4, device="cuda", dtype="bfloat16"
                )
            )


@unittest.skipIf(torch is None, "PyTorch is not installed")
class GovernedCorpusValidationTests(unittest.TestCase):
    """Test governed corpus validation edge cases."""

    def test_invalid_start_step_bool_rejected(self):
        from tepid_h1.experiments import PairedExperimentConfig, load_governed_corpus

        with tempfile.TemporaryDirectory() as directory:
            corpus_path = Path(directory) / "corpus.jsonl"
            corpus_text = (
                b'{"id":"s1","source_id":"src","domain":"en","token_ids":[1,2,3,4,5,6]}\n'
            )
            corpus_path.write_bytes(corpus_text)
            inventory_path = Path(directory) / "inventory.json"
            inventory = {
                "schema_version": 1,
                "inventory_id": "test-inv",
                "owner": "tests",
                "generated_at": "2026-07-29T00:00:00Z",
                "sources": [
                    {
                        "id": "src",
                        "name": "Test",
                        "uri": "repo://test",
                        "snapshot": "v1",
                        "sha256": hashlib.sha256(corpus_text).hexdigest(),
                        "license_id": "CC0-1.0",
                        "license_category": "public_domain",
                        "commercial_use": True,
                        "rights_evidence": "test",
                        "languages": ["en"],
                        "domains": ["synthetic"],
                        "estimated_tokens": 6,
                        "pii_status": "absent",
                        "quality_status": "accepted",
                    }
                ],
                "repository_decontamination": {
                    "status": "complete",
                    "method": "test",
                    "benchmark_sets": ["heldout"],
                    "report_uri": "test",
                    "completed_at": "2026-07-29T00:00:00Z",
                },
            }
            inventory_path.write_text(json.dumps(inventory))

            with self.assertRaisesRegex(ValueError, "start_step"):
                load_governed_corpus(
                    corpus_path,
                    inventory_path,
                    PairedExperimentConfig(steps=1, sequence_length=5),
                    vocab_size=128,
                    start_step=True,
                )

    def test_invalid_start_step_negative_rejected(self):
        from tepid_h1.experiments import PairedExperimentConfig, load_governed_corpus

        with tempfile.TemporaryDirectory() as directory:
            corpus_path = Path(directory) / "corpus.jsonl"
            corpus_text = (
                b'{"id":"s1","source_id":"src","domain":"en","token_ids":[1,2,3,4,5,6]}\n'
            )
            corpus_path.write_bytes(corpus_text)
            inventory_path = Path(directory) / "inventory.json"
            inventory = {
                "schema_version": 1,
                "inventory_id": "test-inv",
                "owner": "tests",
                "generated_at": "2026-07-29T00:00:00Z",
                "sources": [
                    {
                        "id": "src",
                        "name": "Test",
                        "uri": "repo://test",
                        "snapshot": "v1",
                        "sha256": hashlib.sha256(corpus_text).hexdigest(),
                        "license_id": "CC0-1.0",
                        "license_category": "public_domain",
                        "commercial_use": True,
                        "rights_evidence": "test",
                        "languages": ["en"],
                        "domains": ["synthetic"],
                        "estimated_tokens": 6,
                        "pii_status": "absent",
                        "quality_status": "accepted",
                    }
                ],
                "repository_decontamination": {
                    "status": "complete",
                    "method": "test",
                    "benchmark_sets": ["heldout"],
                    "report_uri": "test",
                    "completed_at": "2026-07-29T00:00:00Z",
                },
            }
            inventory_path.write_text(json.dumps(inventory))

            with self.assertRaisesRegex(ValueError, "start_step"):
                load_governed_corpus(
                    corpus_path,
                    inventory_path,
                    PairedExperimentConfig(steps=1, sequence_length=5),
                    vocab_size=128,
                    start_step=-1,
                )

    def test_empty_corpus_rejected(self):
        from tepid_h1.experiments import PairedExperimentConfig, load_governed_corpus

        with tempfile.TemporaryDirectory() as directory:
            corpus_path = Path(directory) / "corpus.jsonl"
            # Write an empty file to trigger "at least one record" error
            corpus_text = b""
            corpus_path.write_bytes(corpus_text)
            inventory_path = Path(directory) / "inventory.json"
            inventory = {
                "schema_version": 1,
                "inventory_id": "test-inv",
                "owner": "tests",
                "generated_at": "2026-07-29T00:00:00Z",
                "sources": [
                    {
                        "id": "src",
                        "name": "Test",
                        "uri": "repo://test",
                        "snapshot": "v1",
                        "sha256": hashlib.sha256(b"").hexdigest(),
                        "license_id": "CC0-1.0",
                        "license_category": "public_domain",
                        "commercial_use": True,
                        "rights_evidence": "test",
                        "languages": ["en"],
                        "domains": ["synthetic"],
                        "estimated_tokens": 1,
                        "pii_status": "absent",
                        "quality_status": "accepted",
                    }
                ],
                "repository_decontamination": {
                    "status": "complete",
                    "method": "test",
                    "benchmark_sets": ["heldout"],
                    "report_uri": "test",
                    "completed_at": "2026-07-29T00:00:00Z",
                },
            }
            inventory_path.write_text(json.dumps(inventory))

            with self.assertRaisesRegex(ValueError, "at least one record"):
                load_governed_corpus(
                    corpus_path,
                    inventory_path,
                    PairedExperimentConfig(steps=1, sequence_length=5),
                    vocab_size=128,
                )

    def test_multiple_source_ids_rejected(self):
        from tepid_h1.experiments import PairedExperimentConfig, load_governed_corpus

        with tempfile.TemporaryDirectory() as directory:
            corpus_path = Path(directory) / "corpus.jsonl"
            corpus_text = (
                b'{"id":"s1","source_id":"src-a","domain":"en","token_ids":[1,2,3,4,5,6]}\n'
                b'{"id":"s2","source_id":"src-b","domain":"en","token_ids":[1,2,3,4,5,6]}\n'
            )
            corpus_path.write_bytes(corpus_text)
            inventory_path = Path(directory) / "inventory.json"
            inventory = {
                "schema_version": 1,
                "inventory_id": "test-inv",
                "owner": "tests",
                "generated_at": "2026-07-29T00:00:00Z",
                "sources": [
                    {
                        "id": "src-a",
                        "name": "A",
                        "uri": "repo://test/a",
                        "snapshot": "v1",
                        "sha256": hashlib.sha256(corpus_text).hexdigest(),
                        "license_id": "CC0-1.0",
                        "license_category": "public_domain",
                        "commercial_use": True,
                        "rights_evidence": "test",
                        "languages": ["en"],
                        "domains": ["synthetic"],
                        "estimated_tokens": 12,
                        "pii_status": "absent",
                        "quality_status": "accepted",
                    }
                ],
                "repository_decontamination": {
                    "status": "complete",
                    "method": "test",
                    "benchmark_sets": ["heldout"],
                    "report_uri": "test",
                    "completed_at": "2026-07-29T00:00:00Z",
                },
            }
            inventory_path.write_text(json.dumps(inventory))

            with self.assertRaisesRegex(ValueError, "exactly one source_id"):
                load_governed_corpus(
                    corpus_path,
                    inventory_path,
                    PairedExperimentConfig(steps=1, sequence_length=5),
                    vocab_size=128,
                )

    def test_source_absent_from_inventory_rejected(self):
        from tepid_h1.experiments import PairedExperimentConfig, load_governed_corpus

        with tempfile.TemporaryDirectory() as directory:
            corpus_path = Path(directory) / "corpus.jsonl"
            corpus_text = (
                b'{"id":"s1","source_id":"missing","domain":"en","token_ids":[1,2,3,4,5,6]}\n'
            )
            corpus_path.write_bytes(corpus_text)
            inventory_path = Path(directory) / "inventory.json"
            # Valid inventory but with a different source that exists
            inventory = {
                "schema_version": 1,
                "inventory_id": "test-inv",
                "owner": "tests",
                "generated_at": "2026-07-29T00:00:00Z",
                "sources": [
                    {
                        "id": "other-source",
                        "name": "Other",
                        "uri": "repo://test/other",
                        "snapshot": "v1",
                        "sha256": hashlib.sha256(corpus_text).hexdigest(),
                        "license_id": "CC0-1.0",
                        "license_category": "public_domain",
                        "commercial_use": True,
                        "rights_evidence": "test",
                        "languages": ["en"],
                        "domains": ["synthetic"],
                        "estimated_tokens": 6,
                        "pii_status": "absent",
                        "quality_status": "accepted",
                    }
                ],
                "repository_decontamination": {
                    "status": "complete",
                    "method": "test",
                    "benchmark_sets": ["heldout"],
                    "report_uri": "test",
                    "completed_at": "2026-07-29T00:00:00Z",
                },
            }
            inventory_path.write_text(json.dumps(inventory))

            # The audit passes, but the source_id "missing" is not in the inventory
            with self.assertRaisesRegex(ValueError, "absent from the inventory"):
                load_governed_corpus(
                    corpus_path,
                    inventory_path,
                    PairedExperimentConfig(steps=1, sequence_length=5),
                    vocab_size=128,
                )


@unittest.skipIf(torch is None, "PyTorch is not installed")
class CorpusValidationTests(unittest.TestCase):
    """Test _validate_corpus_record edge cases."""

    def test_missing_id_field(self):
        from tepid_h1.experiments import _validate_corpus_record

        with self.assertRaisesRegex(ValueError, "id"):
            _validate_corpus_record(
                {"source_id": "src", "domain": "en", "token_ids": [1, 2, 3, 4, 5, 6]},
                line_number=1,
                sequence_length=6,
                vocab_size=128,
            )

    def test_empty_id_field(self):
        from tepid_h1.experiments import _validate_corpus_record

        with self.assertRaisesRegex(ValueError, "id"):
            _validate_corpus_record(
                {"id": "", "source_id": "src", "domain": "en", "token_ids": [1, 2, 3, 4, 5, 6]},
                line_number=1,
                sequence_length=6,
                vocab_size=128,
            )

    def test_missing_source_id(self):
        from tepid_h1.experiments import _validate_corpus_record

        with self.assertRaisesRegex(ValueError, "source_id"):
            _validate_corpus_record(
                {"id": "s1", "domain": "en", "token_ids": [1, 2, 3, 4, 5, 6]},
                line_number=1,
                sequence_length=6,
                vocab_size=128,
            )

    def test_missing_domain(self):
        from tepid_h1.experiments import _validate_corpus_record

        with self.assertRaisesRegex(ValueError, "domain"):
            _validate_corpus_record(
                {"id": "s1", "source_id": "src", "token_ids": [1, 2, 3, 4, 5, 6]},
                line_number=1,
                sequence_length=6,
                vocab_size=128,
            )

    def test_token_ids_too_short(self):
        from tepid_h1.experiments import _validate_corpus_record

        with self.assertRaisesRegex(ValueError, "token_ids"):
            _validate_corpus_record(
                {"id": "s1", "source_id": "src", "domain": "en", "token_ids": [1, 2]},
                line_number=1,
                sequence_length=6,
                vocab_size=128,
            )

    def test_token_ids_out_of_vocab_range(self):
        from tepid_h1.experiments import _validate_corpus_record

        with self.assertRaisesRegex(ValueError, "token_ids"):
            _validate_corpus_record(
                {"id": "s1", "source_id": "src", "domain": "en", "token_ids": [1, 2, 3, 4, 5, 128]},
                line_number=1,
                sequence_length=6,
                vocab_size=128,
            )

    def test_token_ids_not_list(self):
        from tepid_h1.experiments import _validate_corpus_record

        with self.assertRaisesRegex(ValueError, "token_ids"):
            _validate_corpus_record(
                {"id": "s1", "source_id": "src", "domain": "en", "token_ids": "invalid"},
                line_number=1,
                sequence_length=6,
                vocab_size=128,
            )

    def test_token_id_is_bool(self):
        from tepid_h1.experiments import _validate_corpus_record

        with self.assertRaisesRegex(ValueError, "token_ids"):
            _validate_corpus_record(
                {"id": "s1", "source_id": "src", "domain": "en", "token_ids": [True, 2, 3, 4, 5, 6]},
                line_number=1,
                sequence_length=6,
                vocab_size=128,
            )

    def test_token_id_negative(self):
        from tepid_h1.experiments import _validate_corpus_record

        with self.assertRaisesRegex(ValueError, "token_ids"):
            _validate_corpus_record(
                {"id": "s1", "source_id": "src", "domain": "en", "token_ids": [-1, 2, 3, 4, 5, 6]},
                line_number=1,
                sequence_length=6,
                vocab_size=128,
            )


@unittest.skipIf(torch is None, "PyTorch is not installed")
class RatioStatisticsTests(unittest.TestCase):
    """Test _ratio_statistics edge cases."""

    def test_ratio_statistics_negative_values_rejected(self):
        from tepid_h1.experiments import _ratio_statistics

        with self.assertRaisesRegex(ValueError, "positive"):
            _ratio_statistics([1.0, -1.0, 2.0])

    def test_ratio_statistics_zero_value_rejected(self):
        from tepid_h1.experiments import _ratio_statistics

        with self.assertRaisesRegex(ValueError, "positive"):
            _ratio_statistics([1.0, 0.0, 2.0])

    def test_ratio_statistics_single_value(self):
        from tepid_h1.experiments import _ratio_statistics

        result = _ratio_statistics([4.0])
        self.assertEqual(result["samples"], 1)
        self.assertAlmostEqual(result["geometric_mean"], 4.0)
        self.assertEqual(result["log_sample_standard_deviation"], 0.0)

    def test_ratio_statistics_multiple_values(self):
        from tepid_h1.experiments import _ratio_statistics

        result = _ratio_statistics([1.0, 4.0])
        self.assertEqual(result["samples"], 2)
        self.assertGreater(result["ci95_low"], 0)
        self.assertGreater(result["ci95_high"], result["ci95_low"])


@unittest.skipIf(torch is None, "PyTorch is not installed")
class EnvironmentReportTests(unittest.TestCase):
    """Test _environment_report for CUDA code path coverage."""

    def test_cpu_environment_report(self):
        from tepid_h1.experiments import _environment_report

        report = _environment_report(torch.device("cpu"), torch.float32)
        self.assertEqual(report["device_type"], "cpu")
        self.assertEqual(report["dtype"], "float32")
        self.assertFalse(report["cuda_available"])
        self.assertNotIn("device_name", report)

    def test_cuda_environment_report_skipped_when_unavailable(self):
        from tepid_h1.experiments import _environment_report

        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        report = _environment_report(torch.device("cuda:0"), torch.float32)
        self.assertEqual(report["device_type"], "cuda")
        self.assertTrue(report["cuda_available"])
        self.assertIn("device_name", report)


if __name__ == "__main__":
    unittest.main()
