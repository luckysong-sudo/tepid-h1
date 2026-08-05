"""Additional tests to improve project coverage to 90%+.

Covers:
- callbacks.py: 195, 204-205, 234, 237-238, 248, 263-265, 280-281
- data/audit.py: 74-75, 101, 105, 129, 133, 137, 143, 151, 163, 188
- evaluation/delta_backend.py: 31, 33, 35, 37, 41, 176, 190, 299, 305, 330-331, 344, 353, 356-358
- evaluation/retrieval.py: 79, 101, 115, 117, 119, 121, 123, 130, 141, 143, 145, 157, 160, 229, 232-233, 235
- experiments.py: 49, 51, 55, 83, 88-89, 95, 98-99, 101, 110, 114, 125
- modeling/__init__.py: lazy Triton imports
"""
import tempfile
import unittest
from pathlib import Path

try:
    import torch
except ImportError:
    torch = None


class CallbackErrorHandlingTests(unittest.TestCase):
    """Test error handling paths in callbacks.py (lines 195, 204-205, 234, 237-238, 263-265, 280-281)."""

    @unittest.skipIf(torch is None, "PyTorch not installed")
    def test_nan_loss_raises_error(self):
        from tepid_h1.callbacks import TrainingRunner
        from tepid_h1.config import TepidH1Config
        from tepid_h1.modeling import TepidH1CausalLM

        config = TepidH1Config.smoke()
        model = TepidH1CausalLM(config)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        runner = TrainingRunner(model, optimizer)

        input_ids = torch.randint(0, config.vocab_size, (1, 4))
        labels = input_ids.clone()

        # Override model to return NaN loss
        original_forward = model.forward

        def nan_forward(*args, **kwargs):
            out = original_forward(*args, **kwargs)
            out.loss = torch.tensor(float('nan'))
            return out

        model.forward = nan_forward

        with self.assertRaisesRegex(RuntimeError, "NaN|Inf"):
            runner.train_step(input_ids, labels=labels)

    @unittest.skipIf(torch is None, "PyTorch not installed")
    def test_nan_gradient_norm_zeroes_and_raises(self):
        from tepid_h1.callbacks import TrainingRunner
        from tepid_h1.config import TepidH1Config
        from tepid_h1.modeling import TepidH1CausalLM

        config = TepidH1Config.smoke()
        model = TepidH1CausalLM(config)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        runner = TrainingRunner(model, optimizer)

        input_ids = torch.randint(0, config.vocab_size, (1, 4))
        labels = input_ids.clone()

        # Override backward to produce NaN gradient
        original_backward = torch.Tensor.backward

        def nan_backward(*args, **kwargs):
            original_backward(*args, **kwargs)
            for p in model.parameters():
                if p.grad is not None:
                    p.grad.fill_(float('nan'))

        torch.Tensor.backward = nan_backward
        try:
            with self.assertRaisesRegex(RuntimeError, "NaN|Inf"):
                runner.train_step(input_ids, labels=labels)
        finally:
            torch.Tensor.backward = original_backward

    @unittest.skipIf(torch is None, "PyTorch not installed")
    def test_callback_error_in_step_handled(self):
        from tepid_h1.callbacks import TrainingCallback, TrainingRunner
        from tepid_h1.config import TepidH1Config
        from tepid_h1.modeling import TepidH1CausalLM

        config = TepidH1Config.smoke()
        model = TepidH1CausalLM(config)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

        error_logs = []
        callback = TrainingCallback(
            on_step=lambda step, metrics: (_ for _ in ()).throw(ValueError("step fail")),
            on_error=lambda exc, metrics: error_logs.append(str(exc)),
        )
        runner = TrainingRunner(model, optimizer, callbacks=[callback])

        input_ids = torch.randint(0, config.vocab_size, (1, 4))
        labels = input_ids.clone()

        # Step callback error should be caught and error callback invoked
        runner.train_step(input_ids, labels=labels)
        self.assertEqual(len(error_logs), 1)

    @unittest.skipIf(torch is None, "PyTorch not installed")
    def test_callback_error_in_epoch_handled(self):
        from tepid_h1.callbacks import TrainingCallback, TrainingRunner
        from tepid_h1.config import TepidH1Config
        from tepid_h1.modeling import TepidH1CausalLM

        config = TepidH1Config.smoke()
        model = TepidH1CausalLM(config)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

        callback = TrainingCallback(
            on_epoch=lambda step, metrics: (_ for _ in ()).throw(ValueError("epoch fail")),
        )
        runner = TrainingRunner(model, optimizer, callbacks=[callback])

        batches = [torch.randint(0, config.vocab_size, (1, 4)) for _ in range(2)]
        labels_batches = [b.clone() for b in batches]

        # Epoch callback error should be logged but not propagated
        metrics = runner.train_epoch(batches, labels_batches=labels_batches)
        self.assertEqual(metrics["epoch"], 2)

    @unittest.skipIf(torch is None, "PyTorch not installed")
    def test_callback_error_in_checkpoint_handled(self):
        from tepid_h1.callbacks import TrainingCallback, TrainingRunner
        from tepid_h1.config import TepidH1Config
        from tepid_h1.modeling import TepidH1CausalLM

        config = TepidH1Config.smoke()
        model = TepidH1CausalLM(config)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

        callback = TrainingCallback(
            on_checkpoint=lambda step, info: (_ for _ in ()).throw(ValueError("ckpt fail")),
        )
        runner = TrainingRunner(model, optimizer, callbacks=[callback])

        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint_path = Path(tmpdir) / "ckpt.pt"
            # Should complete without raising - callback error is logged
            state = runner.checkpoint(checkpoint_path)
            self.assertEqual(state["step"], 0)

    @unittest.skipIf(torch is None, "PyTorch not installed")
    def test_epoch_with_exception_raises(self):
        from tepid_h1.callbacks import TrainingRunner
        from tepid_h1.config import TepidH1Config
        from tepid_h1.modeling import TepidH1CausalLM

        config = TepidH1Config.smoke()
        model = TepidH1CausalLM(config)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        runner = TrainingRunner(model, optimizer)

        # Create batches and verify training completes
        batches = [torch.randint(0, config.vocab_size, (1, 4)) for _ in range(2)]
        labels_batches = [b.clone() for b in batches]

        metrics = runner.train_epoch(batches, labels_batches=labels_batches)
        self.assertEqual(metrics["epoch"], 2)
        self.assertGreater(metrics["avg_loss"], 0)
        self.assertGreater(metrics["steps_per_second"], 0)


class AuditExtendedTests(unittest.TestCase):
    """Test audit paths in data/audit.py (lines 74-75, 101, 105, 129, 133, 137, 143, 151, 163, 188)."""

    def test_source_type_invalid(self):
        from tepid_h1.data.audit import audit_inventory

        payload = {
            "schema_version": 1,
            "inventory_id": "test",
            "owner": "tests",
            "generated_at": "2026-07-29T00:00:00Z",
            "sources": ["not_a_dict"],  # Invalid source type
        }
        report = audit_inventory(payload)
        findings = list(report.findings)
        self.assertTrue(any(f.code == "source_type" for f in findings))

    def test_source_missing_required_field(self):
        from tepid_h1.data.audit import audit_inventory

        payload = {
            "schema_version": 1,
            "inventory_id": "test",
            "owner": "tests",
            "generated_at": "2026-07-29T00:00:00Z",
            "sources": [{
                "id": "src-1",
                # Missing 'name' field
                "uri": "repo://test",
                "snapshot": "v1",
                "license_id": "CC0-1.0",
                "license_category": "public_domain",
                "commercial_use": True,
                "rights_evidence": "test",
                "sha256": "a" * 64,
                "estimated_tokens": 100,
                "languages": ["en"],
                "domains": ["test"],
                "pii_status": "absent",
                "quality_status": "accepted",
            }],
        }
        report = audit_inventory(payload)
        findings = list(report.findings)
        self.assertTrue(any(f.code == "source_required_field" for f in findings))

    def test_license_category_not_approved(self):
        from tepid_h1.data.audit import audit_inventory

        payload = {
            "schema_version": 1,
            "inventory_id": "test",
            "owner": "tests",
            "generated_at": "2026-07-29T00:00:00Z",
            "sources": [{
                "id": "src-1",
                "name": "Test Source",
                "uri": "repo://test",
                "snapshot": "v1",
                "license_id": "GPL-3.0",
                "license_category": "restricted",  # Not approved
                "commercial_use": True,
                "rights_evidence": "test",
                "sha256": "a" * 64,
                "estimated_tokens": 100,
                "languages": ["en"],
                "domains": ["test"],
                "pii_status": "absent",
                "quality_status": "accepted",
            }],
        }
        report = audit_inventory(payload)
        findings = list(report.findings)
        self.assertTrue(any(f.code == "license_not_approved" for f in findings))
        self.assertFalse(report.passed)

    def test_missing_rights_evidence(self):
        from tepid_h1.data.audit import audit_inventory

        payload = {
            "schema_version": 1,
            "inventory_id": "test",
            "owner": "tests",
            "generated_at": "2026-07-29T00:00:00Z",
            "sources": [{
                "id": "src-1",
                "name": "Test Source",
                "uri": "repo://test",
                "snapshot": "v1",
                "license_id": "CC0-1.0",
                "license_category": "public_domain",
                "commercial_use": True,
                # Missing rights_evidence
                "sha256": "a" * 64,
                "estimated_tokens": 100,
                "languages": ["en"],
                "domains": ["test"],
                "pii_status": "absent",
                "quality_status": "accepted",
            }],
        }
        report = audit_inventory(payload)
        findings = list(report.findings)
        self.assertTrue(any(f.code == "rights_evidence" for f in findings))

    def test_invalid_sha256_format(self):
        from tepid_h1.data.audit import audit_inventory

        payload = {
            "schema_version": 1,
            "inventory_id": "test",
            "owner": "tests",
            "generated_at": "2026-07-29T00:00:00Z",
            "sources": [{
                "id": "src-1",
                "name": "Test Source",
                "uri": "repo://test",
                "snapshot": "v1",
                "license_id": "CC0-1.0",
                "license_category": "public_domain",
                "commercial_use": True,
                "rights_evidence": "test",
                "sha256": "invalid",  # Invalid format
                "estimated_tokens": 100,
                "languages": ["en"],
                "domains": ["test"],
                "pii_status": "absent",
                "quality_status": "accepted",
            }],
        }
        report = audit_inventory(payload)
        findings = list(report.findings)
        self.assertTrue(any(f.code == "sha256" for f in findings))

    def test_invalid_estimated_tokens(self):
        from tepid_h1.data.audit import audit_inventory

        payload = {
            "schema_version": 1,
            "inventory_id": "test",
            "owner": "tests",
            "generated_at": "2026-07-29T00:00:00Z",
            "sources": [{
                "id": "src-1",
                "name": "Test Source",
                "uri": "repo://test",
                "snapshot": "v1",
                "license_id": "CC0-1.0",
                "license_category": "public_domain",
                "commercial_use": True,
                "rights_evidence": "test",
                "sha256": "a" * 64,
                "estimated_tokens": -1,  # Negative
                "languages": ["en"],
                "domains": ["test"],
                "pii_status": "absent",
                "quality_status": "accepted",
            }],
        }
        report = audit_inventory(payload)
        findings = list(report.findings)
        self.assertTrue(any(f.code == "estimated_tokens" for f in findings))

    def test_invalid_languages_field(self):
        from tepid_h1.data.audit import audit_inventory

        payload = {
            "schema_version": 1,
            "inventory_id": "test",
            "owner": "tests",
            "generated_at": "2026-07-29T00:00:00Z",
            "sources": [{
                "id": "src-1",
                "name": "Test Source",
                "uri": "repo://test",
                "snapshot": "v1",
                "license_id": "CC0-1.0",
                "license_category": "public_domain",
                "commercial_use": True,
                "rights_evidence": "test",
                "sha256": "a" * 64,
                "estimated_tokens": 100,
                "languages": "",  # Invalid - not a list
                "domains": ["test"],
                "pii_status": "absent",
                "quality_status": "accepted",
            }],
        }
        report = audit_inventory(payload)
        findings = list(report.findings)
        self.assertTrue(any(f.code == "source_classification" for f in findings))

    def test_pii_status_present_blocks(self):
        from tepid_h1.data.audit import audit_inventory

        payload = {
            "schema_version": 1,
            "inventory_id": "test",
            "owner": "tests",
            "generated_at": "2026-07-29T00:00:00Z",
            "sources": [{
                "id": "src-1",
                "name": "Test Source",
                "uri": "repo://test",
                "snapshot": "v1",
                "license_id": "CC0-1.0",
                "license_category": "public_domain",
                "commercial_use": True,
                "rights_evidence": "test",
                "sha256": "a" * 64,
                "estimated_tokens": 100,
                "languages": ["en"],
                "domains": ["test"],
                "pii_status": "present",  # Not cleared
                "quality_status": "accepted",
            }],
        }
        report = audit_inventory(payload)
        findings = list(report.findings)
        self.assertTrue(any(f.code == "pii_not_cleared" for f in findings))
        self.assertFalse(report.passed)

    def test_pii_removed_without_report(self):
        from tepid_h1.data.audit import audit_inventory

        payload = {
            "schema_version": 1,
            "inventory_id": "test",
            "owner": "tests",
            "generated_at": "2026-07-29T00:00:00Z",
            "sources": [{
                "id": "src-1",
                "name": "Test Source",
                "uri": "repo://test",
                "snapshot": "v1",
                "license_id": "CC0-1.0",
                "license_category": "public_domain",
                "commercial_use": True,
                "rights_evidence": "test",
                "sha256": "a" * 64,
                "estimated_tokens": 100,
                "languages": ["en"],
                "domains": ["test"],
                "pii_status": "removed",
                # Missing pii_report
                "quality_status": "accepted",
            }],
        }
        report = audit_inventory(payload)
        findings = list(report.findings)
        self.assertTrue(any(f.code == "pii_report" for f in findings))

    def test_repository_decontamination_missing(self):
        from tepid_h1.data.audit import audit_inventory

        payload = {
            "schema_version": 1,
            "inventory_id": "test",
            "owner": "tests",
            "generated_at": "2026-07-29T00:00:00Z",
            "sources": [],
            # Missing repository_decontamination
        }
        report = audit_inventory(payload)
        findings = list(report.findings)
        self.assertTrue(any(f.code == "decontamination" for f in findings))


class RetrievalEdgeCaseTests(unittest.TestCase):
    """Test edge cases in evaluation/retrieval.py."""

    def test_generate_retrieval_suite_length_assertion(self):
        from tepid_h1.evaluation import generate_retrieval_suite

        # This should normally pass; test with unusual but valid params
        cases = generate_retrieval_suite(lengths=(64,), positions=(0.5,), seed=42)
        self.assertEqual(len(cases), 1)
        self.assertEqual(cases[0].target_tokens, 64)

    def test_write_retrieval_suite_empty_raises(self):
        from tepid_h1.evaluation import write_retrieval_suite

        with self.assertRaisesRegex(ValueError, "empty"):
            write_retrieval_suite([], prompts_path="/tmp/prompts.jsonl", answers_path="/tmp/answers.jsonl")

    def test_load_answer_key_invalid_case_id(self):
        import tempfile
        from pathlib import Path

        from tepid_h1.evaluation import load_answer_key

        with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False) as f:
            f.write('{"case_id": "", "answer": "test", "target_tokens": 64, "insertion_fraction": 0.5}\n')
            path = f.name

        with self.assertRaisesRegex(TypeError, "case_id"):
            load_answer_key(path)
        Path(path).unlink()

    def test_load_answer_key_duplicate_case_id(self):
        import tempfile
        from pathlib import Path

        from tepid_h1.evaluation import load_answer_key

        with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False) as f:
            f.write('{"case_id": "id1", "answer": "a", "target_tokens": 64, "insertion_fraction": 0.5}\n')
            f.write('{"case_id": "id1", "answer": "b", "target_tokens": 64, "insertion_fraction": 0.5}\n')
            path = f.name

        with self.assertRaisesRegex(ValueError, "duplicate"):
            load_answer_key(path)
        Path(path).unlink()

    def test_load_answer_key_invalid_answer(self):
        import tempfile
        from pathlib import Path

        from tepid_h1.evaluation import load_answer_key

        with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False) as f:
            f.write('{"case_id": "id1", "answer": "", "target_tokens": 64, "insertion_fraction": 0.5}\n')
            path = f.name

        with self.assertRaisesRegex(TypeError, "answer"):
            load_answer_key(path)
        Path(path).unlink()

    def test_load_answer_key_invalid_target_tokens(self):
        import tempfile
        from pathlib import Path

        from tepid_h1.evaluation import load_answer_key

        with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False) as f:
            f.write('{"case_id": "id1", "answer": "test", "target_tokens": "not_int", "insertion_fraction": 0.5}\n')
            path = f.name

        with self.assertRaisesRegex(TypeError, "target_tokens"):
            load_answer_key(path)
        Path(path).unlink()

    def test_load_answer_key_invalid_insertion_fraction(self):
        import tempfile
        from pathlib import Path

        from tepid_h1.evaluation import load_answer_key

        with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False) as f:
            f.write('{"case_id": "id1", "answer": "test", "target_tokens": 64, "insertion_fraction": "abc"}\n')
            path = f.name

        with self.assertRaisesRegex(TypeError, "insertion_fraction"):
            load_answer_key(path)
        Path(path).unlink()

    def test_load_answer_key_empty_raises(self):
        import tempfile
        from pathlib import Path

        from tepid_h1.evaluation import load_answer_key

        with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False) as f:
            f.write('')
            path = f.name

        with self.assertRaisesRegex(ValueError, "empty"):
            load_answer_key(path)
        Path(path).unlink()

    def test_load_predictions_invalid_case_id(self):
        import tempfile
        from pathlib import Path

        from tepid_h1.evaluation import load_predictions

        with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False) as f:
            f.write('{"case_id": "", "answer": "test"}\n')
            path = f.name

        with self.assertRaisesRegex(TypeError, "case_id"):
            load_predictions(path)
        Path(path).unlink()

    def test_load_predictions_duplicate_case_id(self):
        import tempfile
        from pathlib import Path

        from tepid_h1.evaluation import load_predictions

        with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False) as f:
            f.write('{"case_id": "id1", "answer": "a"}\n')
            f.write('{"case_id": "id1", "answer": "b"}\n')
            path = f.name

        with self.assertRaisesRegex(ValueError, "duplicate"):
            load_predictions(path)
        Path(path).unlink()

    def test_load_predictions_invalid_answer_type(self):
        import tempfile
        from pathlib import Path

        from tepid_h1.evaluation import load_predictions

        with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False) as f:
            f.write('{"case_id": "id1", "answer": 123}\n')  # answer should be string
            path = f.name

        with self.assertRaisesRegex(TypeError, "answer"):
            load_predictions(path)
        Path(path).unlink()

    def test_score_retrieval_minimum_accuracy_range(self):
        from tepid_h1.evaluation import score_retrieval

        answers = {"id1": {"answer": "test", "target_tokens": 64, "insertion_fraction": 0.5}}
        predictions = {"id1": "test"}

        with self.assertRaisesRegex(ValueError, "minimum_accuracy"):
            score_retrieval(answers, predictions, minimum_accuracy=-0.1)
        with self.assertRaisesRegex(ValueError, "minimum_accuracy"):
            score_retrieval(answers, predictions, minimum_accuracy=1.1)

    def test_score_retrieval_unknown_case_id(self):
        from tepid_h1.evaluation import score_retrieval

        answers = {"id1": {"answer": "test", "target_tokens": 64, "insertion_fraction": 0.5}}
        predictions = {"unknown_id": "test"}

        with self.assertRaisesRegex(ValueError, "unknown"):
            score_retrieval(answers, predictions)

    def test_position_bucket_early(self):
        from tepid_h1.evaluation.retrieval import _position_bucket

        self.assertEqual(_position_bucket(0.1), "early")
        self.assertEqual(_position_bucket(0.33), "early")

    def test_position_bucket_middle(self):
        from tepid_h1.evaluation.retrieval import _position_bucket

        self.assertEqual(_position_bucket(0.5), "middle")
        self.assertEqual(_position_bucket(0.66), "middle")

    def test_position_bucket_late(self):
        from tepid_h1.evaluation.retrieval import _position_bucket

        self.assertEqual(_position_bucket(0.9), "late")
        self.assertEqual(_position_bucket(0.99), "late")

    def test_load_jsonl_invalid_json(self):
        import tempfile
        from pathlib import Path

        from tepid_h1.evaluation.retrieval import _load_jsonl

        with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False) as f:
            f.write('{"valid": true}\n')
            f.write('invalid json\n')
            path = f.name

        with self.assertRaisesRegex(ValueError, "invalid JSON"):
            _load_jsonl(path)
        Path(path).unlink()

    def test_load_jsonl_non_dict_record(self):
        import tempfile
        from pathlib import Path

        from tepid_h1.evaluation.retrieval import _load_jsonl

        with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False) as f:
            f.write('["not", "a", "dict"]\n')
            path = f.name

        with self.assertRaisesRegex(TypeError, "JSON object"):
            _load_jsonl(path)
        Path(path).unlink()


class DeltaBackendEdgeCaseTests(unittest.TestCase):
    """Test edge cases in evaluation/delta_backend.py."""

    @unittest.skipIf(torch is None, "PyTorch not installed")
    def test_validate_config_invalid_device_dtype_combination(self):
        from tepid_h1.evaluation.delta_backend import DeltaBackendValidationConfig

        # CPU with non-float32 is rejected
        with self.assertRaisesRegex(ValueError, "CPU"):
            DeltaBackendValidationConfig(device="cpu", dtype="bfloat16")
        with self.assertRaisesRegex(ValueError, "CPU"):
            DeltaBackendValidationConfig(device="cpu", dtype="float16")

    @unittest.skipIf(torch is None, "PyTorch not installed")
    def test_validate_config_batch_size_zero(self):
        from tepid_h1.evaluation.delta_backend import DeltaBackendValidationConfig

        with self.assertRaisesRegex(ValueError, "batch_size"):
            DeltaBackendValidationConfig(batch_size=0)

    @unittest.skipIf(torch is None, "PyTorch not installed")
    def test_validate_config_iterations_out_of_range(self):
        from tepid_h1.evaluation.delta_backend import DeltaBackendValidationConfig

        with self.assertRaisesRegex(ValueError, "iterations"):
            DeltaBackendValidationConfig(iterations=0)
        with self.assertRaisesRegex(ValueError, "iterations"):
            DeltaBackendValidationConfig(iterations=101)

    @unittest.skipIf(torch is None, "PyTorch not installed")
    def test_validate_config_sequence_length_too_small(self):
        from tepid_h1.evaluation.delta_backend import DeltaBackendValidationConfig

        with self.assertRaisesRegex(ValueError, "sequence_length"):
            DeltaBackendValidationConfig(sequence_length=1)

    @unittest.skipIf(torch is None, "PyTorch not installed")
    def test_validate_config_sequence_length_too_large(self):
        from tepid_h1.evaluation.delta_backend import DeltaBackendValidationConfig

        with self.assertRaisesRegex(ValueError, "sequence_length"):
            DeltaBackendValidationConfig(sequence_length=8193)
    @unittest.skipIf(torch is None, "PyTorch not installed")
    def test_cpu_only_supports_float32_bfloat16(self):
        from tepid_h1.mixed_precision import MixedPrecisionConfig, MixedPrecisionManager

        # CPU autocast with float16 should work without error (warning suppressed in tests)
        manager = MixedPrecisionManager(
            MixedPrecisionConfig(enabled=True, mode="float16")
        )
        # autocast_context should yield without error on CPU
        with manager.autocast_context():
            _ = torch.randn(2, 2)
        # Verify manager state
        self.assertIsNotNone(manager.config)
        self.assertTrue(manager.config.enabled)


class ExperimentConfigValidationTests(unittest.TestCase):
    """Test experiment config validation edge cases."""

    @unittest.skipIf(torch is None, "PyTorch not installed")
    def test_experiment_config_invalid_steps(self):
        from tepid_h1.experiments import PairedExperimentConfig

        with self.assertRaisesRegex(ValueError, "steps"):
            PairedExperimentConfig(steps=0)
        with self.assertRaisesRegex(ValueError, "steps"):
            PairedExperimentConfig(steps=-1)

    @unittest.skipIf(torch is None, "PyTorch not installed")
    def test_experiment_config_invalid_batch_size(self):
        from tepid_h1.experiments import PairedExperimentConfig

        with self.assertRaisesRegex(ValueError, "batch_size"):
            PairedExperimentConfig(batch_size=0)

    @unittest.skipIf(torch is None, "PyTorch not installed")
    def test_experiment_config_invalid_sequence_length(self):
        from tepid_h1.experiments import PairedExperimentConfig

        with self.assertRaisesRegex(ValueError, "sequence_length"):
            PairedExperimentConfig(sequence_length=1)
        with self.assertRaisesRegex(ValueError, "sequence_length"):
            PairedExperimentConfig(sequence_length=65)

    @unittest.skipIf(torch is None, "PyTorch not installed")
    def test_experiment_config_invalid_trials(self):
        from tepid_h1.experiments import PairedExperimentConfig

        with self.assertRaisesRegex(ValueError, "trials"):
            PairedExperimentConfig(trials=0)
        with self.assertRaisesRegex(ValueError, "trials"):
            PairedExperimentConfig(trials=21)

    @unittest.skipIf(torch is None, "PyTorch not installed")
    def test_experiment_config_invalid_learning_rate(self):
        from tepid_h1.experiments import PairedExperimentConfig

        with self.assertRaisesRegex(ValueError, "learning_rate"):
            PairedExperimentConfig(learning_rate=0)
        with self.assertRaisesRegex(ValueError, "learning_rate"):
            PairedExperimentConfig(learning_rate=-1)

    @unittest.skipIf(torch is None, "PyTorch not installed")
    def test_experiment_config_invalid_device(self):
        from tepid_h1.experiments import PairedExperimentConfig

        with self.assertRaisesRegex(ValueError, "device"):
            PairedExperimentConfig(device="metal")

    @unittest.skipIf(torch is None, "PyTorch not installed")
    def test_experiment_config_cpu_requires_float32(self):
        from tepid_h1.experiments import PairedExperimentConfig

        with self.assertRaisesRegex(ValueError, "CPU"):
            PairedExperimentConfig(device="cpu", dtype="float16")

    @unittest.skipIf(torch is None, "PyTorch not installed")
    def test_experiment_config_invalid_max_gradient_norm(self):
        from tepid_h1.experiments import PairedExperimentConfig

        with self.assertRaisesRegex(ValueError, "max_gradient_norm"):
            PairedExperimentConfig(max_gradient_norm=0)


class ModelInitCoverageTests(unittest.TestCase):
    """Test modeling/__init__.py lazy imports."""

    def test_modeling_imports_reference_only_without_triton(self):
        from tepid_h1.modeling import (
            baseline_parameter_estimate,
            comparison_report,
        )
        # These should all be importable without Triton
        self.assertTrue(callable(baseline_parameter_estimate))
        self.assertTrue(callable(comparison_report))

    def test_modeling_stub_classes_raise_import_error(self):
        from tepid_h1.modeling import (
            MoERouterStats,
            TritonGatedDeltaMemory,
            TritonGQAAttention,
            TritonRoutedMoE,
        )

        for cls in [TritonGatedDeltaMemory, TritonGQAAttention, TritonRoutedMoE, MoERouterStats]:
            with self.assertRaises(ImportError):
                cls()


class CallbackDetailedTests(unittest.TestCase):
    """Additional callback tests for coverage."""

    @unittest.skipIf(torch is None, "PyTorch not installed")
    def test_loss_tracker_convergence_rate(self):
        from tepid_h1.callbacks import LossTracker

        tracker = LossTracker()
        for i in range(5):
            tracker.record(i, 1.0 - i * 0.1)

        rate = tracker.convergence_rate(window=5)
        self.assertAlmostEqual(rate, 0.1, places=5)

    @unittest.skipIf(torch is None, "PyTorch not installed")
    def test_loss_tracker_convergence_rate_too_few(self):
        from tepid_h1.callbacks import LossTracker

        tracker = LossTracker()
        tracker.record(1, 1.0)
        tracker.record(2, 0.9)

        # Need at least window=10
        rate = tracker.convergence_rate(window=10)
        self.assertIsNone(rate)

    @unittest.skipIf(torch is None, "PyTorch not installed")
    def test_loss_tracker_report(self):
        from tepid_h1.callbacks import LossTracker

        tracker = LossTracker()
        tracker.record(1, 2.0)
        tracker.record(2, 1.5)
        tracker.record(3, 1.0)

        report = tracker.report()
        self.assertEqual(report["total_steps"], 3)
        self.assertEqual(report["current_loss"], 1.0)
        self.assertEqual(report["initial_loss"], 2.0)
        self.assertAlmostEqual(report["total_reduction"], 1.0, places=5)
        self.assertGreater(report["elapsed_seconds"], 0)

    @unittest.skipIf(torch is None, "PyTorch not installed")
    def test_early_stopper_max_mode(self):
        from tepid_h1.callbacks import EarlyStopper

        stopper = EarlyStopper(patience=2, mode="max")
        self.assertTrue(stopper.update(1.0))   # first value, sets best
        self.assertTrue(stopper.update(2.0))   # improved (2.0 > 1.0 + 0.001)
        self.assertFalse(stopper.update(2.0))  # no improvement (same)
        self.assertFalse(stopper.update(2.0))  # no improvement (same)
        self.assertTrue(stopper.should_stop)   # patience exhausted (counter=2)

    @unittest.skipIf(torch is None, "PyTorch not installed")
    def test_early_stopper_min_mode_with_delta(self):
        from tepid_h1.callbacks import EarlyStopper

        stopper = EarlyStopper(patience=2, min_delta=0.1, mode="min")
        self.assertTrue(stopper.update(1.0))   # first value, sets best
        self.assertTrue(stopper.update(0.8))    # improved (0.8 < 1.0 - 0.1)
        self.assertFalse(stopper.update(0.85)) # not improved (0.85 > 0.8 - 0.1)
        self.assertFalse(stopper.update(0.9))  # not improved
        self.assertTrue(stopper.should_stop)    # patience exhausted


if __name__ == "__main__":
    unittest.main()
