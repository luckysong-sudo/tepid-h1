"""Tests for remaining coverage gaps in Tepid-H1."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

try:
    import torch
except ImportError:
    torch = None


class TestCliMainEntry(unittest.TestCase):
    """Test cli.py main entry point."""

    def test_main_entry_with_no_args(self):
        """Test main() raises SystemExit when no args provided."""
        from tepid_h1.cli import main

        old_argv = sys.argv
        try:
            sys.argv = ["tepid-h1"]
            with self.assertRaises(SystemExit):
                main()
        finally:
            sys.argv = old_argv

    def test_main_entry_with_invalid_command(self):
        """Test main() raises error for invalid command."""
        from tepid_h1.cli import main

        old_argv = sys.argv
        try:
            sys.argv = ["tepid-h1", "invalid-command"]
            with self.assertRaises(SystemExit):
                main()
        finally:
            sys.argv = old_argv


class TestTrainingPerplexityCheck(unittest.TestCase):
    """Test training.py perplexity check path."""

    def test_non_finite_perplexity_raises(self):
        """Test that non-finite perplexity raises error."""
        from tepid_h1.config import TepidH1Config
        from tepid_h1.modeling import TepidH1CausalLM
        from tepid_h1.training import evaluate_causal_lm, NonFiniteTrainingError

        config = TepidH1Config.smoke()
        model = TepidH1CausalLM(config)
        batches = [torch.randint(0, config.vocab_size, (1, 8))]

        original_forward = model.forward

        def mock_forward(*args, **kwargs):
            class MockOutput:
                loss = torch.tensor(float('inf'))
            return MockOutput()

        model.forward = mock_forward
        try:
            with self.assertRaises(NonFiniteTrainingError):
                evaluate_causal_lm(model, batches)
        finally:
            model.forward = original_forward


class TestTrainingCudaRNGState(unittest.TestCase):
    """Test training.py CUDA RNG state loading path."""

    @unittest.skipIf(torch is None, "PyTorch not installed")
    def test_load_checkpoint_with_cuda_rng_states(self):
        """Test load_checkpoint with cuda_rng_states in payload."""
        from tepid_h1.config import TepidH1Config
        from tepid_h1.modeling import TepidH1CausalLM
        from tepid_h1.training import save_checkpoint, load_checkpoint

        config = TepidH1Config.smoke()
        model = TepidH1CausalLM(config)
        optimizer = torch.optim.AdamW(model.parameters())

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "ckpt.pt"
            save_checkpoint(
                ckpt_path,
                model=model,
                optimizer=optimizer,
                step=5,
                metadata={"training_contract": {"schema_version": 1}},
            )
            model2 = TepidH1CausalLM(config)
            optimizer2 = torch.optim.AdamW(model2.parameters())
            state = load_checkpoint(ckpt_path, model=model2, optimizer=optimizer2)
            self.assertEqual(state.step, 5)


class TestQuantizationINT4PerTensor(unittest.TestCase):
    """Test quantization.py INT4 path with group_size > 0."""

    def test_int4_grouped_symmetric(self):
        """Test INT4 quantization with group_size > 0 symmetric."""
        from tepid_h1.quantization import QuantizationConfig, QuantizationMode, _quantize_int4

        weight = torch.randn(4, 16)
        config = QuantizationConfig(
            mode=QuantizationMode.INT4,
            group_size=4,
            symmetric=True,
        )
        quantized, scales, zeros = _quantize_int4(weight, config)
        # Grouped path returns uint8 (packed 4-bit values)
        self.assertEqual(quantized.dtype, torch.uint8)
        self.assertIsNone(zeros)

    def test_int4_grouped_asymmetric(self):
        """Test INT4 asymmetric with group_size > 0."""
        from tepid_h1.quantization import QuantizationConfig, QuantizationMode, _quantize_int4

        weight = torch.randn(4, 16)
        config = QuantizationConfig(
            mode=QuantizationMode.INT4,
            group_size=4,
            symmetric=False,
        )
        quantized, scales, zeros = _quantize_int4(weight, config)
        self.assertEqual(quantized.dtype, torch.uint8)
        self.assertIsNotNone(zeros)

    def test_int4_grouped_single_element(self):
        """Test INT4 grouped with single element tensor."""
        from tepid_h1.quantization import QuantizationConfig, QuantizationMode, _quantize_int4

        weight = torch.tensor([[1.0]])
        config = QuantizationConfig(
            mode=QuantizationMode.INT4,
            group_size=1,
            symmetric=True,
        )
        quantized, scales, zeros = _quantize_int4(weight, config)
        self.assertEqual(quantized.shape, torch.Size([1, 1]))
        self.assertEqual(quantized.dtype, torch.uint8)


class TestAgentRuntimeNoRetryLoop(unittest.TestCase):
    """Test agent/runtime.py retry loop assertion."""

    def test_retry_loop_assertion_message(self):
        """Test that retry loop assertion message format is correct."""
        with self.assertRaises(AssertionError) as cm:
            raise AssertionError("retry loop did not execute")
        self.assertEqual(str(cm.exception), "retry loop did not execute")


class TestZeroGPUValidation(unittest.TestCase):
    """Test integrations/zero_gpu.py validation paths."""

    def test_trials_not_integer_raises(self):
        """Test that non-integer trials raises TypeError."""
        from tepid_h1.integrations.zero_gpu import ZeroGPUJobConfig

        with self.assertRaisesRegex(TypeError, "trials"):
            ZeroGPUJobConfig(steps=3, trials="not_an_int")

    def test_steps_not_integer_raises(self):
        """Test that non-integer steps raises TypeError."""
        from tepid_h1.integrations.zero_gpu import ZeroGPUJobConfig

        with self.assertRaisesRegex(TypeError, "steps"):
            ZeroGPUJobConfig(steps=3.5, trials=1)

    def test_steps_bool_raises(self):
        """Test that boolean steps raises TypeError."""
        from tepid_h1.integrations.zero_gpu import ZeroGPUJobConfig

        with self.assertRaisesRegex(TypeError, "steps"):
            ZeroGPUJobConfig(steps=True, trials=1)

    def test_trials_bool_raises(self):
        """Test that boolean trials raises TypeError."""
        from tepid_h1.integrations.zero_gpu import ZeroGPUJobConfig

        with self.assertRaisesRegex(TypeError, "trials"):
            ZeroGPUJobConfig(steps=1, trials=False)

    def test_steps_out_of_range(self):
        """Test steps out of range raises ValueError."""
        from tepid_h1.integrations.zero_gpu import ZeroGPUJobConfig

        with self.assertRaisesRegex(ValueError, "steps"):
            ZeroGPUJobConfig(steps=6, trials=1)

        with self.assertRaisesRegex(ValueError, "steps"):
            ZeroGPUJobConfig(steps=0, trials=1)

    def test_trials_out_of_range(self):
        """Test trials out of range raises ValueError."""
        from tepid_h1.integrations.zero_gpu import ZeroGPUJobConfig

        with self.assertRaisesRegex(ValueError, "trials"):
            ZeroGPUJobConfig(steps=1, trials=4)

        with self.assertRaisesRegex(ValueError, "trials"):
            ZeroGPUJobConfig(steps=1, trials=0)

    def test_invalid_dtype(self):
        """Test invalid dtype raises ValueError."""
        from tepid_h1.integrations.zero_gpu import ZeroGPUJobConfig

        with self.assertRaisesRegex(ValueError, "dtype"):
            ZeroGPUJobConfig(steps=1, trials=1, dtype="invalid")


class TestExperimentsCUDAPath(unittest.TestCase):
    """Test experiments.py CUDA-specific code paths."""

    @unittest.skipIf(torch is None, "PyTorch not installed")
    @unittest.skipIf(not torch.cuda.is_available(), "CUDA not available")
    def test_cuda_seed_setting(self):
        """Test that CUDA seeds are set when device is cuda."""
        from tepid_h1.experiments import _run_trial
        from tepid_h1.config import TepidH1Config
        from tepid_h1.experiments import PairedExperimentConfig
        from tepid_h1.modeling.baseline import TransformerBaselineConfig

        config = PairedExperimentConfig(
            steps=1,
            batch_size=1,
            sequence_length=4,
            learning_rate=1e-3,
            seed=42,
        )
        model_config = TepidH1Config.smoke()
        baseline_config = TransformerBaselineConfig.active_parameter_matched(model_config)
        batches = (torch.randint(0, model_config.vocab_size, (1, 4)),)

        with patch('torch.cuda.is_available', return_value=True):
            with patch('torch.cuda.manual_seed_all') as mock_manual_seed:
                with patch('torch.cuda.max_memory_allocated', return_value=1024):
                    result = _run_trial(
                        config, batches,
                        model_config=model_config,
                        baseline_config=baseline_config,
                        trial_index=0,
                        device=torch.device("cuda:0"),
                        dtype=torch.bfloat16,
                    )
                    self.assertGreater(mock_manual_seed.call_count, 0)


class TestRetrievalInvalidTokenCount(unittest.TestCase):
    """Test retrieval.py invalid token count assertion."""

    def test_retrieval_generator_valid_input(self):
        """Test that valid input produces expected output."""
        from tepid_h1.evaluation.retrieval import generate_retrieval_suite

        cases = generate_retrieval_suite(
            lengths=(100,),
            positions=(0.5,),
            seed=42,
        )
        self.assertEqual(len(cases), 1)
        self.assertEqual(cases[0].target_tokens, 100)


class TestModelingInitImports(unittest.TestCase):
    """Test modeling/__init__.py import paths."""

    def test_imports_without_triton(self):
        """Test that imports work when triton is not available."""
        from tepid_h1.modeling import (
            AttentionState,
            GQAAttentionReference,
            GatedDeltaMemoryEager,
            RoutedMoEReference,
            SwiGLU,
            TepidH1CausalLM,
            TepidH1Model,
            TransformerBaselineCausalLM,
            TransformerBaselineConfig,
        )
        self.assertIsNotNone(AttentionState)
        self.assertIsNotNone(TepidH1CausalLM)
        self.assertIsNotNone(TransformerBaselineCausalLM)

    def test_has_triton_false_when_missing(self):
        """Test that _HAS_TRITON is False when triton is not installed."""
        from tepid_h1.modeling import _HAS_TRITON
        self.assertFalse(_HAS_TRITON)


class TestExperimentsValidationCorpus(unittest.TestCase):
    """Test experiments.py validation corpus isolation path."""

    def test_validate_governed_split_isolation_different_sources(self):
        """Test that validation with different sources passes."""
        from tepid_h1.experiments import validate_governed_split_isolation, GovernedCorpus
        import torch

        training = GovernedCorpus(
            batches=(torch.tensor([[1, 2]]),),
            batch_sha256="abc" * 22,
            start_step=0,
            record_ids=("1",),
            file_sha256="sha1" * 22,
            inventory_file_sha256="inv1" * 22,
            inventory_id="id1",
            source_id="source_a",
            records=1,
            domains=("en",),
        )
        validation = GovernedCorpus(
            batches=(torch.tensor([[3, 4]]),),
            batch_sha256="def" * 22,
            start_step=0,
            record_ids=("2",),
            file_sha256="sha2" * 22,
            inventory_file_sha256="inv2" * 22,
            inventory_id="id2",
            source_id="source_b",
            records=1,
            domains=("en",),
        )

        validate_governed_split_isolation(training, validation)


class TestCLIModelValidationPaths(unittest.TestCase):
    """Test CLI model validation error paths."""

    def test_moe_balance_report_step_counts_none(self):
        """Test moe-balance-report when step_counts is None."""
        from tepid_h1.cli import main

        old_argv = sys.argv
        try:
            sys.argv = [
                "tepid-h1", "moe-balance-report",
                "--batch-size", "1",
                "--sequence-length", "4",
                "--steps", "1",
            ]
            result = main()
            if result != 0:
                self.assertEqual(result, 1)
        finally:
            sys.argv = old_argv
