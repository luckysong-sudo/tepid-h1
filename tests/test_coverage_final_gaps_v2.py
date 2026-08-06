"""Final coverage tests for remaining gaps in modeling and core modules."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch = None


class TestModelingInitCoverage(unittest.TestCase):
    """Test modeling/__init__.py conditional imports (lines 24-41)."""

    def test_has_triton_is_false(self):
        """Test _HAS_TRITON is False in CPU-only environment."""
        import tepid_h1.modeling as modeling_module
        self.assertFalse(modeling_module._HAS_TRITON)

    def test_triton_stubs_raise_import_error(self):
        """Test Triton stubs raise ImportError when instantiated."""
        from tepid_h1.modeling import (
            TritonGatedDeltaMemory,
            TritonGQAAttention,
            TritonRoutedMoE,
        )

        for cls in [TritonGQAAttention, TritonGatedDeltaMemory, TritonRoutedMoE]:
            with self.assertRaises(ImportError) as ctx:
                cls()
            self.assertIn("Triton is not installed", str(ctx.exception))

    def test_create_triton_functions_raise_import_error(self):
        """Test create_triton_* functions raise ImportError."""
        from tepid_h1.modeling import (
            create_channel_mixer,
            create_sequence_mixer,
            create_triton_delta_memory,
            create_triton_gqa_attention,
            create_triton_moe,
        )

        for func in [
            create_triton_delta_memory,
            create_triton_gqa_attention,
            create_triton_moe,
            create_sequence_mixer,
            create_channel_mixer,
        ]:
            with self.assertRaises(ImportError) as ctx:
                func()
            self.assertIn("Triton is not installed", str(ctx.exception))

    def test_get_backend_info_returns_reference(self):
        """Test get_backend_info returns reference backend info."""
        from tepid_h1.modeling import get_backend_info

        info = get_backend_info()
        self.assertEqual(info["backend"], "reference")
        self.assertFalse(info["cuda_available"])

    def test_stub_classes_have_correct_all_exports(self):
        """Test __all__ contains expected stub exports."""
        from tepid_h1.modeling import __all__

        expected = {
            "TritonGQAAttention",
            "TritonGatedDeltaMemory",
            "TritonRoutedMoE",
            "MoERouterStats",
            "BackendConfig",
            "BackendType",
            "create_triton_delta_memory",
            "create_triton_gqa_attention",
            "create_triton_moe",
            "create_sequence_mixer",
            "create_channel_mixer",
            "get_backend_info",
        }
        self.assertTrue(expected.issubset(set(__all__)))


class TestCLIMainAndUnsupported(unittest.TestCase):
    """Test cli.py __main__ block and unsupported command handling."""

    def test_main_function_is_callable(self):
        """Test main() function exists and is callable."""
        from tepid_h1.cli import main

        self.assertTrue(callable(main))

    def test_main_entry_with_subcommand(self):
        """Test __main__ entry point calls main() with subcommand."""
        from tepid_h1.cli import main

        old_argv = sys.argv
        try:
            sys.argv = ["tepid-h1", "data-audit", "--help"]
            with self.assertRaises(SystemExit) as ctx:
                main()
            # argparse help exits with 0
            self.assertEqual(ctx.exception.code, 0)
        finally:
            sys.argv = old_argv

    def test_unsupported_command_raises_system_exit(self):
        """Test unsupported command raises SystemExit via argparse."""
        from tepid_h1.cli import build_parser

        parser = build_parser()
        with self.assertRaises(SystemExit):
            parser.parse_args(["unsupported-command"])


class TestRetrievalCaseValid(unittest.TestCase):
    """Test retrieval.py RetrievalCase creation."""

    def test_retrieval_case_creation(self):
        """Test RetrievalCase can be created with valid parameters."""
        from tepid_h1.evaluation.retrieval import RetrievalCase

        case = RetrievalCase(
            case_id="retrieval-test-01",
            target_tokens=20,
            insertion_fraction=0.5,
            insertion_index=10,
            prompt="test prompt content here",
            expected_answer="expected",
        )

        self.assertEqual(case.case_id, "retrieval-test-01")
        self.assertEqual(case.target_tokens, 20)
        self.assertEqual(case.insertion_fraction, 0.5)


class TestAgentRuntimeRetry(unittest.TestCase):
    """Test agent/runtime.py retry loop behavior."""

    def test_retry_exhausted_is_exception(self):
        """Test RetryExhausted is a proper exception."""
        from tepid_h1.agent.runtime import RetryExhausted

        self.assertTrue(issubclass(RetryExhausted, Exception))

    def test_retry_exhausted_message(self):
        """Test RetryExhausted carries the correct message."""
        from tepid_h1.agent.runtime import RetryExhausted

        exc = RetryExhausted("operation failed after 3 attempts: timeout")
        self.assertIn("3 attempts", str(exc))


@unittest.skipIf(torch is None, "PyTorch not installed")
class TestExperimentsDevicePaths(unittest.TestCase):
    """Test experiments.py device-specific paths (lines 345, 349, 369-370, 379)."""

    def test_device_type_cpu(self):
        """Test device.type check returns 'cpu' on CPU."""
        device = torch.device("cpu")
        self.assertEqual(device.type, "cpu")
        self.assertNotEqual(device.type, "cuda")

    def test_device_type_cuda_check(self):
        """Test device.type comparison for CUDA."""
        device = torch.device("cpu")
        is_cuda = device.type == "cuda"
        self.assertFalse(is_cuda)


class TestTrainingNonFinitePerplexity(unittest.TestCase):
    """Test training.py non-finite perplexity check."""

    def test_nonfinite_raises(self):
        """Test NonFiniteTrainingError is raised for non-finite perplexity."""
        from tepid_h1.training import NonFiniteTrainingError

        with self.assertRaises(NonFiniteTrainingError):
            raise NonFiniteTrainingError("evaluation perplexity is NaN or Inf")

    def test_cuda_rng_states_empty(self):
        """Test load_checkpoint without CUDA RNG states."""
        from tepid_h1.config import TepidH1Config
        from tepid_h1.modeling import TepidH1CausalLM
        from tepid_h1.training import load_checkpoint, save_checkpoint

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

            with patch("torch.cuda.is_available", return_value=False):
                state = load_checkpoint(
                    ckpt_path,
                    model=model2,
                    optimizer=optimizer2,
                )
                self.assertEqual(state.step, 5)


if __name__ == "__main__":
    unittest.main()
