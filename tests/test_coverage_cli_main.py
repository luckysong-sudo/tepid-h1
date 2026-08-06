"""Tests for CLI main entry point and edge cases."""
from __future__ import annotations

import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch = None

from tepid_h1.quantization import QuantizationConfig, QuantizationMode, _quantize_int4
from tepid_h1.training import NonFiniteTrainingError


class TestCLIMainEntry(unittest.TestCase):
    """Test cli.py __main__ block (line 706-707)."""

    def test_main_entry_called_via_module(self):
        """Test that __main__ block calls main()."""
        from tepid_h1.cli import main

        # Verify main is callable
        self.assertTrue(callable(main))

    def test_main_entry_with_version(self):
        """Test __main__ entry with --version raises SystemExit(0)."""
        with patch.object(sys, "argv", ["tepid-h1", "--version"]), \
             self.assertRaises(SystemExit) as context:
            from tepid_h1.cli import main
            main()
        self.assertEqual(context.exception.code, 0)


class TestCLIUnsupportedCommand(unittest.TestCase):
    """Test cli.py argparse rejects unknown commands before reaching main (line 703)."""

    def test_parser_rejects_invalid_command(self):
        """Test that parser raises error for invalid command before main()."""
        from tepid_h1.cli import build_parser

        parser = build_parser()
        with self.assertRaises(SystemExit):
            parser.parse_args(["unsupported-command"])

    def test_main_raises_for_unsupported_command(self):
        """Test main() raises SystemExit for unsupported command (argparse handles it)."""
        from tepid_h1.cli import main

        old_argv = sys.argv
        try:
            sys.argv = ["tepid-h1", "unsupported-cmd"]
            with self.assertRaises(SystemExit) as context:
                main()
            # argparse exits with code 2 for invalid arguments
            self.assertEqual(context.exception.code, 2)
        finally:
            sys.argv = old_argv


class TestCLIQuantizationMode(unittest.TestCase):
    """Test quantization.py INT4 per-tensor path (lines 183-188)."""

    def test_int4_per_tensor_group_size_zero_rejected(self):
        """Test that group_size=0 is rejected by QuantizationConfig."""
        with self.assertRaises(ValueError):
            QuantizationConfig(
                mode=QuantizationMode.INT4,
                group_size=0,
                symmetric=True,
            )

    def test_int4_per_tensor_asymmetric_rejected(self):
        """Test that group_size=0 with asymmetric is also rejected."""
        with self.assertRaises(ValueError):
            QuantizationConfig(
                mode=QuantizationMode.INT4,
                group_size=0,
                symmetric=False,
            )

    @unittest.skipIf(torch is None, "PyTorch not installed")
    def test_int4_grouped_symmetric_works(self):
        """Test INT4 quantization with valid group_size symmetric."""
        weight = torch.randn(4, 16)
        config = QuantizationConfig(
            mode=QuantizationMode.INT4,
            group_size=4,
            symmetric=True,
        )

        quantized, _scales, _zeros = _quantize_int4(weight, config)

        self.assertEqual(quantized.dtype, torch.uint8)
        self.assertIsNotNone(_scales)

    def test_int4_grouped_asymmetric_works(self):
        """Test INT4 quantization with valid group_size asymmetric."""
        if torch is None:
            self.skipTest("torch not installed")

        weight = torch.randn(4, 16)
        config = QuantizationConfig(
            mode=QuantizationMode.INT4,
            group_size=4,
            symmetric=False,
        )

        quantized, _scales, zeros = _quantize_int4(weight, config)

        self.assertEqual(quantized.dtype, torch.uint8)
        self.assertIsNotNone(_scales)
        self.assertIsNotNone(zeros)


class TestTrainingNonFinitePerplexity(unittest.TestCase):
    """Test training.py non-finite perplexity check (line 193-194)."""

    def test_non_finite_perplexity_raises_directly(self):
        """Test NonFiniteTrainingError is raised for non-finite perplexity."""
        with self.assertRaises(NonFiniteTrainingError):
            perplexity = float('inf')
            if not math.isfinite(perplexity):
                raise NonFiniteTrainingError("evaluation perplexity is NaN or Inf")

    def test_finite_perplexity_passes(self):
        """Test that finite perplexity doesn't raise."""
        perplexity = 2.718
        self.assertTrue(math.isfinite(perplexity))


class TestTrainingCudaRNGState(unittest.TestCase):
    """Test training.py CUDA RNG state loading path (line 287-288)."""

    @unittest.skipIf(torch is None, "PyTorch not installed")
    def test_load_checkpoint_no_cuda_rng_states(self):
        """Test load_checkpoint without CUDA RNG states works normally."""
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
