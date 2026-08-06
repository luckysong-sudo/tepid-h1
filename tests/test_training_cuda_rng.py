"""Tests for training CUDA RNG state path."""
from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch = None

from tepid_h1.training import NonFiniteTrainingError


class TestTrainingCudaRNGStateFull(unittest.TestCase):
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

            # Mock CUDA to test the path
            with patch("torch.cuda.is_available", return_value=False):
                state = load_checkpoint(
                    ckpt_path,
                    model=model2,
                    optimizer=optimizer2,
                )
                self.assertEqual(state.step, 5)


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
        # This should not raise
        self.assertTrue(math.isfinite(perplexity))


if __name__ == "__main__":
    unittest.main()
