"""Tests for training evaluation edge cases."""
import tempfile
import unittest
from pathlib import Path

import torch

from tepid_h1.config import TepidH1Config
from tepid_h1.modeling import TepidH1CausalLM
from tepid_h1.training import (
    NonFiniteTrainingError,
    evaluate_causal_lm,
    load_checkpoint,
    save_checkpoint,
)


class TestTrainingEvaluationEdgeCases(unittest.TestCase):
    """Tests for training evaluation edge cases."""

    def test_evaluation_with_nan_loss_raises(self):
        """Test that evaluation raises on NaN loss."""
        config = TepidH1Config.smoke()
        model = TepidH1CausalLM(config)
        input_ids = torch.randint(0, config.vocab_size, (2, 6))
        batches = [input_ids]

        # Monkey-patch to return NaN loss
        original_forward = model.forward

        def nan_forward(*args, **kwargs):
            result = original_forward(*args, **kwargs)
            if result.loss is not None:
                return type(result)(loss=torch.tensor(float('nan')), **{k: v for k, v in result.__dict__.items() if k != 'loss'})
            return result

        model.forward = nan_forward
        try:
            with self.assertRaises(NonFiniteTrainingError):
                evaluate_causal_lm(model, batches)
        finally:
            model.forward = original_forward

    def test_evaluation_with_inf_loss_raises(self):
        """Test that evaluation raises on Inf loss."""
        config = TepidH1Config.smoke()
        model = TepidH1CausalLM(config)
        input_ids = torch.randint(0, config.vocab_size, (2, 6))
        batches = [input_ids]

        # Monkey-patch to return Inf loss
        original_forward = model.forward

        def inf_forward(*args, **kwargs):
            result = original_forward(*args, **kwargs)
            if result.loss is not None:
                return type(result)(loss=torch.tensor(float('inf')), **{k: v for k, v in result.__dict__.items() if k != 'loss'})
            return result

        model.forward = inf_forward
        try:
            with self.assertRaises(NonFiniteTrainingError):
                evaluate_causal_lm(model, batches)
        finally:
            model.forward = original_forward

    def test_save_checkpoint_creates_file(self):
        """Test save_checkpoint creates checkpoint file."""
        config = TepidH1Config.smoke()
        model = TepidH1CausalLM(config)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "checkpoint.pt"
            save_checkpoint(path, model=model, optimizer=optimizer, step=5)
            self.assertTrue(path.exists())

    def test_save_checkpoint_invalid_step(self):
        """Test save_checkpoint with invalid step."""
        config = TepidH1Config.smoke()
        model = TepidH1CausalLM(config)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "checkpoint.pt"
            with self.assertRaisesRegex(ValueError, "checkpoint step must be non-negative"):
                save_checkpoint(path, model=model, optimizer=optimizer, step=-1)

    def test_load_checkpoint_invalid_schema(self):
        """Test load_checkpoint with invalid schema."""
        config = TepidH1Config.smoke()
        model = TepidH1CausalLM(config)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "checkpoint.pt"
            torch.save({"schema_version": 99}, path)
            with self.assertRaisesRegex(ValueError, "unsupported checkpoint schema"):
                load_checkpoint(path, model=model, optimizer=optimizer)
