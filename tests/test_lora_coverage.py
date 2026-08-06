"""Tests for LoRA module coverage improvements."""
import unittest

import torch
from torch import nn

from tepid_h1.lora import (
    LoRAConfig,
    LoRALinear,
    apply_lora,
    freeze_base_model,
    get_lora_params,
    lora_param_count,
)


class LoRACoverageTests(unittest.TestCase):
    """Test coverage for lora.py missing lines."""

    def test_merge_weights_false_path(self):
        """Test line 68-69: when merge_weights=False, weight returns base_layer.weight."""
        base = nn.Linear(8, 8, bias=False)
        config = LoRAConfig(r=4, lora_alpha=8, merge_weights=False)
        lora = LoRALinear(base, config)
        # When merge_weights=False, weight should be base_layer.weight directly
        w = lora.weight
        self.assertIs(w, base.weight)

    def test_merge_weights_true_path(self):
        """Test line 70: when merge_weights=True, weight combines base + LoRA."""
        base = nn.Linear(8, 8, bias=False)
        config = LoRAConfig(r=4, lora_alpha=8, merge_weights=True)
        lora = LoRALinear(base, config)
        # Set non-zero LoRA weights
        with torch.no_grad():
            lora.lora_A.fill_(1.0)
            lora.lora_B.fill_(1.0)
        w = lora.weight
        # Should be base + (lora_B @ lora_A) * scaling
        expected = base.weight + (lora.lora_B @ lora.lora_A) * lora.scaling
        self.assertTrue(torch.allclose(w, expected))

    def test_merge_weights_adapter(self):
        """Test line 115-121: merge_weights path via LoRAAdapter."""
        base = nn.Linear(8, 8, bias=False)
        config = LoRAConfig(r=4, lora_alpha=8, merge_weights=True)
        adapter = apply_lora(base, config, target_modules=[""])  # Match all modules
        # Find the LoRALinear in the model
        lora_linear = None
        for m in adapter.module.modules():
            if isinstance(m, LoRALinear):
                lora_linear = m
                break
        self.assertIsNotNone(lora_linear)
        # Set non-zero LoRA weights
        with torch.no_grad():
            lora_linear.lora_A.fill_(0.5)
            lora_linear.lora_B.fill_(0.5)
        adapter.merge_weights()
        # After merge, lora_A and lora_B should be zero
        self.assertTrue(torch.all(lora_linear.lora_A == 0))
        self.assertTrue(torch.all(lora_linear.lora_B == 0))

    def test_unmerge_weights_adapter(self):
        """Test line 123-127: unmerge_weights path calling _copy_weights."""
        base = nn.Linear(8, 8, bias=False)
        original_weight = base.weight.clone()
        config = LoRAConfig(r=4, lora_alpha=8, merge_weights=True)
        adapter = apply_lora(base, config, target_modules=[""])
        # Merge first
        adapter.merge_weights()
        # Now unmerge should restore base weights
        adapter.unmerge_weights()
        # Base weight should be restored
        self.assertTrue(torch.equal(base.weight, original_weight))

    def test_forward_with_dropout(self):
        """Test line 74: forward with dropout in training mode."""
        base = nn.Linear(8, 8, bias=False)
        config = LoRAConfig(r=4, lora_alpha=8, lora_dropout=0.5, merge_weights=True)
        lora = LoRALinear(base, config)
        lora.train()
        x = torch.randn(1, 8)
        # Forward should work with dropout
        out = lora(x)
        self.assertEqual(out.shape, (1, 8))

    def test_fan_in_fan_out(self):
        """Test line 59-60: fan_in_fan_out=True path."""
        base = nn.Linear(8, 8, bias=False)
        config = LoRAConfig(r=4, lora_alpha=8, fan_in_fan_out=True)
        lora = LoRALinear(base, config)
        # With fan_in_fan_out=True, lora_B is transposed in _copy_weights
        # Initial shape is (out_features, r) = (8, 4), then transposed to (r, out_features) = (4, 8)
        self.assertEqual(lora.lora_B.shape, (4, 8))

    def test_lora_linear_forward_shape(self):
        """Test forward method returns correct shape."""
        base = nn.Linear(4, 8, bias=False)
        config = LoRAConfig(r=2, lora_alpha=4)
        lora = LoRALinear(base, config)
        x = torch.randn(2, 4)  # batch=2, features=4
        out = lora(x)
        self.assertEqual(out.shape, (2, 8))

    def test_apply_lora_with_target_modules(self):
        """Test apply_lora function with proper target module names."""
        # Create a model with layers that have target module names
        class ModelWithTargetModules(nn.Module):
            def __init__(self):
                super().__init__()
                self.q_proj = nn.Linear(8, 16)
                self.k_proj = nn.Linear(8, 16)
                self.other = nn.Linear(16, 8)
        model = ModelWithTargetModules()
        config = LoRAConfig(r=4, lora_alpha=8)
        apply_lora(model, config)
        # Check that LoRA was applied to q_proj and k_proj
        self.assertIsInstance(model.q_proj, LoRALinear)
        self.assertIsInstance(model.k_proj, LoRALinear)
        # Other layer should not be modified
        self.assertIsInstance(model.other, nn.Linear)

    def test_get_lora_params(self):
        """Test get_lora_params function."""
        class ModelWithTargetModules(nn.Module):
            def __init__(self):
                super().__init__()
                self.q_proj = nn.Linear(8, 8)
        model = ModelWithTargetModules()
        config = LoRAConfig(r=4)
        apply_lora(model, config)
        params = get_lora_params(model)
        # Should get lora_A and lora_B for the q_proj LoRALinear
        self.assertEqual(len(params), 2)
        for p in params:
            self.assertIsInstance(p, torch.nn.Parameter)

    def test_lora_param_count(self):
        """Test lora_param_count function."""
        class ModelWithTargetModules(nn.Module):
            def __init__(self):
                super().__init__()
                self.q_proj = nn.Linear(8, 8)
        model = ModelWithTargetModules()
        config = LoRAConfig(r=4)
        apply_lora(model, config)
        count = lora_param_count(model)
        # Should be r*in_features + out_features*r = 4*8 + 8*4 = 64
        self.assertEqual(count, 64)

    def test_freeze_base_model(self):
        """Test freeze_base_model function."""
        class ModelWithTargetModules(nn.Module):
            def __init__(self):
                super().__init__()
                self.q_proj = nn.Linear(8, 8)
        model = ModelWithTargetModules()
        config = LoRAConfig(r=4)
        apply_lora(model, config)
        freeze_base_model(model)
        # Base weights should be frozen
        self.assertFalse(model.q_proj.base_layer.weight.requires_grad)
        # LoRA weights should still be trainable
        self.assertTrue(model.q_proj.lora_A.requires_grad)
        self.assertTrue(model.q_proj.lora_B.requires_grad)

    def test_extra_repr(self):
        """Test extra_repr method."""
        base = nn.Linear(8, 16, bias=False)
        config = LoRAConfig(r=4, lora_alpha=8)
        lora = LoRALinear(base, config)
        repr_str = lora.extra_repr()
        self.assertIn("in_features=8", repr_str)
        self.assertIn("out_features=16", repr_str)
        self.assertIn("r=4", repr_str)
        self.assertIn("alpha=8", repr_str)


if __name__ == "__main__":
    unittest.main()
