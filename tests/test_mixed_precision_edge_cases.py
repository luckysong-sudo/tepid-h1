"""Tests for mixed precision edge cases."""
import unittest

try:
    import torch
    HAS_TORCH = True
except ImportError:
    torch = None
    HAS_TORCH = False


@unittest.skipIf(not HAS_TORCH, "PyTorch is not installed")
class TestMixedPrecisionEdgeCases(unittest.TestCase):
    """Tests for mixed precision edge cases."""

    def test_autocast_context_disabled(self):
        """Test autocast_context when disabled."""
        from tepid_h1.mixed_precision import MixedPrecisionConfig, MixedPrecisionManager

        config = MixedPrecisionConfig(enabled=False)
        manager = MixedPrecisionManager(config)
        # Should not raise when context is used
        with manager.autocast_context():
            pass

    def test_scale_loss_no_scaler(self):
        """Test scale_loss when scaler is None."""
        from tepid_h1.mixed_precision import MixedPrecisionConfig, MixedPrecisionManager

        config = MixedPrecisionConfig(enabled=False)
        manager = MixedPrecisionManager(config)
        tensor = torch.randn(3, 4)
        result = manager.scale_loss(tensor)
        # When scaler is None, should return same tensor
        self.assertTrue(torch.equal(result, tensor))

    def test_unscale_grads_no_scaler(self):
        """Test unscale_grads when scaler is None."""
        from tepid_h1.mixed_precision import MixedPrecisionConfig, MixedPrecisionManager

        config = MixedPrecisionConfig(enabled=False)
        manager = MixedPrecisionManager(config)
        optimizer = torch.optim.SGD(torch.nn.Linear(4, 4).parameters(), lr=0.01)
        # Should not raise
        manager.unscale_grads(optimizer)

    def test_step_no_scaler(self):
        """Test step when scaler is None."""
        from tepid_h1.mixed_precision import MixedPrecisionConfig, MixedPrecisionManager

        config = MixedPrecisionConfig(enabled=False)
        manager = MixedPrecisionManager(config)
        model = torch.nn.Linear(4, 4)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        # Should not raise
        manager.step(optimizer)

    def test_state_dict_no_scaler(self):
        """Test state_dict when scaler is None."""
        from tepid_h1.mixed_precision import MixedPrecisionConfig, MixedPrecisionManager

        config = MixedPrecisionConfig(enabled=False)
        manager = MixedPrecisionManager(config)
        state = manager.state_dict()
        self.assertNotIn("scaler_state", state)

    def test_load_state_dict_with_scaler_state(self):
        """Test load_state_dict with scaler state."""
        from tepid_h1.mixed_precision import MixedPrecisionConfig, MixedPrecisionManager

        config = MixedPrecisionConfig(enabled=False)
        manager = MixedPrecisionManager(config)
        # Load state with scaler_state (even though scaler is None on CPU)
        state = {
            "config": {
                "enabled": True,
                "mode": "bfloat16",
                "grad_scaler": True,
            },
            "scaler_state": {"_scaler_step": 0},
        }
        # Should not raise (scaler is None, so scaler_state is ignored)
        manager.load_state_dict(state)

    def test_to_device_cpu_with_fp16(self):
        """Test to_device on CPU with FP16 mode."""
        from tepid_h1.mixed_precision import (
            MixedPrecisionConfig,
            MixedPrecisionManager,
            PrecisionMode,
        )

        config = MixedPrecisionConfig(enabled=True, mode=PrecisionMode.FP16)
        manager = MixedPrecisionManager(config)
        tensor = torch.randn(3, 4, dtype=torch.float32)
        result = manager.to_device(tensor, torch.device("cpu"))
        self.assertEqual(result.dtype, torch.float16)

    def test_to_device_cpu_with_bf16(self):
        """Test to_device on CPU with BF16 mode."""
        from tepid_h1.mixed_precision import (
            MixedPrecisionConfig,
            MixedPrecisionManager,
            PrecisionMode,
        )

        config = MixedPrecisionConfig(enabled=True, mode=PrecisionMode.BF16)
        manager = MixedPrecisionManager(config)
        tensor = torch.randn(3, 4, dtype=torch.float32)
        result = manager.to_device(tensor, torch.device("cpu"))
        # BF16 should not convert to half on CPU
        self.assertEqual(result.dtype, torch.float32)

    def test_to_device_fp32(self):
        """Test to_device with FP32 mode."""
        from tepid_h1.mixed_precision import (
            MixedPrecisionConfig,
            MixedPrecisionManager,
            PrecisionMode,
        )

        config = MixedPrecisionConfig(enabled=True, mode=PrecisionMode.FP32)
        manager = MixedPrecisionManager(config)
        tensor = torch.randn(3, 4, dtype=torch.float32)
        result = manager.to_device(tensor, torch.device("cpu"))
        self.assertEqual(result.dtype, torch.float32)
