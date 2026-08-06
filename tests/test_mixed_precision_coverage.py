"""Tests for mixed precision missing coverage lines."""
import unittest

try:
    import torch
    HAS_TORCH = True
except ImportError:
    torch = None
    HAS_TORCH = False


@unittest.skipIf(not HAS_TORCH, "PyTorch is not installed")
class MixedPrecisionAutocastTests(unittest.TestCase):
    """Test autocast_context edge cases for missing coverage."""

    def test_autocast_context_enabled_fp16(self):
        """Test autocast with FP16 mode on CPU."""
        from tepid_h1.mixed_precision import MixedPrecisionConfig, MixedPrecisionManager

        config = MixedPrecisionConfig(enabled=True, mode="float16")
        manager = MixedPrecisionManager(config)
        with manager.autocast_context():
            x = torch.randn(2, 3)
            # On CPU, dtype stays the same
            self.assertEqual(x.dtype, torch.float32)

    def test_autocast_context_enabled_fp32(self):
        """Test autocast with FP32 mode on CPU."""
        from tepid_h1.mixed_precision import MixedPrecisionConfig, MixedPrecisionManager

        config = MixedPrecisionConfig(enabled=True, mode="fp32")
        manager = MixedPrecisionManager(config)
        with manager.autocast_context():
            x = torch.randn(2, 3)
            # On CPU, dtype stays the same
            self.assertEqual(x.dtype, torch.float32)

    def test_autocast_context_enabled_false(self):
        """Test autocast when disabled - should not yield any context."""
        from tepid_h1.mixed_precision import MixedPrecisionConfig, MixedPrecisionManager

        config = MixedPrecisionConfig(enabled=False)
        manager = MixedPrecisionManager(config)
        with manager.autocast_context():
            x = torch.randn(2, 3)
            # Should not be autocasted
            self.assertEqual(x.dtype, torch.float32)

    def test_autocast_context_with_autocast_dtype_override(self):
        """Test autocast with custom autocast_dtype."""
        from tepid_h1.mixed_precision import MixedPrecisionConfig, MixedPrecisionManager

        config = MixedPrecisionConfig(enabled=True, autocast_dtype=torch.bfloat16)
        manager = MixedPrecisionManager(config)
        with manager.autocast_context():
            x = torch.randn(2, 3)
            # On CPU, dtype stays the same
            self.assertEqual(x.dtype, torch.float32)


@unittest.skipIf(not HAS_TORCH, "PyTorch is not installed")
class MixedPrecisionScalerTests(unittest.TestCase):
    """Test scaler-related functionality."""

    def test_scale_loss_with_enabled_config(self):
        """Test scale_loss when enabled but no scaler (CPU)."""
        from tepid_h1.mixed_precision import MixedPrecisionConfig, MixedPrecisionManager

        config = MixedPrecisionConfig(enabled=True, mode="bfloat16")
        manager = MixedPrecisionManager(config)
        self.assertIsNone(manager.scaler)

        loss = torch.tensor(2.5)
        result = manager.scale_loss(loss)
        self.assertEqual(result.item(), 2.5)

    def test_unscale_grads_enabled_no_scaler(self):
        """Test unscale_grads when enabled but no scaler."""
        from tepid_h1.mixed_precision import MixedPrecisionConfig, MixedPrecisionManager

        config = MixedPrecisionConfig(enabled=True, mode="bfloat16")
        manager = MixedPrecisionManager(config)
        model = torch.nn.Linear(10, 10)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        # Should not raise
        manager.unscale_grads(optimizer)

    def test_step_enabled_no_scaler(self):
        """Test step when enabled but no scaler."""
        from tepid_h1.mixed_precision import MixedPrecisionConfig, MixedPrecisionManager

        config = MixedPrecisionConfig(enabled=True, mode="bfloat16")
        manager = MixedPrecisionManager(config)
        model = torch.nn.Linear(10, 10)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        # Should not raise
        manager.step(optimizer)

    def test_state_dict_enabled_no_scaler(self):
        """Test state_dict when enabled but no scaler."""
        from tepid_h1.mixed_precision import MixedPrecisionConfig, MixedPrecisionManager

        config = MixedPrecisionConfig(enabled=True, mode="bfloat16")
        manager = MixedPrecisionManager(config)
        state = manager.state_dict()
        # Scaler state should not be present on CPU
        self.assertNotIn("scaler_state", state)
        self.assertTrue(state["config"]["enabled"])

    def test_load_state_dict_enabled_false(self):
        """Test load_state_dict with enabled=False."""
        from tepid_h1.mixed_precision import MixedPrecisionConfig, MixedPrecisionManager

        manager = MixedPrecisionManager(MixedPrecisionConfig())
        state = {"config": {"enabled": False, "mode": "fp32", "grad_scaler": False}}
        manager.load_state_dict(state)
        self.assertFalse(manager.config.enabled)
        self.assertEqual(manager.config.mode.value, "fp32")
        self.assertFalse(manager.config.grad_scaler)


@unittest.skipIf(not HAS_TORCH, "PyTorch is not installed")
class MixedPrecisionToDeviceTests(unittest.TestCase):
    """Test to_device functionality."""

    def test_to_device_with_fp16_mode(self):
        """Test to_device converts to half when mode is FP16."""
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

    def test_to_device_with_bf16_mode(self):
        """Test to_device does not convert when mode is BF16 on CPU."""
        from tepid_h1.mixed_precision import (
            MixedPrecisionConfig,
            MixedPrecisionManager,
            PrecisionMode,
        )

        config = MixedPrecisionConfig(enabled=True, mode=PrecisionMode.BF16)
        manager = MixedPrecisionManager(config)
        tensor = torch.randn(3, 4, dtype=torch.float32)
        result = manager.to_device(tensor, torch.device("cpu"))
        self.assertEqual(result.dtype, torch.float32)

    def test_to_device_with_fp32_mode(self):
        """Test to_device keeps fp32 when mode is FP32."""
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


if __name__ == "__main__":
    unittest.main()
