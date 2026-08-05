"""Additional tests for mixed precision coverage."""
import unittest

try:
    import torch
    HAS_TORCH = True
except ImportError:
    torch = None
    HAS_TORCH = False


@unittest.skipIf(not HAS_TORCH, "PyTorch is not installed")
class MixedPrecisionDeviceTests(unittest.TestCase):
    """Test mixed precision device handling."""

    def test_to_device_cpu_with_bf16(self):
        from tepid_h1.mixed_precision import (
            MixedPrecisionConfig,
            MixedPrecisionManager,
            PrecisionMode,
        )

        config = MixedPrecisionConfig(enabled=True, mode=PrecisionMode.BF16)
        manager = MixedPrecisionManager(config)
        tensor = torch.randn(3, 4, dtype=torch.float32)
        result = manager.to_device(tensor, torch.device("cpu"))
        # BF16 mode should not convert to half on CPU
        self.assertEqual(result.dtype, torch.float32)

    def test_to_device_cpu_with_fp16(self):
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

    def test_state_dict_with_scaler(self):
        from tepid_h1.mixed_precision import MixedPrecisionConfig, MixedPrecisionManager

        # On CPU, scaler won't be initialized
        config = MixedPrecisionConfig(enabled=True)
        manager = MixedPrecisionManager(config)
        state = manager.state_dict()
        # Scaler state should not be present on CPU
        self.assertNotIn("scaler_state", state)

    def test_load_state_dict_invalid_mode(self):
        from tepid_h1.mixed_precision import MixedPrecisionConfig, MixedPrecisionManager

        manager = MixedPrecisionManager(MixedPrecisionConfig())
        with self.assertRaises(ValueError):
            manager.load_state_dict({"config": {"enabled": True, "mode": "invalid_mode"}})

    def test_load_state_dict_missing_config(self):
        from tepid_h1.mixed_precision import MixedPrecisionConfig, MixedPrecisionManager

        manager = MixedPrecisionManager(MixedPrecisionConfig())
        # Should use defaults when config is missing
        manager.load_state_dict({})
        self.assertTrue(manager.config.enabled)
        self.assertEqual(manager.config.mode.value, "bfloat16")

    def test_scale_loss_with_tensor(self):
        from tepid_h1.mixed_precision import MixedPrecisionConfig, MixedPrecisionManager

        config = MixedPrecisionConfig(enabled=True)
        manager = MixedPrecisionManager(config)
        loss = torch.tensor(2.5)
        result = manager.scale_loss(loss)
        # On CPU without scaler, should return same tensor
        self.assertEqual(result.item(), 2.5)

    def test_unscale_grads_noop_on_cpu(self):
        from tepid_h1.mixed_precision import MixedPrecisionConfig, MixedPrecisionManager

        config = MixedPrecisionConfig(enabled=True)
        manager = MixedPrecisionManager(config)
        model = torch.nn.Linear(10, 10)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        # Should not raise
        manager.unscale_grads(optimizer)

    def test_step_no_scaler(self):
        from tepid_h1.mixed_precision import MixedPrecisionConfig, MixedPrecisionManager

        config = MixedPrecisionConfig(enabled=True)
        manager = MixedPrecisionManager(config)
        model = torch.nn.Linear(10, 10)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        # Should not raise
        manager.step(optimizer)

    def test_autocast_context_enabled_bf16(self):
        from tepid_h1.mixed_precision import MixedPrecisionConfig, MixedPrecisionManager

        config = MixedPrecisionConfig(enabled=True, mode="bfloat16")
        manager = MixedPrecisionManager(config)
        with manager.autocast_context():
            x = torch.randn(2, 3)
            # On CPU, dtype stays the same
            self.assertEqual(x.dtype, torch.float32)


if __name__ == "__main__":
    unittest.main()
