"""Additional tests for mixed precision module."""
import unittest

import torch

from tepid_h1.mixed_precision import (
    MixedPrecisionConfig,
    MixedPrecisionManager,
    PrecisionMode,
)


class TestMixedPrecisionManagerMethods(unittest.TestCase):
    """Test MixedPrecisionManager methods."""

    def test_scale_loss_no_scaler(self):
        """Test scaling loss without CUDA scaler."""
        config = MixedPrecisionConfig(enabled=True, mode="fp32")
        manager = MixedPrecisionManager(config)
        assert manager.scaler is None

        loss = torch.tensor(1.0)
        scaled = manager.scale_loss(loss)
        assert torch.equal(scaled, loss)

    def test_scale_loss_with_scaler(self):
        """Test scaling loss."""
        config = MixedPrecisionConfig(enabled=True, mode="bfloat16", grad_scaler=True)
        manager = MixedPrecisionManager(config)

        # On CPU, scaler is None
        assert manager.scaler is None

        loss = torch.tensor(1.0)
        scaled = manager.scale_loss(loss)
        assert torch.equal(scaled, loss)

    def test_state_dict(self):
        """Test state dict serialization."""
        config = MixedPrecisionConfig(enabled=True, mode=PrecisionMode.BF16)
        manager = MixedPrecisionManager(config)

        state = manager.state_dict()
        assert "config" in state
        assert state["config"]["enabled"] is True

    def test_load_state_dict(self):
        """Test loading state dict."""
        config = MixedPrecisionConfig(enabled=True, mode="bfloat16")
        manager = MixedPrecisionManager(config)

        state = {
            "config": {"enabled": False, "mode": "fp32", "grad_scaler": False}
        }
        manager.load_state_dict(state)

        assert manager.config.enabled is False
        assert manager.config.mode == PrecisionMode.FP32
        assert manager.config.grad_scaler is False


class TestMixedPrecisionEdgeCases(unittest.TestCase):
    """Test edge cases for mixed precision."""

    def test_autocast_cpu(self):
        """Test autocast on CPU."""
        config = MixedPrecisionConfig(enabled=True, mode="fp32")
        manager = MixedPrecisionManager(config)

        with manager.autocast_context():
            pass  # Should not raise

    def test_autocast_disabled(self):
        """Test autocast when disabled."""
        config = MixedPrecisionConfig(enabled=False)
        manager = MixedPrecisionManager(config)

        with manager.autocast_context():
            pass  # Should not raise

    def test_config_auto_mode(self):
        """Test AUTO mode sets correct dtype."""
        config = MixedPrecisionConfig(mode=PrecisionMode.AUTO)
        # AUTO mode defaults to bfloat16 on CUDA, float32 on CPU
        assert config.autocast_dtype is not None


if __name__ == "__main__":
    unittest.main()
