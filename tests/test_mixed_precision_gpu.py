"""Extended tests for mixed precision module - GPU paths and edge cases."""
import torch


class TestMixedPrecisionGPUPaths:
    """Test mixed precision paths that require mocked GPU."""

    def test_init_scaler_no_cuda(self):
        """Test scaler initialization when CUDA is not available."""
        from tepid_h1.mixed_precision import MixedPrecisionConfig, MixedPrecisionManager

        config = MixedPrecisionConfig(enabled=True, grad_scaler=True)
        manager = MixedPrecisionManager(config)
        # Without CUDA, scaler should be None
        assert manager.scaler is None

    def test_scale_loss_no_scaler_path(self):
        """Test scale_loss when no scaler (CPU path at line 71)."""
        from tepid_h1.mixed_precision import MixedPrecisionConfig, MixedPrecisionManager

        config = MixedPrecisionConfig(enabled=False)
        manager = MixedPrecisionManager(config)

        loss = torch.tensor(2.0)
        result = manager.scale_loss(loss)
        assert result.item() == 2.0

    def test_unscale_grads_no_scaler_path(self):
        """Test unscale_grads when no scaler (CPU path at line 77)."""
        from tepid_h1.mixed_precision import MixedPrecisionConfig, MixedPrecisionManager

        config = MixedPrecisionConfig(enabled=False)
        manager = MixedPrecisionManager(config)

        model = torch.nn.Linear(10, 10)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        manager.unscale_grads(optimizer)  # Should not raise

    def test_step_no_scaler_path(self):
        """Test step when no scaler (optimizer.step() path at line 85)."""
        from tepid_h1.mixed_precision import MixedPrecisionConfig, MixedPrecisionManager

        config = MixedPrecisionConfig(enabled=False)
        manager = MixedPrecisionManager(config)

        model = torch.nn.Linear(10, 10)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        initial_weight = model.weight.data.clone()

        manager.step(optimizer)

        # Weights should remain unchanged since no forward/backward was done
        assert torch.equal(model.weight.data, initial_weight)

    def test_state_dict_no_scaler(self):
        """Test state_dict when scaler is None (line 104 not executed)."""
        from tepid_h1.mixed_precision import MixedPrecisionConfig, MixedPrecisionManager

        config = MixedPrecisionConfig(enabled=True, grad_scaler=True)
        manager = MixedPrecisionManager(config)

        state = manager.state_dict()
        assert "scaler_state" not in state
        assert state["config"]["enabled"] is True
        assert state["config"]["mode"] == "bfloat16"

    def test_load_state_dict_no_scaler(self):
        """Test load_state_dict when scaler is None (line 115 not executed)."""
        from tepid_h1.mixed_precision import MixedPrecisionConfig, MixedPrecisionManager

        manager = MixedPrecisionManager(MixedPrecisionConfig())
        state = {
            "config": {
                "enabled": True,
                "mode": "float16",
                "grad_scaler": True,
            }
        }
        manager.load_state_dict(state)
        assert manager.config.mode.value == "float16"
        assert manager.config.enabled is True

    def test_load_state_dict_invalid_mode_raises(self):
        """Test load_state_dict with invalid mode string."""
        from tepid_h1.mixed_precision import MixedPrecisionConfig, MixedPrecisionManager

        manager = MixedPrecisionManager(MixedPrecisionConfig())
        state = {
            "config": {
                "enabled": True,
                "mode": "invalid_mode",
                "grad_scaler": True,
            }
        }
        # Should raise ValueError for invalid mode
        try:
            manager.load_state_dict(state)
            assert False, "Expected ValueError"
        except ValueError:
            pass

    def test_precision_mode_auto(self):
        """Test AUTO precision mode."""
        from tepid_h1.mixed_precision import PrecisionMode

        assert PrecisionMode.AUTO.value == "auto"
        # AUTO mode should fall through to float32 in config
        from tepid_h1.mixed_precision import MixedPrecisionConfig
        config = MixedPrecisionConfig(mode=PrecisionMode.AUTO)
        # AUTO mode uses float32
        assert config.autocast_dtype == torch.float32

    def test_config_string_mode_conversion(self):
        """Test that string modes are properly converted to enum."""
        from tepid_h1.mixed_precision import MixedPrecisionConfig, PrecisionMode

        # String mode should be converted
        config = MixedPrecisionConfig(mode="float16")
        assert config.mode == PrecisionMode.FP16

        config = MixedPrecisionConfig(mode="bfloat16")
        assert config.mode == PrecisionMode.BF16

        config = MixedPrecisionConfig(mode="fp32")
        assert config.mode == PrecisionMode.FP32

    def test_autocast_context_with_fp16_cpu(self):
        """Test autocast context with FP16 on CPU."""
        from tepid_h1.mixed_precision import MixedPrecisionConfig, MixedPrecisionManager

        config = MixedPrecisionConfig(enabled=True, mode="float16")
        manager = MixedPrecisionManager(config)

        with manager.autocast_context():
            x = torch.randn(2, 3)
            # On CPU, autocast may not change dtype
            assert x.shape == (2, 3)

    def test_autocast_context_with_bf16_cpu(self):
        """Test autocast context with BF16 on CPU."""
        from tepid_h1.mixed_precision import MixedPrecisionConfig, MixedPrecisionManager

        config = MixedPrecisionConfig(enabled=True, mode="bfloat16")
        manager = MixedPrecisionManager(config)

        with manager.autocast_context():
            x = torch.randn(2, 3)
            assert x.shape == (2, 3)

    def test_to_device_cpu_no_conversion(self):
        """Test to_device on CPU with BF16 mode (no conversion)."""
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
        assert result.dtype == torch.float32

    def test_to_device_cpu_fp16_conversion(self):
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
        assert result.dtype == torch.float16
