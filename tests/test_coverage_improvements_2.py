"""Tests to improve coverage for callbacks and mixed_precision modules."""
import unittest
from unittest.mock import MagicMock, patch

try:
    import torch
    HAS_TORCH = True
except ImportError:
    torch = None
    HAS_TORCH = False


@unittest.skipIf(not HAS_TORCH, "PyTorch is not installed")
class CallbacksEdgeCaseTests(unittest.TestCase):
    """Edge case tests for callbacks module."""

    def test_notify_callback_error_raises(self):
        """Test _notify_callback_error handles exception in on_error callback."""
        from tepid_h1.callbacks import TrainingCallback, TrainingRunner

        callback = TrainingCallback(on_error=lambda e, m: (_ for _ in ()).throw(RuntimeError("callback error")))
        model = torch.nn.Linear(4, 4)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        runner = TrainingRunner(model=model, optimizer=optimizer, callbacks=[callback])
        # Should not raise, just log the error
        runner._notify_callback_error(RuntimeError("test error"), {"step": 1})

    def test_train_epoch_empty_batches(self):
        """Test train_epoch with empty batches list."""
        from tepid_h1.callbacks import TrainingRunner

        model = torch.nn.Linear(4, 4)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        runner = TrainingRunner(model=model, optimizer=optimizer)

        result = runner.train_epoch(batches=[])
        self.assertEqual(result["avg_loss"], 0.0)
        self.assertEqual(result["steps_per_second"], 0.0)

    def test_train_epoch_mismatched_lengths(self):
        """Test train_epoch raises when labels_batches length mismatches."""
        from tepid_h1.callbacks import TrainingRunner

        model = torch.nn.Linear(4, 4)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        runner = TrainingRunner(model=model, optimizer=optimizer)

        with self.assertRaisesRegex(ValueError, "labels_batches must match"):
            runner.train_epoch(
                batches=[torch.randn(1, 4)],
                labels_batches=[None, torch.randn(1, 4)],
            )

    def test_train_epoch_exception_rethrown(self):
        """Test train_epoch re-raises exception after callback notification."""
        from tepid_h1.callbacks import TrainingRunner

        model = torch.nn.Linear(4, 4)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        runner = TrainingRunner(model=model, optimizer=optimizer)

        # Patch model to raise during forward
        with patch.object(model, "forward", side_effect=ValueError("forward error")):
            with self.assertRaises(ValueError, msg="forward error"):
                runner.train_epoch(batches=[torch.randn(1, 4)])

    def test_train_step_basic(self):
        """Test train_step with basic inputs using a model that returns loss."""
        from tepid_h1.callbacks import TrainingRunner

        model = torch.nn.Linear(4, 4)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        runner = TrainingRunner(model=model, optimizer=optimizer)

        # Create input with labels for proper loss
        input_ids = torch.randn(1, 4)
        # Patch the model forward to return a mock with loss
        with patch.object(model, "forward", return_value=MagicMock(loss=torch.tensor(1.0, requires_grad=True))):
            result = runner.train_step(input_ids)
            self.assertIn("loss", result)
            self.assertIn("gradient_norm", result)

    def test_loss_tracker_convergence_rate(self):
        """Test convergence_rate with varying loss values."""
        from tepid_h1.callbacks import LossTracker

        tracker = LossTracker()
        for i in range(20):
            tracker.record(i, 1.0 - i * 0.05)

        rate = tracker.convergence_rate(window=10)
        self.assertIsNotNone(rate)
        self.assertGreater(rate, 0)

    def test_loss_tracker_convergence_rate_insufficient_data(self):
        """Test convergence_rate returns None with insufficient data."""
        from tepid_h1.callbacks import LossTracker

        tracker = LossTracker()
        for i in range(5):
            tracker.record(i, 1.0 - i * 0.01)

        self.assertIsNone(tracker.convergence_rate(window=10))

    def test_loss_tracker_report_empty(self):
        """Test report returns no_data when empty."""
        from tepid_h1.callbacks import LossTracker

        tracker = LossTracker()
        report = tracker.report()
        self.assertEqual(report["status"], "no_data")

    def test_early_stopper_mode_max(self):
        """Test early stopper with max mode."""
        from tepid_h1.callbacks import EarlyStopper

        stopper = EarlyStopper(patience=2, mode="max")
        # First value is always an improvement
        self.assertTrue(stopper.update(1.0))
        # Second value improves
        self.assertTrue(stopper.update(2.0))
        # Third value is worse, counter=1
        self.assertFalse(stopper.update(1.5))
        # Fourth value is worse again, counter=2 >= patience=2, should stop
        self.assertFalse(stopper.update(1.0))
        self.assertTrue(stopper.should_stop)

    def test_early_stopper_invalid_mode(self):
        """Test EarlyStopper rejects invalid mode."""
        from tepid_h1.callbacks import EarlyStopper

        with self.assertRaises(ValueError):
            EarlyStopper(mode="invalid")

    def test_early_stopper_invalid_patience(self):
        """Test EarlyStopper rejects negative patience."""
        from tepid_h1.callbacks import EarlyStopper

        with self.assertRaises(ValueError):
            EarlyStopper(patience=-1)

    def test_training_callback_dataclass(self):
        """Test TrainingCallback dataclass creation."""
        from tepid_h1.callbacks import TrainingCallback

        callback = TrainingCallback()
        self.assertIsNone(callback.on_step)
        self.assertIsNone(callback.on_epoch)
        self.assertIsNone(callback.on_checkpoint)
        self.assertIsNone(callback.on_error)

    def test_training_metrics_buffer_std_empty(self):
        """Test _std with empty deque."""
        from collections import deque

        from tepid_h1.callbacks import TrainingMetricsBuffer

        buf = TrainingMetricsBuffer()
        self.assertEqual(buf._std(deque()), 0.0)

    def test_training_metrics_buffer_std_single(self):
        """Test _std with single value."""
        from collections import deque

        from tepid_h1.callbacks import TrainingMetricsBuffer

        buf = TrainingMetricsBuffer()
        d = deque([1.0])
        self.assertEqual(buf._std(d), 0.0)


@unittest.skipIf(not HAS_TORCH, "PyTorch is not installed")
class MixedPrecisionEdgeCaseTests(unittest.TestCase):
    """Edge case tests for mixed_precision module."""

    def test_init_scaler_no_cuda(self):
        """Test _init_scaler does not create scaler on CPU."""
        from tepid_h1.mixed_precision import MixedPrecisionConfig, MixedPrecisionManager

        config = MixedPrecisionConfig(enabled=True, grad_scaler=True)
        manager = MixedPrecisionManager(config)
        manager._init_scaler()
        self.assertIsNone(manager.scaler)

    def test_scale_loss_no_scaler(self):
        """Test scale_loss returns original loss when no scaler."""
        from tepid_h1.mixed_precision import MixedPrecisionConfig, MixedPrecisionManager

        config = MixedPrecisionConfig(enabled=True)
        manager = MixedPrecisionManager(config)
        loss = torch.tensor(2.5)
        result = manager.scale_loss(loss)
        self.assertEqual(result.item(), 2.5)

    def test_unscale_grads_no_scaler(self):
        """Test unscale_grads is no-op when no scaler."""
        from tepid_h1.mixed_precision import MixedPrecisionConfig, MixedPrecisionManager

        config = MixedPrecisionConfig(enabled=True)
        manager = MixedPrecisionManager(config)
        model = torch.nn.Linear(10, 10)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        # Should not raise
        manager.unscale_grads(optimizer)

    def test_step_no_scaler(self):
        """Test step uses optimizer directly when no scaler."""
        from tepid_h1.mixed_precision import MixedPrecisionConfig, MixedPrecisionManager

        config = MixedPrecisionConfig(enabled=True)
        manager = MixedPrecisionManager(config)
        model = torch.nn.Linear(10, 10)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

        # Run a forward/backward pass
        x = torch.randn(2, 10)
        y = torch.randn(2, 10)
        loss = torch.nn.functional.mse_loss(model(x), y)
        loss.backward()

        manager.step(optimizer)
        # Gradients should exist after step (optimizer consumed them)
        for p in model.parameters():
            self.assertIsNotNone(p.grad)

    def test_state_dict_no_scaler(self):
        """Test state_dict does not include scaler_state when no scaler."""
        from tepid_h1.mixed_precision import MixedPrecisionConfig, MixedPrecisionManager

        config = MixedPrecisionConfig(enabled=True)
        manager = MixedPrecisionManager(config)
        state = manager.state_dict()
        self.assertNotIn("scaler_state", state)
        self.assertEqual(state["config"]["enabled"], True)

    def test_load_state_dict_empty(self):
        """Test load_state_dict with empty dict uses defaults."""
        from tepid_h1.mixed_precision import MixedPrecisionConfig, MixedPrecisionManager

        manager = MixedPrecisionManager(MixedPrecisionConfig())
        manager.load_state_dict({})
        self.assertTrue(manager.config.enabled)
        self.assertEqual(manager.config.mode.value, "bfloat16")

    def test_load_state_dict_partial(self):
        """Test load_state_dict with partial config."""
        from tepid_h1.mixed_precision import MixedPrecisionConfig, MixedPrecisionManager

        manager = MixedPrecisionManager(MixedPrecisionConfig())
        manager.load_state_dict({"config": {"enabled": False}})
        self.assertFalse(manager.config.enabled)

    def test_to_device_no_conversion_when_disabled(self):
        """Test to_device does not convert when mixed precision disabled."""
        from tepid_h1.mixed_precision import MixedPrecisionConfig, MixedPrecisionManager

        config = MixedPrecisionConfig(enabled=False)
        manager = MixedPrecisionManager(config)
        tensor = torch.randn(3, 4, dtype=torch.float32)
        result = manager.to_device(tensor, torch.device("cpu"))
        self.assertEqual(result.dtype, torch.float32)

    def test_autocast_context_disabled(self):
        """Test autocast_context yields without context when disabled."""
        from tepid_h1.mixed_precision import MixedPrecisionConfig, MixedPrecisionManager

        config = MixedPrecisionConfig(enabled=False)
        manager = MixedPrecisionManager(config)
        with manager.autocast_context():
            pass  # Should not raise

    def test_init_scaler_disabled(self):
        """Test _init_scaler does nothing when enabled=False."""
        from tepid_h1.mixed_precision import MixedPrecisionConfig, MixedPrecisionManager

        config = MixedPrecisionConfig(enabled=False, grad_scaler=True)
        manager = MixedPrecisionManager(config)
        manager._init_scaler()
        self.assertIsNone(manager.scaler)

    def test_init_scaler_grad_scaler_false(self):
        """Test _init_scaler does nothing when grad_scaler=False."""
        from tepid_h1.mixed_precision import MixedPrecisionConfig, MixedPrecisionManager

        config = MixedPrecisionConfig(enabled=True, grad_scaler=False)
        manager = MixedPrecisionManager(config)
        manager._init_scaler()
        self.assertIsNone(manager.scaler)

    def test_config_defaults(self):
        """Test MixedPrecisionConfig default values."""
        from tepid_h1.mixed_precision import MixedPrecisionConfig, PrecisionMode

        config = MixedPrecisionConfig()
        self.assertTrue(config.enabled)
        self.assertEqual(config.mode, PrecisionMode.BF16)
        self.assertTrue(config.grad_scaler)
        self.assertEqual(config.autocast_dtype, torch.bfloat16)


if __name__ == "__main__":
    unittest.main()
