"""Additional tests for callbacks module coverage."""
import unittest

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    torch = None


@unittest.skipIf(not TORCH_AVAILABLE, "PyTorch not installed")
class CallbacksErrorHandlingTests(unittest.TestCase):
    """Test error handling in callbacks."""

    def test_train_step_basic(self):
        """Test train step works normally."""
        from tepid_h1.callbacks import TrainingRunner
        from tepid_h1.config import TepidH1Config
        from tepid_h1.modeling import TepidH1CausalLM

        config = TepidH1Config.smoke()
        model = TepidH1CausalLM(config)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        runner = TrainingRunner(model, optimizer)

        input_ids = torch.randint(0, config.vocab_size, (1, 4))
        labels = input_ids.clone()
        metrics = runner.train_step(input_ids, labels=labels)
        self.assertIn("loss", metrics)
        self.assertTrue(torch.isfinite(torch.tensor(metrics["loss"])))

    def test_epoch_callback_error(self):
        """Test epoch callback error handling."""
        from tepid_h1.callbacks import TrainingCallback, TrainingRunner
        from tepid_h1.config import TepidH1Config
        from tepid_h1.modeling import TepidH1CausalLM

        config = TepidH1Config.smoke()
        model = TepidH1CausalLM(config)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

        call_count = [0]
        def failing_callback(step, metrics):
            call_count[0] += 1
            if call_count[0] == 1:
                raise RuntimeError("callback error")

        callback = TrainingCallback(on_step=failing_callback)
        runner = TrainingRunner(model, optimizer, callbacks=[callback])

        batches = [torch.randint(0, config.vocab_size, (1, 4)) for _ in range(2)]
        labels_batches = [b.clone() for b in batches]

        metrics = runner.train_epoch(batches, labels_batches=labels_batches)
        self.assertIn("avg_loss", metrics)

    def test_epoch_callback_error_count(self):
        """Test error callback is not called on success."""
        from tepid_h1.callbacks import TrainingCallback, TrainingRunner
        from tepid_h1.config import TepidH1Config
        from tepid_h1.modeling import TepidH1CausalLM

        config = TepidH1Config.smoke()
        model = TepidH1CausalLM(config)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

        error_count = [0]

        def error_callback(exc, metrics):
            error_count[0] += 1

        callback = TrainingCallback(on_error=error_callback)
        runner = TrainingRunner(model, optimizer, callbacks=[callback])

        input_ids = torch.randint(0, config.vocab_size, (1, 4))
        labels = input_ids.clone()
        runner.train_step(input_ids, labels=labels)
        self.assertEqual(error_count[0], 0)


@unittest.skipIf(not TORCH_AVAILABLE, "PyTorch not installed")
class EarlyStopperTests(unittest.TestCase):
    """Test early stopping logic."""

    def test_early_stopper_min_mode(self):
        """Test early stopping in min mode."""
        from tepid_h1.callbacks import EarlyStopper

        stopper = EarlyStopper(patience=2, mode="min")
        self.assertFalse(stopper.should_stop)

        stopper.update(1.0)
        self.assertFalse(stopper.should_stop)

        stopper.update(0.5)
        self.assertFalse(stopper.should_stop)

        stopper.update(0.6)
        stopper.update(0.7)
        self.assertTrue(stopper.should_stop)

    def test_early_stopper_max_mode(self):
        """Test early stopping in max mode."""
        from tepid_h1.callbacks import EarlyStopper

        stopper = EarlyStopper(patience=2, mode="max")
        self.assertFalse(stopper.should_stop)

        stopper.update(0.1)
        self.assertFalse(stopper.should_stop)

        stopper.update(0.2)
        self.assertFalse(stopper.should_stop)

        stopper.update(0.15)
        stopper.update(0.18)
        self.assertTrue(stopper.should_stop)

    def test_early_stopper_invalid_mode(self):
        """Test early stopper with invalid mode."""
        from tepid_h1.callbacks import EarlyStopper

        with self.assertRaises(ValueError):
            EarlyStopper(mode="invalid")

    def test_early_stopper_negative_patience(self):
        """Test early stopper with negative patience."""
        from tepid_h1.callbacks import EarlyStopper

        with self.assertRaises(ValueError):
            EarlyStopper(patience=-1)


@unittest.skipIf(not TORCH_AVAILABLE, "PyTorch not installed")
class MetricsBufferTests(unittest.TestCase):
    """Test metrics buffer functionality."""

    def test_metrics_buffer_summary_empty(self):
        """Test summary with empty buffer."""
        from tepid_h1.callbacks import TrainingMetricsBuffer

        buffer = TrainingMetricsBuffer()
        summary = buffer.summary()
        self.assertEqual(summary["samples"], 0)

    def test_metrics_buffer_record(self):
        """Test recording metrics."""
        from tepid_h1.callbacks import TrainingMetricsBuffer

        buffer = TrainingMetricsBuffer()
        buffer.record(1.0, 0.5, 10.0)
        buffer.record(0.9, 0.4, 11.0)

        summary = buffer.summary()
        self.assertEqual(summary["samples"], 2)
        self.assertIn("loss_mean", summary)
        self.assertAlmostEqual(summary["loss_mean"], 0.95, places=2)

    def test_metrics_buffer_is_stable(self):
        """Test stability detection."""
        from tepid_h1.callbacks import TrainingMetricsBuffer

        buffer = TrainingMetricsBuffer()
        for _ in range(15):
            buffer.record(1.0, 0.5, 10.0)

        self.assertTrue(buffer.is_stable(tolerance=0.01))


@unittest.skipIf(not TORCH_AVAILABLE, "PyTorch not installed")
class LossTrackerTests(unittest.TestCase):
    """Test loss tracker functionality."""

    def test_loss_tracker_record(self):
        """Test recording losses."""
        from tepid_h1.callbacks import LossTracker

        tracker = LossTracker()
        tracker.record(1, 1.0)
        tracker.record(2, 0.9)
        tracker.record(3, 0.8)

        self.assertEqual(len(tracker.losses), 3)
        self.assertEqual(len(tracker.steps), 3)
        self.assertEqual(tracker.losses[-1], 0.8)

    def test_loss_tracker_property(self):
        """Test losses and steps properties."""
        from tepid_h1.callbacks import LossTracker

        tracker = LossTracker()
        self.assertEqual(tracker.losses, [])
        self.assertEqual(tracker.steps, [])


if __name__ == "__main__":
    unittest.main()
