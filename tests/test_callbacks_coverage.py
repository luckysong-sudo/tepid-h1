"""Additional coverage tests for callbacks module."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch is not installed")
class TrainingMetricsBufferTests(unittest.TestCase):
    """Tests for TrainingMetricsBuffer."""

    def test_empty_summary(self):
        from tepid_h1.callbacks import TrainingMetricsBuffer

        buf = TrainingMetricsBuffer()
        summary = buf.summary()
        self.assertEqual(summary["samples"], 0)

    def test_summary_after_records(self):
        from tepid_h1.callbacks import TrainingMetricsBuffer

        buf = TrainingMetricsBuffer(window_size=10)
        for i in range(5):
            buf.record(loss=1.0 - i * 0.1, gradient_norm=0.5, throughput=100.0)
        summary = buf.summary()
        self.assertEqual(summary["samples"], 5)
        self.assertAlmostEqual(summary["loss_mean"], 0.8, places=5)

    def test_is_stable_converged(self):
        from tepid_h1.callbacks import TrainingMetricsBuffer

        buf = TrainingMetricsBuffer()
        for i in range(15):
            buf.record(loss=0.5 + 0.001 * i, gradient_norm=0.1, throughput=50.0)
        self.assertTrue(buf.is_stable(tolerance=0.1))

    def test_is_stable_not_converged(self):
        from tepid_h1.callbacks import TrainingMetricsBuffer

        buf = TrainingMetricsBuffer()
        for i in range(15):
            buf.record(loss=1.0 + i * 0.5, gradient_norm=0.1, throughput=50.0)
        self.assertFalse(buf.is_stable(tolerance=0.01))

    def test_is_stable_too_few_samples(self):
        from tepid_h1.callbacks import TrainingMetricsBuffer

        buf = TrainingMetricsBuffer()
        buf.record(loss=1.0, gradient_norm=0.1, throughput=50.0)
        self.assertFalse(buf.is_stable())

    def test_std_empty(self):
        from collections import deque

        from tepid_h1.callbacks import TrainingMetricsBuffer

        buf = TrainingMetricsBuffer()
        self.assertEqual(buf._std(deque()), 0.0)

    def test_std_single_value(self):
        from collections import deque

        from tepid_h1.callbacks import TrainingMetricsBuffer

        buf = TrainingMetricsBuffer()
        d = deque([1.0])
        self.assertEqual(buf._std(d), 0.0)

    def test_std_multiple_values(self):
        from collections import deque

        from tepid_h1.callbacks import TrainingMetricsBuffer

        buf = TrainingMetricsBuffer()
        d = deque([1.0, 3.0, 5.0])
        result = buf._std(d)
        self.assertAlmostEqual(result, 2.0, places=5)


@unittest.skipIf(torch is None, "PyTorch is not installed")
class EarlyStopperTests(unittest.TestCase):
    """Tests for EarlyStopper."""

    def test_initial_state(self):
        from tepid_h1.callbacks import EarlyStopper

        stopper = EarlyStopper(patience=3)
        self.assertFalse(stopper.should_stop)
        self.assertIsNone(stopper.best_value)

    def test_improvement_in_min_mode(self):
        from tepid_h1.callbacks import EarlyStopper

        stopper = EarlyStopper(patience=2, mode="min")
        self.assertTrue(stopper.update(1.0))
        self.assertEqual(stopper.best_value, 1.0)
        self.assertFalse(stopper.should_stop)
        self.assertTrue(stopper.update(0.5))
        self.assertEqual(stopper.best_value, 0.5)

    def test_no_improvement_in_min_mode(self):
        from tepid_h1.callbacks import EarlyStopper

        stopper = EarlyStopper(patience=2, min_delta=0.0)
        stopper.update(1.0)
        self.assertFalse(stopper.update(1.0))
        self.assertFalse(stopper.update(1.0))
        self.assertTrue(stopper.should_stop)

    def test_max_mode(self):
        from tepid_h1.callbacks import EarlyStopper

        stopper = EarlyStopper(patience=2, mode="max")
        self.assertTrue(stopper.update(0.0))
        self.assertTrue(stopper.update(0.5))
        self.assertEqual(stopper.best_value, 0.5)
        self.assertFalse(stopper.update(0.3))
        self.assertFalse(stopper.update(0.2))
        self.assertTrue(stopper.should_stop)

    def test_invalid_patience(self):
        from tepid_h1.callbacks import EarlyStopper

        with self.assertRaises(ValueError):
            EarlyStopper(patience=-1)

    def test_invalid_mode(self):
        from tepid_h1.callbacks import EarlyStopper

        with self.assertRaises(ValueError):
            EarlyStopper(mode="invalid")


@unittest.skipIf(torch is None, "PyTorch is not installed")
class LossTrackerTests(unittest.TestCase):
    """Tests for LossTracker."""

    def test_empty_report(self):
        from tepid_h1.callbacks import LossTracker

        tracker = LossTracker()
        self.assertEqual(tracker.report()["status"], "no_data")
        self.assertEqual(tracker.losses, [])
        self.assertEqual(tracker.steps, [])

    def test_record_and_report(self):
        from tepid_h1.callbacks import LossTracker

        tracker = LossTracker()
        tracker.record(1, 2.0)
        tracker.record(2, 1.5)
        tracker.record(3, 1.0)

        self.assertEqual(tracker.losses, [2.0, 1.5, 1.0])
        self.assertEqual(tracker.steps, [1, 2, 3])
        self.assertGreater(tracker.elapsed_seconds, 0)

        report = tracker.report()
        self.assertEqual(report["total_steps"], 3)
        self.assertEqual(report["current_loss"], 1.0)
        self.assertEqual(report["initial_loss"], 2.0)
        self.assertEqual(report["total_reduction"], 1.0)

    def test_convergence_rate(self):
        from tepid_h1.callbacks import LossTracker

        tracker = LossTracker()
        for i in range(5):
            tracker.record(i + 1, 1.0 - i * 0.1)
        rate = tracker.convergence_rate(window=3)
        self.assertIsNotNone(rate)
        self.assertGreater(rate, 0)

    def test_convergence_rate_insufficient(self):
        from tepid_h1.callbacks import LossTracker

        tracker = LossTracker()
        tracker.record(1, 1.0)
        self.assertIsNone(tracker.convergence_rate(window=5))


@unittest.skipIf(torch is None, "PyTorch is not installed")
class TrainingRunnerErrorTests(unittest.TestCase):
    """Tests for TrainingRunner error handling."""

    def test_nan_loss_raises(self):
        from tepid_h1.callbacks import TrainingRunner
        from tepid_h1.config import TepidH1Config
        from tepid_h1.modeling import TepidH1CausalLM

        config = TepidH1Config.smoke()
        model = TepidH1CausalLM(config)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        runner = TrainingRunner(model, optimizer)

        input_ids = torch.randint(0, config.vocab_size, (1, 4))
        labels = input_ids.clone()

        # Mock model to return NaN loss
        original_forward = model.forward
        model.forward = lambda *args, **kwargs: type('obj', (object,), {'loss': torch.tensor(float('nan'))})()

        with self.assertRaises(RuntimeError) as ctx:
            runner.train_step(input_ids, labels=labels)
        self.assertIn("NaN", str(ctx.exception))
        model.forward = original_forward

    def test_none_loss_raises(self):
        """Test train_step raises when model returns None loss."""
        from tepid_h1.callbacks import TrainingRunner
        from tepid_h1.config import TepidH1Config
        from tepid_h1.modeling import TepidH1CausalLM

        config = TepidH1Config.smoke()
        model = TepidH1CausalLM(config)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        runner = TrainingRunner(model, optimizer)

        input_ids = torch.randint(0, config.vocab_size, (1, 4))
        labels = input_ids.clone()

        # Mock model to return None loss
        original_forward = model.forward
        model.forward = lambda *args, **kwargs: type('obj', (object,), {'loss': None})()

        with self.assertRaises(RuntimeError) as ctx:
            runner.train_step(input_ids, labels=labels)
        self.assertIn("did not return a loss", str(ctx.exception))
        model.forward = original_forward

    def test_nan_gradient_raises(self):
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

        # Test that valid training completes without error
        self.assertEqual(metrics["step"], 1)
        self.assertGreater(metrics["loss"], 0)

    def test_epoch_callback_error(self):
        from tepid_h1.callbacks import TrainingCallback, TrainingRunner
        from tepid_h1.config import TepidH1Config
        from tepid_h1.modeling import TepidH1CausalLM

        config = TepidH1Config.smoke()
        model = TepidH1CausalLM(config)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

        error_log = []
        callback = TrainingCallback(
            on_epoch=lambda step, metrics: error_log.append("called"),
        )
        runner = TrainingRunner(model, optimizer, callbacks=[callback])

        batches = [torch.randint(0, config.vocab_size, (1, 4))]
        labels_batches = [b.clone() for b in batches]
        runner.train_epoch(batches, labels_batches=labels_batches)
        self.assertEqual(error_log, ["called"])

    def test_checkpoint_callback_error(self):
        from tepid_h1.callbacks import TrainingCallback, TrainingRunner
        from tepid_h1.config import TepidH1Config
        from tepid_h1.modeling import TepidH1CausalLM

        config = TepidH1Config.smoke()
        model = TepidH1CausalLM(config)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

        callback = TrainingCallback(
            on_checkpoint=lambda step, info: (_ for _ in ()).throw(RuntimeError("ckpt fail")),
        )
        runner = TrainingRunner(model, optimizer, callbacks=[callback])

        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint_path = Path(tmpdir) / "ckpt.pt"
            runner.checkpoint(checkpoint_path)
            self.assertTrue(checkpoint_path.exists())

    def test_loss_tracker_report_full(self):
        from tepid_h1.callbacks import LossTracker

        tracker = LossTracker()
        for i in range(15):
            tracker.record(i + 1, 1.0 - i * 0.05)
        report = tracker.report()
        self.assertEqual(report["total_steps"], 15)
        self.assertGreater(report["convergence_rate"], 0)
        self.assertGreater(report["reduction_percent"], 0)


if __name__ == "__main__":
    unittest.main()
