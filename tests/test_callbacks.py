"""Tests for callbacks module."""
import unittest


class TrainingCallbackTests(unittest.TestCase):
    def test_callbacks_default_none(self):
        from tepid_h1.callbacks import TrainingCallback
        cb = TrainingCallback()
        self.assertIsNone(cb.on_step)
        self.assertIsNone(cb.on_epoch)
        self.assertIsNone(cb.on_checkpoint)
        self.assertIsNone(cb.on_error)


class TrainingMetricsBufferTests(unittest.TestCase):
    def test_record_and_summary(self):
        from tepid_h1.callbacks import TrainingMetricsBuffer
        buf = TrainingMetricsBuffer(window_size=10)
        for i in range(5):
            buf.record(loss=1.0 - i * 0.1, gradient_norm=0.5, throughput=100.0)
        summary = buf.summary()
        self.assertEqual(summary["samples"], 5)
        self.assertAlmostEqual(summary["loss_mean"], 0.8, places=5)

    def test_summary_empty(self):
        from tepid_h1.callbacks import TrainingMetricsBuffer
        buf = TrainingMetricsBuffer()
        summary = buf.summary()
        self.assertEqual(summary["samples"], 0)

    def test_is_stable_short(self):
        from tepid_h1.callbacks import TrainingMetricsBuffer
        buf = TrainingMetricsBuffer()
        self.assertFalse(buf.is_stable())

    def test_is_stable_stable(self):
        from tepid_h1.callbacks import TrainingMetricsBuffer
        buf = TrainingMetricsBuffer()
        for _ in range(15):
            buf.record(loss=1.0, gradient_norm=0.5, throughput=100.0)
        self.assertTrue(buf.is_stable(tolerance=0.1))


class EarlyStopperTests(unittest.TestCase):
    def test_init_invalid_patience(self):
        from tepid_h1.callbacks import EarlyStopper
        with self.assertRaises(ValueError):
            EarlyStopper(patience=-1)

    def test_init_invalid_mode(self):
        from tepid_h1.callbacks import EarlyStopper
        with self.assertRaises(ValueError):
            EarlyStopper(mode="invalid")

    def test_update_improvement(self):
        from tepid_h1.callbacks import EarlyStopper
        stopper = EarlyStopper(patience=3, min_delta=0.001)
        self.assertTrue(stopper.update(1.0))
        self.assertEqual(stopper.best_value, 1.0)
        self.assertFalse(stopper.should_stop)

    def test_update_no_improvement_stops(self):
        from tepid_h1.callbacks import EarlyStopper
        stopper = EarlyStopper(patience=2, min_delta=0.0)
        stopper.update(1.0)
        stopper.update(1.0)
        stopper.update(1.0)
        self.assertTrue(stopper.should_stop)


class LossTrackerTests(unittest.TestCase):
    def test_record_and_report(self):
        from tepid_h1.callbacks import LossTracker
        tracker = LossTracker()
        tracker.record(1, 2.0)
        tracker.record(2, 1.5)
        report = tracker.report()
        self.assertEqual(report["total_steps"], 2)
        self.assertAlmostEqual(report["current_loss"], 1.5)
        self.assertAlmostEqual(report["total_reduction"], 0.5)

    def test_report_empty(self):
        from tepid_h1.callbacks import LossTracker
        tracker = LossTracker()
        report = tracker.report()
        self.assertEqual(report["status"], "no_data")

    def test_convergence_rate_short(self):
        from tepid_h1.callbacks import LossTracker
        tracker = LossTracker()
        tracker.record(1, 2.0)
        self.assertIsNone(tracker.convergence_rate(window=10))


if __name__ == "__main__":
    unittest.main()