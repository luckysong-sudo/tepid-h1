"""Tests for metrics module."""
import unittest


class MetricBucketTests(unittest.TestCase):
    def test_add_and_count(self):
        from tepid_h1.metrics import MetricBucket
        bucket = MetricBucket(window_size=5)
        for i in range(3):
            bucket.add(float(i))
        self.assertEqual(bucket.count, 3)

    def test_mean(self):
        from tepid_h1.metrics import MetricBucket
        bucket = MetricBucket()
        bucket.add(10.0)
        bucket.add(20.0)
        bucket.add(30.0)
        self.assertAlmostEqual(bucket.mean, 20.0)

    def test_min_max(self):
        from tepid_h1.metrics import MetricBucket
        bucket = MetricBucket()
        bucket.add(5.0)
        bucket.add(1.0)
        bucket.add(10.0)
        self.assertAlmostEqual(bucket.min_value, 1.0)
        self.assertAlmostEqual(bucket.max_value, 10.0)

    def test_to_dict(self):
        from tepid_h1.metrics import MetricBucket
        bucket = MetricBucket()
        bucket.add(1.0)
        bucket.add(2.0)
        d = bucket.to_dict()
        self.assertEqual(d["count"], 2)
        self.assertEqual(d["mean"], 1.5)

    def test_window_size_limit(self):
        from tepid_h1.metrics import MetricBucket
        bucket = MetricBucket(window_size=3)
        for i in range(5):
            bucket.add(float(i))
        self.assertEqual(bucket.count, 3)
        self.assertAlmostEqual(bucket.mean, 3.0)  # avg of 2, 3, 4


class TrainingMetricsTests(unittest.TestCase):
    def test_record_step(self):
        from tepid_h1.metrics import TrainingMetrics
        metrics = TrainingMetrics()
        metrics.record_step(loss=1.0, gradient_norm=0.5, learning_rate=1e-3, throughput=100.0)
        summary = metrics.summary()
        self.assertEqual(summary["loss"]["count"], 1)
        self.assertEqual(summary["gradient_norm"]["count"], 1)
        self.assertEqual(summary["learning_rate"]["count"], 1)
        self.assertEqual(summary["throughput"]["count"], 1)

    def test_record_step_without_throughput(self):
        from tepid_h1.metrics import TrainingMetrics
        metrics = TrainingMetrics()
        metrics.record_step(loss=1.0, gradient_norm=0.5, learning_rate=1e-3)
        summary = metrics.summary()
        self.assertEqual(summary["throughput"], None)

    def test_empty_summary(self):
        from tepid_h1.metrics import TrainingMetrics
        metrics = TrainingMetrics()
        summary = metrics.summary()
        self.assertEqual(summary["loss"]["count"], 0)
        self.assertEqual(summary["loss"]["mean"], 0.0)


if __name__ == "__main__":
    unittest.main()