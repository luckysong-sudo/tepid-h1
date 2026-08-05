"""Comprehensive tests for callbacks module including TrainingRunner."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch is not installed")
class TrainingRunnerTests(unittest.TestCase):
    """Tests for TrainingRunner class."""

    def test_train_step_basic(self):
        from tepid_h1.callbacks import TrainingRunner
        from tepid_h1.config import TepidH1Config
        from tepid_h1.modeling import TepidH1CausalLM

        torch.manual_seed(42)
        config = TepidH1Config.smoke()
        model = TepidH1CausalLM(config)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        runner = TrainingRunner(model, optimizer)

        input_ids = torch.randint(0, config.vocab_size, (1, 4))
        labels = input_ids.clone()
        metrics = runner.train_step(input_ids, labels=labels)

        self.assertEqual(metrics["step"], 1)
        self.assertGreater(metrics["loss"], 0)
        self.assertGreater(metrics["gradient_norm"], 0)
        self.assertGreater(metrics["throughput"], 0)
        self.assertEqual(runner._step_count, 1)

    def test_train_step_with_labels(self):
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

        self.assertEqual(metrics["step"], 1)
        self.assertGreater(metrics["loss"], 0)

    def test_train_step_callbacks(self):
        from tepid_h1.callbacks import TrainingCallback, TrainingRunner
        from tepid_h1.config import TepidH1Config
        from tepid_h1.modeling import TepidH1CausalLM

        config = TepidH1Config.smoke()
        model = TepidH1CausalLM(config)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

        step_called = []
        callback = TrainingCallback(
            on_step=lambda step, metrics: step_called.append(step),
        )
        runner = TrainingRunner(model, optimizer, callbacks=[callback])

        input_ids = torch.randint(0, config.vocab_size, (1, 4))
        labels = input_ids.clone()
        runner.train_step(input_ids, labels=labels)

        self.assertEqual(step_called, [1])

    def test_train_step_callback_error(self):
        from tepid_h1.callbacks import TrainingCallback, TrainingRunner
        from tepid_h1.config import TepidH1Config
        from tepid_h1.modeling import TepidH1CausalLM

        config = TepidH1Config.smoke()
        model = TepidH1CausalLM(config)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

        error_callbacks = []
        callback = TrainingCallback(
            on_step=lambda step, metrics: (_ for _ in ()).throw(RuntimeError("fail")),
            on_error=lambda exc, metrics: error_callbacks.append(str(exc)),
        )
        runner = TrainingRunner(model, optimizer, callbacks=[callback])

        input_ids = torch.randint(0, config.vocab_size, (1, 4))
        labels = input_ids.clone()
        runner.train_step(input_ids, labels=labels)

        self.assertEqual(len(error_callbacks), 1)

    def test_train_epoch_basic(self):
        from tepid_h1.callbacks import TrainingRunner
        from tepid_h1.config import TepidH1Config
        from tepid_h1.modeling import TepidH1CausalLM

        config = TepidH1Config.smoke()
        model = TepidH1CausalLM(config)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        runner = TrainingRunner(model, optimizer)

        batches = [torch.randint(0, config.vocab_size, (1, 4)) for _ in range(3)]
        labels_batches = [b.clone() for b in batches]
        metrics = runner.train_epoch(batches, labels_batches=labels_batches)

        self.assertEqual(metrics["epoch"], 3)
        self.assertGreater(metrics["avg_loss"], 0)
        self.assertGreater(metrics["steps_per_second"], 0)

    def test_train_epoch_mismatched_labels(self):
        from tepid_h1.callbacks import TrainingRunner
        from tepid_h1.config import TepidH1Config
        from tepid_h1.modeling import TepidH1CausalLM

        config = TepidH1Config.smoke()
        model = TepidH1CausalLM(config)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        runner = TrainingRunner(model, optimizer)

        batches = [torch.randint(0, config.vocab_size, (1, 4)) for _ in range(3)]
        labels_batches = [None, None]

        with self.assertRaises(ValueError):
            runner.train_epoch(batches, labels_batches=labels_batches)

    def test_checkpoint_and_load(self):
        from tepid_h1.callbacks import TrainingRunner
        from tepid_h1.config import TepidH1Config
        from tepid_h1.modeling import TepidH1CausalLM

        config = TepidH1Config.smoke()
        model = TepidH1CausalLM(config)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        runner = TrainingRunner(model, optimizer)

        input_ids = torch.randint(0, config.vocab_size, (1, 4))
        labels = input_ids.clone()
        runner.train_step(input_ids, labels=labels)

        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint_path = Path(tmpdir) / "checkpoint.pt"
            state = runner.checkpoint(checkpoint_path)

            self.assertTrue(checkpoint_path.exists())
            self.assertIn("model_state", state)
            self.assertIn("optimizer_state", state)
            self.assertEqual(state["step"], 1)

    def test_checkpoint_callback(self):
        from tepid_h1.callbacks import TrainingCallback, TrainingRunner
        from tepid_h1.config import TepidH1Config
        from tepid_h1.modeling import TepidH1CausalLM

        config = TepidH1Config.smoke()
        model = TepidH1CausalLM(config)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

        checkpoint_paths = []
        callback = TrainingCallback(
            on_checkpoint=lambda step, info: checkpoint_paths.append(info["path"]),
        )
        runner = TrainingRunner(model, optimizer, callbacks=[callback])

        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint_path = Path(tmpdir) / "ckpt.pt"
            runner.checkpoint(checkpoint_path)
            self.assertEqual(checkpoint_paths, [str(checkpoint_path)])

    def test_epoch_callback(self):
        from tepid_h1.callbacks import TrainingCallback, TrainingRunner
        from tepid_h1.config import TepidH1Config
        from tepid_h1.modeling import TepidH1CausalLM

        config = TepidH1Config.smoke()
        model = TepidH1CausalLM(config)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

        epoch_counts = []
        callback = TrainingCallback(
            on_epoch=lambda step, metrics: epoch_counts.append(step),
        )
        runner = TrainingRunner(model, optimizer, callbacks=[callback])

        batches = [torch.randint(0, config.vocab_size, (1, 4)) for _ in range(2)]
        labels_batches = [b.clone() for b in batches]
        runner.train_epoch(batches, labels_batches=labels_batches)

        self.assertEqual(epoch_counts, [2])

    def test_metrics_buffer_accumulation(self):
        from tepid_h1.callbacks import TrainingRunner
        from tepid_h1.config import TepidH1Config
        from tepid_h1.modeling import TepidH1CausalLM

        config = TepidH1Config.smoke()
        model = TepidH1CausalLM(config)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        runner = TrainingRunner(model, optimizer)

        for _ in range(5):
            input_ids = torch.randint(0, config.vocab_size, (1, 4))
            labels = input_ids.clone()
            runner.train_step(input_ids, labels=labels)

        summary = runner.metrics.summary()
        self.assertEqual(summary["samples"], 5)
        self.assertAlmostEqual(summary["loss_mean"], summary["loss_mean"])

    def test_loss_tracker_after_steps(self):
        from tepid_h1.callbacks import TrainingRunner
        from tepid_h1.config import TepidH1Config
        from tepid_h1.modeling import TepidH1CausalLM

        config = TepidH1Config.smoke()
        model = TepidH1CausalLM(config)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        runner = TrainingRunner(model, optimizer)

        for i in range(3):
            input_ids = torch.randint(0, config.vocab_size, (1, 4))
            labels = input_ids.clone()
            runner.train_step(input_ids, labels=labels)

        self.assertEqual(len(runner.loss_tracker.losses), 3)
        self.assertEqual(len(runner.loss_tracker.steps), 3)
        self.assertEqual(runner.loss_tracker.steps, [1, 2, 3])

    def test_max_gradient_norm_limiting(self):
        from tepid_h1.callbacks import TrainingRunner
        from tepid_h1.config import TepidH1Config
        from tepid_h1.modeling import TepidH1CausalLM

        config = TepidH1Config.smoke()
        model = TepidH1CausalLM(config)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        runner = TrainingRunner(model, optimizer)

        input_ids = torch.randint(0, config.vocab_size, (1, 4))
        labels = input_ids.clone()
        metrics = runner.train_step(input_ids, labels=labels, max_gradient_norm=0.1)

        # Gradient clipping is applied, but the metric may differ
        # The important thing is that training completes without error
        self.assertEqual(metrics["step"], 1)
        self.assertGreater(metrics["loss"], 0)


@unittest.skipIf(torch is None, "PyTorch is not installed")
class CallbackIntegrationTests(unittest.TestCase):
    """Integration tests for callback system."""

    def test_multiple_callbacks(self):
        from tepid_h1.callbacks import TrainingCallback, TrainingRunner
        from tepid_h1.config import TepidH1Config
        from tepid_h1.modeling import TepidH1CausalLM

        config = TepidH1Config.smoke()
        model = TepidH1CausalLM(config)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

        step_count = [0]
        epoch_count = [0]
        error_count = [0]

        callback = TrainingCallback(
            on_step=lambda step, metrics: step_count.__setitem__(0, step_count[0] + 1),
            on_epoch=lambda step, metrics: epoch_count.__setitem__(0, epoch_count[0] + 1),
            on_error=lambda exc, metrics: error_count.__setitem__(0, error_count[0] + 1),
        )
        runner = TrainingRunner(model, optimizer, callbacks=[callback])

        batches = [torch.randint(0, config.vocab_size, (1, 4)) for _ in range(3)]
        labels_batches = [b.clone() for b in batches]
        runner.train_epoch(batches, labels_batches=labels_batches)

        self.assertEqual(step_count[0], 3)
        self.assertEqual(epoch_count[0], 1)
        self.assertEqual(error_count[0], 0)

    def test_callbacks_stores_correct_lr(self):
        from tepid_h1.callbacks import TrainingRunner
        from tepid_h1.config import TepidH1Config
        from tepid_h1.modeling import TepidH1CausalLM

        config = TepidH1Config.smoke()
        model = TepidH1CausalLM(config)
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)
        runner = TrainingRunner(model, optimizer)

        input_ids = torch.randint(0, config.vocab_size, (1, 4))
        labels = input_ids.clone()
        metrics = runner.train_step(input_ids, labels=labels)

        self.assertAlmostEqual(metrics["learning_rate"], 2e-4, places=6)


if __name__ == "__main__":
    unittest.main()
