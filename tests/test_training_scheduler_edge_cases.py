"""Tests for training scheduler edge cases."""
import math
import unittest

try:
    import torch
    HAS_TORCH = True
except ImportError:
    torch = None
    HAS_TORCH = False


@unittest.skipIf(not HAS_TORCH, "PyTorch is not installed")
class TestTrainingSchedulerEdgeCases(unittest.TestCase):
    """Tests for training scheduler edge cases."""

    def test_scheduler_step_raises_when_complete(self):
        """Test that step raises when scheduler is complete."""
        from tepid_h1.training import WarmupCosineScheduler

        model = torch.nn.Linear(4, 4)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        scheduler = WarmupCosineScheduler(optimizer, warmup_steps=0, total_steps=1)
        # After init, completed_steps=1 which equals total_steps
        # Next step should raise because completed_steps >= total_steps
        scheduler.step()  # This should succeed (1 -> 2)
        with self.assertRaisesRegex(ValueError, "already complete"):
            scheduler.step()  # This should raise (2 >= 1)

    def test_load_state_dict_invalid_completed_steps(self):
        """Test load_state_dict with invalid completed_steps."""
        from tepid_h1.training import WarmupCosineScheduler

        model = torch.nn.Linear(4, 4)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        scheduler = WarmupCosineScheduler(optimizer, warmup_steps=0, total_steps=10)
        payload = {
            "schema_version": 1,
            "warmup_steps": 0,
            "total_steps": 10,
            "min_lr_ratio": 0.1,
            "base_lrs": [0.01],
            "completed_steps": 20,  # Exceeds total_steps
        }
        with self.assertRaisesRegex(ValueError, "checkpoint scheduler step is invalid"):
            scheduler.load_state_dict(payload)

    def test_load_state_dict_bool_completed_steps(self):
        """Test load_state_dict with bool completed_steps."""
        from tepid_h1.training import WarmupCosineScheduler

        model = torch.nn.Linear(4, 4)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        scheduler = WarmupCosineScheduler(optimizer, warmup_steps=0, total_steps=10)
        payload = {
            "schema_version": 1,
            "warmup_steps": 0,
            "total_steps": 10,
            "min_lr_ratio": 0.1,
            "base_lrs": [0.01],
            "completed_steps": True,  # Bool should be rejected
        }
        with self.assertRaisesRegex(ValueError, "checkpoint scheduler step is invalid"):
            scheduler.load_state_dict(payload)

    def test_load_state_dict_missing_fields(self):
        """Test load_state_dict with missing fields."""
        from tepid_h1.training import WarmupCosineScheduler

        model = torch.nn.Linear(4, 4)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        scheduler = WarmupCosineScheduler(optimizer, warmup_steps=0, total_steps=10)
        payload = {
            "schema_version": 1,
        }
        with self.assertRaisesRegex(ValueError, "checkpoint learning-rate schedule does not match"):
            scheduler.load_state_dict(payload)

    def test_factor_warmup_phase(self):
        """Test _factor during warmup phase."""
        from tepid_h1.training import WarmupCosineScheduler

        model = torch.nn.Linear(4, 4)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        scheduler = WarmupCosineScheduler(optimizer, warmup_steps=10, total_steps=20)
        factor = scheduler._factor(5)
        self.assertAlmostEqual(factor, 6 / 10, places=5)

    def test_factor_decay_phase(self):
        """Test _factor during decay phase."""
        from tepid_h1.training import WarmupCosineScheduler

        model = torch.nn.Linear(4, 4)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        scheduler = WarmupCosineScheduler(optimizer, warmup_steps=10, total_steps=20, min_lr_ratio=0.1)
        factor = scheduler._factor(15)
        # progress = (15 - 10) / (20 - 10 - 1) = 5/9
        # cosine = 0.5 * (1 + cos(pi * 5/9))
        # result = 0.1 + 0.9 * cosine
        progress = (15 - 10) / (20 - 10 - 1)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        expected = 0.1 + (1.0 - 0.1) * cosine
        self.assertAlmostEqual(factor, expected, places=5)

    def test_factor_past_total_steps(self):
        """Test _factor past total steps."""
        from tepid_h1.training import WarmupCosineScheduler

        model = torch.nn.Linear(4, 4)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        scheduler = WarmupCosineScheduler(optimizer, warmup_steps=10, total_steps=20)
        factor = scheduler._factor(25)
        self.assertAlmostEqual(factor, scheduler.min_lr_ratio, places=5)
