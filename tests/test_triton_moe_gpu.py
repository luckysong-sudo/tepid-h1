"""Tests for Triton MoE module (requires GPU/triton)."""
import unittest
from importlib.util import find_spec

import torch

_HAS_TRITON = find_spec("triton") is not None


@unittest.skipIf(not _HAS_TRITON, "Triton not installed")
class TritonMoETests(unittest.TestCase):
    """Test TritonRoutedMoE module with GPU."""

    def test_create_triton_moe(self):
        from tepid_h1.config import TepidH1Config
        from tepid_h1.modeling.triton_moe import create_triton_moe

        config = TepidH1Config.smoke()
        moe = create_triton_moe(config)
        self.assertIsNotNone(moe)
        self.assertEqual(moe.num_experts, config.moe_num_experts)

    def test_moe_forward(self):
        from tepid_h1.config import TepidH1Config
        from tepid_h1.modeling.triton_moe import create_triton_moe

        config = TepidH1Config.smoke()
        moe = create_triton_moe(config)
        moe.eval()

        x = torch.randn(1, 4, config.hidden_size)
        output = moe(x)
        self.assertEqual(output.shape, x.shape)

    def test_moe_router_stats(self):
        from tepid_h1.modeling.triton_moe import MoERouterStats

        counts = torch.tensor([10, 5, 8, 7])
        stats = MoERouterStats(expert_counts=counts, router_probabilities=torch.empty(0))

        report = stats.balance_report(max_load_cv=0.5)
        self.assertIn("total_assignments", report)
        self.assertTrue(report["passed"])

    def test_moe_router_stats_imbalance(self):
        from tepid_h1.modeling.triton_moe import MoERouterStats

        counts = torch.tensor([100, 1, 1, 1])
        stats = MoERouterStats(expert_counts=counts, router_probabilities=torch.empty(0))

        report = stats.balance_report(max_load_cv=0.25)
        self.assertFalse(report["passed"])

    def test_moe_router_stats_invalid_cv(self):
        from tepid_h1.modeling.triton_moe import MoERouterStats

        counts = torch.tensor([10, 5, 8, 7])
        stats = MoERouterStats(expert_counts=counts, router_probabilities=torch.empty(0))

        with self.assertRaises(ValueError):
            stats.balance_report(max_load_cv=-1)

    def test_triton_swiglu_forward(self):
        from tepid_h1.modeling.triton_moe import TritonSwiGLU

        layer = TritonSwiGLU(hidden_size=64, intermediate_size=128)
        layer.eval()

        x = torch.randn(1, 4, 64)
        output = layer(x)
        self.assertEqual(output.shape, x.shape)

    def test_expert_parallel_moe_forward(self):
        from tepid_h1.config import TepidH1Config
        from tepid_h1.modeling.triton_moe import ExpertParallelMoE

        config = TepidH1Config.smoke()
        moe = ExpertParallelMoE(config, world_size=2)
        moe.eval()

        x = torch.randn(1, 4, config.hidden_size)
        output = moe(x)
        self.assertEqual(output.shape, x.shape)

    def test_expert_parallel_moe_init(self):
        from tepid_h1.config import TepidH1Config
        from tepid_h1.modeling.triton_moe import ExpertParallelMoE

        config = TepidH1Config.smoke()
        moe = ExpertParallelMoE(config, world_size=4)

        self.assertEqual(moe.world_size, 4)
        self.assertEqual(len(moe.experts), config.moe_num_experts)


if __name__ == "__main__":
    unittest.main()
