"""Tests for config validation edge cases."""

import unittest

from tepid_h1.config import TepidH1Config


class TestConfigValidation(unittest.TestCase):
    """Tests for config validation edge cases."""

    def test_dropout_zero_valid(self):
        """Test that dropout=0 is valid."""
        config = TepidH1Config(
            vocab_size=1000,
            num_layers=8,
            hidden_size=64,
            num_query_heads=8,
            num_kv_heads=8,
            head_dim=8,
            local_window=256,
            dense_intermediate_size=256,
            moe_num_experts=4,
            moe_top_k=2,
            moe_expert_intermediate_size=64,
            moe_shared_intermediate_size=64,
            max_position_embeddings=2048,
            dropout=0.0,
        )
        self.assertEqual(config.dropout, 0.0)

    def test_dropout_boundary(self):
        """Test that dropout=1.0 is invalid."""
        with self.assertRaises(ValueError) as ctx:
            TepidH1Config(
                vocab_size=1000,
                num_layers=8,
                hidden_size=64,
                num_query_heads=8,
                num_kv_heads=8,
                head_dim=8,
                local_window=256,
                dense_intermediate_size=256,
                moe_num_experts=4,
                moe_top_k=2,
                moe_expert_intermediate_size=64,
                moe_shared_intermediate_size=64,
                max_position_embeddings=2048,
                dropout=1.0,
            )
        self.assertIn("dropout", str(ctx.exception))

    def test_layer_plan_computed_correctly(self):
        """Test that layer_plan property returns correct values."""
        config = TepidH1Config(
            vocab_size=1000,
            num_layers=8,
            hidden_size=64,
            num_query_heads=8,
            num_kv_heads=8,
            head_dim=8,
            local_window=256,
            dense_intermediate_size=256,
            moe_num_experts=4,
            moe_top_k=2,
            moe_expert_intermediate_size=64,
            moe_shared_intermediate_size=64,
            max_position_embeddings=2048,
            dropout=0.0,
        )
        plan = config.layer_plan
        self.assertEqual(len(plan), 8)
        for i, spec in enumerate(plan):
            self.assertEqual(spec.index, i)
            self.assertEqual(spec.macro_block, i // 8)

    def test_layer_plan_multiple_macro_blocks(self):
        """Test layer_plan with more than one macro block."""
        config = TepidH1Config(
            vocab_size=1000,
            num_layers=16,
            hidden_size=64,
            num_query_heads=8,
            num_kv_heads=8,
            head_dim=8,
            local_window=256,
            dense_intermediate_size=256,
            moe_num_experts=4,
            moe_top_k=2,
            moe_expert_intermediate_size=64,
            moe_shared_intermediate_size=64,
            max_position_embeddings=2048,
            dropout=0.0,
        )
        plan = config.layer_plan
        self.assertEqual(len(plan), 16)
        self.assertEqual(plan[0].macro_block, 0)
        self.assertEqual(plan[7].macro_block, 0)
        self.assertEqual(plan[8].macro_block, 1)
        self.assertEqual(plan[15].macro_block, 1)

    def test_invalid_num_layers(self):
        """Test that invalid num_layers raises error."""
        with self.assertRaises(ValueError):
            TepidH1Config(
                vocab_size=1000,
                num_layers=7,  # Not a multiple of 8
                hidden_size=64,
                num_query_heads=8,
                num_kv_heads=8,
                head_dim=8,
                local_window=256,
                dense_intermediate_size=256,
                moe_num_experts=4,
                moe_top_k=2,
                moe_expert_intermediate_size=64,
                moe_shared_intermediate_size=64,
                max_position_embeddings=2048,
                dropout=0.0,
            )

    def test_module_counts(self):
        """Test module_counts returns correct counts."""
        config = TepidH1Config(
            vocab_size=1000,
            num_layers=8,
            hidden_size=64,
            num_query_heads=8,
            num_kv_heads=8,
            head_dim=8,
            local_window=256,
            dense_intermediate_size=256,
            moe_num_experts=4,
            moe_top_k=2,
            moe_expert_intermediate_size=64,
            moe_shared_intermediate_size=64,
            max_position_embeddings=2048,
            dropout=0.0,
        )
        counts = config.module_counts()
        # Counts both sequence and channel types
        # MACRO_PATTERN: DELTA(5), LOCAL_ATTENTION(2), GLOBAL_SPARSE_ATTENTION(1)
        #               DENSE(6), MOE(2)
        self.assertEqual(counts["delta"], 5)
        self.assertEqual(counts["local_attention"], 2)
        self.assertEqual(counts["global_sparse_attention"], 1)
        self.assertEqual(counts["dense"], 6)
        self.assertEqual(counts["moe"], 2)


if __name__ == "__main__":
    unittest.main()
