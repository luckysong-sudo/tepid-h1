"""Additional tests for configuration validation."""
import unittest

from tepid_h1.config import TepidH1Config


class ConfigValidationTests(unittest.TestCase):
    def test_invalid_num_layers(self):
        with self.assertRaises(ValueError):
            TepidH1Config(
                vocab_size=1024,
                hidden_size=64,
                num_layers=7,  # must be multiple of 8
                num_query_heads=4,
                num_kv_heads=2,
                head_dim=16,
                local_window=32,
                dense_intermediate_size=128,
                moe_num_experts=4,
                moe_top_k=2,
                moe_expert_intermediate_size=64,
                moe_shared_intermediate_size=128,
                max_position_embeddings=256,
            )

    def test_hidden_size_mismatch(self):
        with self.assertRaises(ValueError):
            TepidH1Config(
                vocab_size=1024,
                hidden_size=65,  # must equal num_query_heads * head_dim
                num_layers=8,
                num_query_heads=4,
                num_kv_heads=2,
                head_dim=16,  # 4 * 16 = 64 != 65
                local_window=32,
                dense_intermediate_size=128,
                moe_num_experts=4,
                moe_top_k=2,
                moe_expert_intermediate_size=64,
                moe_shared_intermediate_size=128,
                max_position_embeddings=256,
            )

    def test_invalid_kv_heads_division(self):
        with self.assertRaises(ValueError):
            TepidH1Config(
                vocab_size=1024,
                hidden_size=64,
                num_layers=8,
                num_query_heads=5,  # not divisible by num_kv_heads=2
                num_kv_heads=2,
                head_dim=16,
                local_window=32,
                dense_intermediate_size=128,
                moe_num_experts=4,
                moe_top_k=2,
                moe_expert_intermediate_size=64,
                moe_shared_intermediate_size=128,
                max_position_embeddings=256,
            )

    def test_odd_head_dim(self):
        with self.assertRaises(ValueError):
            TepidH1Config(
                vocab_size=1024,
                hidden_size=64,
                num_layers=8,
                num_query_heads=4,
                num_kv_heads=2,
                head_dim=15,  # must be even for rotary
                local_window=32,
                dense_intermediate_size=128,
                moe_num_experts=4,
                moe_top_k=2,
                moe_expert_intermediate_size=64,
                moe_shared_intermediate_size=128,
                max_position_embeddings=256,
            )

    def test_invalid_moe_top_k(self):
        with self.assertRaises(ValueError):
            TepidH1Config(
                vocab_size=1024,
                hidden_size=64,
                num_layers=8,
                num_query_heads=4,
                num_kv_heads=2,
                head_dim=16,
                local_window=32,
                dense_intermediate_size=128,
                moe_num_experts=4,
                moe_top_k=5,  # must be <= moe_num_experts
                moe_expert_intermediate_size=64,
                moe_shared_intermediate_size=128,
                max_position_embeddings=256,
            )

    def test_local_window_zero(self):
        with self.assertRaises(ValueError):
            TepidH1Config(
                vocab_size=1024,
                hidden_size=64,
                num_layers=8,
                num_query_heads=4,
                num_kv_heads=2,
                head_dim=16,
                local_window=0,  # must be positive
                dense_intermediate_size=128,
                moe_num_experts=4,
                moe_top_k=2,
                moe_expert_intermediate_size=64,
                moe_shared_intermediate_size=128,
                max_position_embeddings=256,
            )

    def test_max_position小于local_window(self):
        with self.assertRaises(ValueError):
            TepidH1Config(
                vocab_size=1024,
                hidden_size=64,
                num_layers=8,
                num_query_heads=4,
                num_kv_heads=2,
                head_dim=16,
                local_window=128,
                dense_intermediate_size=128,
                moe_num_experts=4,
                moe_top_k=2,
                moe_expert_intermediate_size=64,
                moe_shared_intermediate_size=128,
                max_position_embeddings=64,  # must be >= local_window
            )

    def test_layer_plan_generation(self):
        config = TepidH1Config.prototype()
        plan = config.layer_plan
        self.assertEqual(len(plan), 8)
        # Check that macro blocks are assigned correctly
        self.assertEqual(plan[0].macro_block, 0)
        self.assertEqual(plan[7].macro_block, 0)
        # Check sequence and channel assignments
        self.assertEqual(plan[0].sequence.value, "delta")
        self.assertEqual(plan[0].channel.value, "dense")

    def test_module_counts(self):
        config = TepidH1Config.prototype()
        counts = config.module_counts()
        self.assertEqual(counts["delta"], 5)
        self.assertEqual(counts["local_attention"], 2)
        self.assertEqual(counts["global_sparse_attention"], 1)
        self.assertEqual(counts["dense"], 6)
        self.assertEqual(counts["moe"], 2)

    def test_to_dict_roundtrip(self):
        config = TepidH1Config.prototype()
        d = config.to_dict()
        restored = TepidH1Config(**d)
        self.assertEqual(restored.hidden_size, config.hidden_size)
        self.assertEqual(restored.num_layers, config.num_layers)


if __name__ == "__main__":
    unittest.main()