"""Tests for Triton Attention module (requires GPU/triton)."""
import unittest
from importlib.util import find_spec

import torch

_HAS_TRITON = find_spec("triton") is not None


@unittest.skipIf(not _HAS_TRITON, "Triton not installed")
class TritonAttentionTests(unittest.TestCase):
    """Test TritonGQAAttention module with GPU."""

    def test_create_triton_gqa_attention(self):
        from tepid_h1.config import TepidH1Config
        from tepid_h1.modeling.triton_attention import create_triton_gqa_attention

        config = TepidH1Config.smoke()
        attention = create_triton_gqa_attention(config)
        self.assertIsNotNone(attention)

    def test_attention_state_dataclass(self):
        from tepid_h1.modeling.triton_attention import AttentionState

        key = torch.randn(1, 4, 8, 64)
        value = torch.randn(1, 4, 8, 64)
        state = AttentionState(key=key, value=value, tokens_seen=10)
        self.assertEqual(state.tokens_seen, 10)

    def test_attention_forward_cpu(self):
        from tepid_h1.config import TepidH1Config
        from tepid_h1.modeling.triton_attention import create_triton_gqa_attention

        config = TepidH1Config.smoke()
        config.num_query_heads = 4
        config.num_kv_heads = 4
        config.head_dim = 64
        config.hidden_size = 256
        config.dropout = 0.0
        config.max_position_embeddings = 512
        config.rotary_theta = 10000.0

        attention = create_triton_gqa_attention(config)
        attention.eval()

        x = torch.randn(1, 4, config.hidden_size)
        output, state = attention(x)
        self.assertEqual(output.shape, x.shape)
        self.assertEqual(state.tokens_seen, 4)

    def test_attention_forward_with_state(self):
        from tepid_h1.config import TepidH1Config
        from tepid_h1.modeling.triton_attention import create_triton_gqa_attention

        config = TepidH1Config.smoke()
        config.num_query_heads = 4
        config.num_kv_heads = 4
        config.head_dim = 64
        config.hidden_size = 256
        config.dropout = 0.0
        config.max_position_embeddings = 512
        config.rotary_theta = 10000.0

        attention = create_triton_gqa_attention(config)
        attention.eval()

        x = torch.randn(1, 4, config.hidden_size)
        _output, state = attention(x)

        x2 = torch.randn(1, 4, config.hidden_size)
        _output2, state2 = attention(x2, state=state)
        self.assertEqual(state2.tokens_seen, 8)

    def test_attention_local_window(self):
        from tepid_h1.config import TepidH1Config
        from tepid_h1.modeling.triton_attention import create_triton_gqa_attention

        config = TepidH1Config.smoke()
        config.num_query_heads = 4
        config.num_kv_heads = 4
        config.head_dim = 64
        config.hidden_size = 256
        config.dropout = 0.0
        config.max_position_embeddings = 512
        config.rotary_theta = 10000.0

        attention = create_triton_gqa_attention(config, local_window=8)
        self.assertEqual(attention.local_window, 8)

        x = torch.randn(1, 4, config.hidden_size)
        output, state = attention(x)
        self.assertEqual(output.shape, x.shape)
        self.assertEqual(state.key.shape[2], 7)

    def test_attention_position_limit(self):
        from tepid_h1.config import TepidH1Config
        from tepid_h1.modeling.triton_attention import create_triton_gqa_attention

        config = TepidH1Config.smoke()
        config.num_query_heads = 4
        config.num_kv_heads = 4
        config.head_dim = 64
        config.hidden_size = 256
        config.dropout = 0.0
        config.max_position_embeddings = 10
        config.rotary_theta = 10000.0

        attention = create_triton_gqa_attention(config)
        attention.eval()

        x = torch.randn(1, 5, config.hidden_size)
        _, state = attention(x)

        x2 = torch.randn(1, 6, config.hidden_size)
        with self.assertRaises(RuntimeError):
            attention(x2, state=state)

    def test_attention_rotary_encoding(self):
        from tepid_h1.config import TepidH1Config
        from tepid_h1.modeling.triton_attention import create_triton_gqa_attention

        config = TepidH1Config.smoke()
        config.num_query_heads = 4
        config.num_kv_heads = 4
        config.head_dim = 64
        config.hidden_size = 256
        config.dropout = 0.0
        config.max_position_embeddings = 512
        config.rotary_theta = 10000.0

        attention = create_triton_gqa_attention(config)

        x = torch.randn(1, 4, config.num_query_heads, config.head_dim)
        rotated = attention._apply_rotary(x, position_offset=0)
        self.assertEqual(rotated.shape, x.shape)

    def test_attention_shape_method(self):
        from tepid_h1.config import TepidH1Config
        from tepid_h1.modeling.triton_attention import create_triton_gqa_attention

        config = TepidH1Config.smoke()
        config.num_query_heads = 4
        config.head_dim = 64
        config.hidden_size = 256

        attention = create_triton_gqa_attention(config)

        x = torch.randn(1, 4, config.hidden_size)
        shaped = attention._shape(x, config.num_query_heads)
        self.assertEqual(shaped.shape, (1, 4, 4, 64))


if __name__ == "__main__":
    unittest.main()
