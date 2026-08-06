"""Tests for Triton Delta Memory module (requires GPU/triton)."""
import unittest
from importlib.util import find_spec

import torch

_HAS_TRITON = find_spec("triton") is not None


@unittest.skipIf(not _HAS_TRITON, "Triton not installed")
class TritonDeltaMemoryTests(unittest.TestCase):
    """Test TritonGatedDeltaMemory module with GPU."""

    def test_create_triton_delta_memory(self):
        from tepid_h1.config import TepidH1Config
        from tepid_h1.modeling.triton_delta import create_triton_delta_memory

        config = TepidH1Config.smoke()
        delta_memory = create_triton_delta_memory(config)
        self.assertIsNotNone(delta_memory)
        self.assertEqual(delta_memory.num_heads, config.num_query_heads)

    def test_initial_state(self):
        from tepid_h1.config import TepidH1Config
        from tepid_h1.modeling.triton_delta import create_triton_delta_memory

        config = TepidH1Config.smoke()
        delta_memory = create_triton_delta_memory(config)

        state = delta_memory.initial_state(batch_size=2, device=torch.device('cpu'), dtype=torch.float32)
        expected_shape = (2, config.num_query_heads, config.head_dim, config.head_dim)
        self.assertEqual(tuple(state.shape), expected_shape)
        self.assertTrue(torch.all(state == 0))

    def test_forward_cpu(self):
        from tepid_h1.config import TepidH1Config
        from tepid_h1.modeling.triton_delta import create_triton_delta_memory

        config = TepidH1Config.smoke()
        delta_memory = create_triton_delta_memory(config)
        delta_memory.eval()

        x = torch.randn(1, 4, config.hidden_size)
        output, state = delta_memory(x)
        self.assertEqual(output.shape, (1, 4, config.hidden_size))
        self.assertEqual(state.shape[0], 1)

    def test_forward_with_state(self):
        from tepid_h1.config import TepidH1Config
        from tepid_h1.modeling.triton_delta import create_triton_delta_memory

        config = TepidH1Config.smoke()
        delta_memory = create_triton_delta_memory(config)
        delta_memory.eval()

        x = torch.randn(1, 4, config.hidden_size)
        _output, state = delta_memory(x)

        x2 = torch.randn(1, 4, config.hidden_size)
        _output2, _state2 = delta_memory(x2, state=state)

    def test_prepare_delta_state_none(self):
        from tepid_h1.config import TepidH1Config
        from tepid_h1.modeling.triton_delta import create_triton_delta_memory

        config = TepidH1Config.smoke()
        delta_memory = create_triton_delta_memory(config)

        x = torch.randn(1, 4, config.hidden_size)
        state = delta_memory._prepare_delta_state(config, x, None)
        expected_shape = (1, config.num_query_heads, config.head_dim, config.head_dim)
        self.assertEqual(tuple(state.shape), expected_shape)

    def test_prepare_delta_state_valid(self):
        from tepid_h1.config import TepidH1Config
        from tepid_h1.modeling.triton_delta import create_triton_delta_memory

        config = TepidH1Config.smoke()
        delta_memory = create_triton_delta_memory(config)

        x = torch.randn(1, 4, config.hidden_size)
        state = delta_memory.initial_state(1, device=torch.device('cpu'), dtype=torch.float32)

        prepared = delta_memory._prepare_delta_state(config, x, state)
        self.assertIs(prepared, state)

    def test_prepare_delta_state_invalid_shape(self):
        from tepid_h1.config import TepidH1Config
        from tepid_h1.modeling.triton_delta import create_triton_delta_memory

        config = TepidH1Config.smoke()
        delta_memory = create_triton_delta_memory(config)

        x = torch.randn(1, 4, config.hidden_size)
        invalid_state = torch.randn(1, 1, 1, 1)

        with self.assertRaises(ValueError):
            delta_memory._prepare_delta_state(config, x, invalid_state)


if __name__ == "__main__":
    unittest.main()
