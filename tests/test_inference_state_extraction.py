"""Tests for inference module missing coverage lines."""
import unittest

try:
    import torch
    HAS_TORCH = True
except ImportError:
    torch = None
    HAS_TORCH = False


@unittest.skipIf(not HAS_TORCH, "PyTorch is not installed")
class InferenceStateExtractionTests(unittest.TestCase):
    """Test _extract_delta_states and _extract_attention_states."""

    def test_extract_delta_states_with_none(self):
        from dataclasses import dataclass

        from tepid_h1.inference import _extract_delta_states

        @dataclass
        class MockOutput:
            delta_states = None

        result = _extract_delta_states(MockOutput())
        self.assertIsNone(result)

    def test_extract_delta_states_with_tuple(self):
        from dataclasses import dataclass

        from tepid_h1.inference import _extract_delta_states

        @dataclass
        class MockOutput:
            delta_states = (torch.randn(1, 2, 4, 8),)

        result = _extract_delta_states(MockOutput())
        self.assertIsNotNone(result)
        self.assertEqual(len(result), 1)

    def test_extract_attention_states_with_none(self):
        from dataclasses import dataclass

        from tepid_h1.inference import _extract_attention_states

        @dataclass
        class MockOutput:
            attention_states = None

        result = _extract_attention_states(MockOutput())
        self.assertIsNone(result)

    def test_extract_attention_states_with_tuple(self):
        from dataclasses import dataclass

        from tepid_h1.inference import AttentionState, _extract_attention_states

        @dataclass
        class MockOutput:
            attention_states = (
                AttentionState(
                    key=torch.randn(1, 2, 3, 8),
                    value=torch.randn(1, 2, 3, 8),
                    tokens_seen=5,
                ),
            )

        result = _extract_attention_states(MockOutput())
        self.assertIsNotNone(result)
        self.assertEqual(len(result), 1)
        self.assertIsInstance(result[0], AttentionState)


@unittest.skipIf(not HAS_TORCH, "PyTorch is not installed")
class InferenceInputTests(unittest.TestCase):
    """Test 1D input handling in generate()."""

    def test_generate_with_1d_input(self):
        from tepid_h1.config import TepidH1Config
        from tepid_h1.inference import InferenceEngine
        from tepid_h1.modeling import TepidH1CausalLM

        config = TepidH1Config.smoke()
        model = TepidH1CausalLM(config)
        engine = InferenceEngine(model, config)

        # 1D input should be expanded to 2D
        input_ids = torch.randint(0, config.vocab_size, (4,))
        self.assertEqual(input_ids.ndim, 1)

        generated_ids, metadata = engine.generate(input_ids, max_new_tokens=2)

        # Should be 2D after expansion
        self.assertEqual(generated_ids.ndim, 2)
        self.assertEqual(generated_ids.shape[0], 1)  # batch_size=1
        self.assertEqual(metadata["output_length"], 6)  # 4 + 2


@unittest.skipIf(not HAS_TORCH, "PyTorch is not installed")
class InferenceSamplingTests(unittest.TestCase):
    """Test sampling edge cases."""

    def test_sample_with_temperature_zero(self):
        """Test sampling with temperature very close to zero (argmax behavior)."""
        from tepid_h1.config import TepidH1Config
        from tepid_h1.inference import InferenceEngine
        from tepid_h1.modeling import TepidH1CausalLM

        config = TepidH1Config.smoke()
        model = TepidH1CausalLM(config)
        engine = InferenceEngine(model, config)

        input_ids = torch.randint(0, config.vocab_size, (1, 4))
        # Use very low temperature for deterministic sampling
        generated_ids, _ = engine.generate(input_ids, max_new_tokens=2, temperature=0.001)

        self.assertEqual(generated_ids.shape[0], 1)
        self.assertEqual(generated_ids.shape[1], 6)


@unittest.skipIf(not HAS_TORCH, "PyTorch is not installed")
class InferenceEOSTests(unittest.TestCase):
    """Test EOS handling in generate()."""

    def test_generate_with_eos_token(self):
        from tepid_h1.config import TepidH1Config
        from tepid_h1.inference import InferenceEngine
        from tepid_h1.modeling import TepidH1CausalLM

        config = TepidH1Config.smoke()
        model = TepidH1CausalLM(config)
        engine = InferenceEngine(model, config)

        input_ids = torch.randint(0, config.vocab_size, (1, 4))
        # EOS token ID should be within vocab_size
        generated_ids, _metadata = engine.generate(
            input_ids,
            max_new_tokens=10,
            eos_token_id=config.vocab_size - 1,
        )

        # Should generate until EOS or max_new_tokens
        self.assertGreaterEqual(generated_ids.shape[1], 4)
        self.assertLessEqual(generated_ids.shape[1], 14)  # 4 + 10


if __name__ == "__main__":
    unittest.main()
