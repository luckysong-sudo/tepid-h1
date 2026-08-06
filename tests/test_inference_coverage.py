"""Tests for inference module coverage improvements."""
import unittest

import torch

from tepid_h1.config import TepidH1Config
from tepid_h1.inference import (
    GenerateConfig,
    InferenceEngine,
    _apply_repetition_penalty,
    _top_k_filter,
    _top_p_filter,
    decode_text,
)
from tepid_h1.modeling import TepidH1CausalLM


class GenerateConfigTests(unittest.TestCase):
    """Test GenerateConfig validation paths."""

    def test_max_new_tokens_not_int_raises_typeerror(self):
        """Test line 31-32: TypeError when max_new_tokens is not int."""
        with self.assertRaises(TypeError):
            GenerateConfig(max_new_tokens="10")

    def test_max_new_tokens_bool_raises_typeerror(self):
        """Test line 31-32: TypeError when max_new_tokens is bool."""
        with self.assertRaises(TypeError):
            GenerateConfig(max_new_tokens=True)

    def test_max_new_tokens_zero_raises_valueerror(self):
        """Test line 33-34: ValueError when max_new_tokens <= 0."""
        with self.assertRaises(ValueError):
            GenerateConfig(max_new_tokens=0)

    def test_temperature_zero_raises_valueerror(self):
        """Test line 35-36: ValueError when temperature <= 0."""
        with self.assertRaises(ValueError):
            GenerateConfig(temperature=0.0)

    def test_top_p_negative_raises_valueerror(self):
        """Test line 37-38: ValueError when top_p < 0."""
        with self.assertRaises(ValueError):
            GenerateConfig(top_p=-0.1)

    def test_top_p_one_is_valid(self):
        """Test line 37-38: top_p=1.0 is valid."""
        config = GenerateConfig(top_p=1.0)
        self.assertEqual(config.top_p, 1.0)

    def test_top_k_equal_to_max_new_tokens_raises(self):
        """Test line 39-40: ValueError when top_k >= max_new_tokens."""
        with self.assertRaises(ValueError):
            GenerateConfig(max_new_tokens=10, top_k=10)

    def test_repetition_penalty_too_low_raises(self):
        """Test line 41-42: ValueError when repetition_penalty < 1.0."""
        with self.assertRaises(ValueError):
            GenerateConfig(repetition_penalty=0.9)

    def test_repetition_penalty_too_high_raises(self):
        """Test line 41-42: ValueError when repetition_penalty > 2.0."""
        with self.assertRaises(ValueError):
            GenerateConfig(repetition_penalty=2.1)

    def test_num_return_sequences_zero_raises(self):
        """Test line 43-44: ValueError when num_return_sequences <= 0."""
        with self.assertRaises(ValueError):
            GenerateConfig(num_return_sequences=0)


class InferenceHelperTests(unittest.TestCase):
    """Test inference helper functions."""

    def test_top_k_filter_zero_returns_same(self):
        """Test _top_k_filter when top_k=0."""
        logits = torch.randn(1, 10)
        result = _top_k_filter(logits, 0)
        self.assertTrue(torch.equal(result, logits))

    def test_top_k_filter_filters(self):
        """Test _top_k_filter actually filters."""
        logits = torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0]])
        result = _top_k_filter(logits, 2)
        # Only top 2 should remain
        self.assertEqual(result[0, -1].item(), 5.0)
        self.assertEqual(result[0, -2].item(), 4.0)
        self.assertEqual(result[0, 0].item(), float('-inf'))

    def test_top_p_filter_one_returns_same(self):
        """Test _top_p_filter when top_p=1.0."""
        logits = torch.randn(1, 10)
        result = _top_p_filter(logits, 1.0)
        self.assertTrue(torch.equal(result, logits))

    def test_top_p_filter_filters(self):
        """Test _top_p_filter actually filters."""
        logits = torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0]])
        result = _top_p_filter(logits, 0.5)
        # Some logits should be filtered to -inf
        self.assertTrue((result == float('-inf')).any() or result.max() < logits.max())

    def test_apply_repetition_penalty_two_d(self):
        """Test _apply_repetition_penalty with 2D input."""
        logits = torch.tensor([[1.0, -1.0, 2.0]])
        result = _apply_repetition_penalty(logits, 1.5)
        # Should modify logits based on repetition penalty
        self.assertEqual(result.shape, logits.shape)

    def test_apply_repetition_penalty_not_2d(self):
        """Test _apply_repetition_penalty with non-2D input returns same."""
        logits = torch.randn(1, 2, 10)
        result = _apply_repetition_penalty(logits, 1.5)
        self.assertTrue(torch.equal(result, logits))


class DecodeTextTests(unittest.TestCase):
    """Test decode_text function."""

    def test_decode_text_no_decode_method(self):
        """Test decode_text raises when tokenizer has no decode method."""
        class BadTokenizer:
            pass
        with self.assertRaises(AttributeError):
            decode_text(torch.tensor([[1, 2]]), torch.tensor([[1]]), BadTokenizer())

    def test_decode_text_success(self):
        """Test decode_text returns correct string."""
        class GoodTokenizer:
            def decode(self, tokens, skip_special_tokens=True):
                return " ".join(str(t) for t in tokens)
        tokenizer = GoodTokenizer()
        generated = torch.tensor([[1, 2, 3, 4]])
        input_ids = torch.tensor([[1, 2]])
        result = decode_text(generated, input_ids, tokenizer)
        self.assertEqual(result, "3 4")


class InferenceEngineTests(unittest.TestCase):
    """Test InferenceEngine basic paths."""

    def test_setup_caches(self):
        """Test _setup_caches creates correct number of caches."""
        config = TepidH1Config.smoke()
        model = TepidH1CausalLM(config)
        engine = InferenceEngine(model, use_kv_cache=True)
        # Should have some delta and attention caches
        self.assertGreater(len(engine._delta_caches), 0)
        self.assertGreater(len(engine._attention_caches), 0)

    def test_reset(self):
        """Test reset clears caches."""
        config = TepidH1Config.smoke()
        model = TepidH1CausalLM(config)
        engine = InferenceEngine(model, use_kv_cache=True)
        engine.reset()
        # After reset, caches should be None
        self.assertTrue(all(c is None for c in engine._delta_caches))
        self.assertTrue(all(c is None for c in engine._attention_caches))

    def test_generate_1d_input(self):
        """Test generate with 1D input gets reshaped to 2D."""
        config = TepidH1Config.smoke()
        model = TepidH1CausalLM(config)
        engine = InferenceEngine(model, use_kv_cache=False)
        input_ids = torch.tensor([1, 2, 3])  # 1D
        generated, _ = engine.generate(input_ids, max_new_tokens=2)
        self.assertEqual(generated.shape[1], 5)  # 3 original + 2 new

    def test_generate_no_kv_cache(self):
        """Test generate with use_kv_cache=False."""
        config = TepidH1Config.smoke()
        model = TepidH1CausalLM(config)
        engine = InferenceEngine(model, use_kv_cache=False)
        input_ids = torch.tensor([[1, 2, 3]])
        generated, _ = engine.generate(input_ids, max_new_tokens=2)
        self.assertEqual(generated.shape[1], 5)

    def test_generate_with_num_return_sequences(self):
        """Test generate with num_return_sequences > 1."""
        config = TepidH1Config.smoke()
        model = TepidH1CausalLM(config)
        engine = InferenceEngine(model, use_kv_cache=False)
        input_ids = torch.tensor([[1, 2, 3]])
        generated, _ = engine.generate(input_ids, max_new_tokens=2, num_return_sequences=2)
        # Should have 2 sequences
        self.assertEqual(generated.shape[0], 2)
        self.assertEqual(generated.shape[1], 5)

    def test_sample_with_top_k(self):
        """Test _sample with top_k > 0."""
        config = TepidH1Config.smoke()
        model = TepidH1CausalLM(config)
        engine = InferenceEngine(model, use_kv_cache=False)
        logits = torch.randn(1, 10)
        result = engine._sample(logits, temperature=1.0, top_k=3, top_p=1.0, repetition_penalty=1.0, pad_token_id=None, eos_token_id=None)
        self.assertEqual(result.shape, (1, 1))

    def test_sample_with_top_p(self):
        """Test _sample with top_p < 1.0."""
        config = TepidH1Config.smoke()
        model = TepidH1CausalLM(config)
        engine = InferenceEngine(model, use_kv_cache=False)
        logits = torch.randn(1, 10)
        result = engine._sample(logits, temperature=1.0, top_k=0, top_p=0.9, repetition_penalty=1.0, pad_token_id=None, eos_token_id=None)
        self.assertEqual(result.shape, (1, 1))

    def test_sample_with_repetition_penalty(self):
        """Test _sample with repetition_penalty > 1.0."""
        config = TepidH1Config.smoke()
        model = TepidH1CausalLM(config)
        engine = InferenceEngine(model, use_kv_cache=False)
        logits = torch.randn(1, 10)
        result = engine._sample(logits, temperature=1.0, top_k=0, top_p=1.0, repetition_penalty=1.5, pad_token_id=None, eos_token_id=None)
        self.assertEqual(result.shape, (1, 1))

    def test_sample_with_temperature(self):
        """Test _sample with different temperatures."""
        config = TepidH1Config.smoke()
        model = TepidH1CausalLM(config)
        engine = InferenceEngine(model, use_kv_cache=False)
        logits = torch.randn(1, 10)
        result = engine._sample(logits, temperature=0.5, top_k=0, top_p=1.0, repetition_penalty=1.0, pad_token_id=None, eos_token_id=None)
        self.assertEqual(result.shape, (1, 1))


if __name__ == "__main__":
    unittest.main()
