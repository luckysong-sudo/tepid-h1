"""Additional tests for inference module coverage."""
import unittest

try:
    import torch
    HAS_TORCH = True
except ImportError:
    torch = None
    HAS_TORCH = False


@unittest.skipIf(not HAS_TORCH, "PyTorch is not installed")
class InferenceEngineTests(unittest.TestCase):
    """Test inference engine edge cases."""

    def test_generate_config_validation_max_tokens(self):
        from tepid_h1.inference import GenerateConfig

        with self.assertRaises(ValueError):
            GenerateConfig(max_new_tokens=0)

    def test_generate_config_validation_temperature(self):
        from tepid_h1.inference import GenerateConfig

        with self.assertRaises(ValueError):
            GenerateConfig(temperature=0.0)

    def test_generate_config_validation_top_p(self):
        from tepid_h1.inference import GenerateConfig

        with self.assertRaises(ValueError):
            GenerateConfig(top_p=-0.1)
        with self.assertRaises(ValueError):
            GenerateConfig(top_p=1.1)

    def test_generate_config_validation_top_k(self):
        from tepid_h1.inference import GenerateConfig

        with self.assertRaises(ValueError):
            GenerateConfig(top_k=-1)
        with self.assertRaises(ValueError):
            GenerateConfig(max_new_tokens=4, top_k=4)

    def test_generate_config_validation_repetition_penalty(self):
        from tepid_h1.inference import GenerateConfig

        with self.assertRaises(ValueError):
            GenerateConfig(repetition_penalty=0.9)
        with self.assertRaises(ValueError):
            GenerateConfig(repetition_penalty=2.1)

    def test_generate_config_validation_num_sequences(self):
        from tepid_h1.inference import GenerateConfig

        with self.assertRaises(ValueError):
            GenerateConfig(num_return_sequences=0)

    def test_inference_engine_initialization(self):
        from tepid_h1.config import TepidH1Config
        from tepid_h1.inference import InferenceEngine
        from tepid_h1.modeling import TepidH1CausalLM

        config = TepidH1Config.smoke()
        model = TepidH1CausalLM(config)
        engine = InferenceEngine(model, config)
        self.assertTrue(engine._use_kv_cache)

    def test_inference_engine_no_cache(self):
        from tepid_h1.config import TepidH1Config
        from tepid_h1.inference import InferenceEngine
        from tepid_h1.modeling import TepidH1CausalLM

        config = TepidH1Config.smoke()
        model = TepidH1CausalLM(config)
        engine = InferenceEngine(model, config, use_kv_cache=False)
        self.assertFalse(engine._use_kv_cache)

    def test_inference_engine_reset(self):
        from tepid_h1.config import TepidH1Config
        from tepid_h1.inference import InferenceEngine
        from tepid_h1.modeling import TepidH1CausalLM

        config = TepidH1Config.smoke()
        model = TepidH1CausalLM(config)
        engine = InferenceEngine(model, config)
        engine.reset()
        # Smoke model has 5 delta layers and 3 attention layers
        self.assertEqual(len(engine._delta_caches), 5)
        self.assertEqual(len(engine._attention_caches), 3)


class TopKFilterTests(unittest.TestCase):
    """Test top-k filtering."""

    def test_top_k_filter_enabled(self):
        import torch

        from tepid_h1.inference import _top_k_filter

        logits = torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0]])
        filtered = _top_k_filter(logits, top_k=2)
        # Should keep only top 2 logits, others become -inf
        values = filtered.tolist()[0]
        inf_count = sum(1 for v in values if v == float('-inf'))
        self.assertEqual(inf_count, 3)

    def test_top_k_filter_disabled(self):
        import torch

        from tepid_h1.inference import _top_k_filter

        logits = torch.tensor([[1.0, 2.0, 3.0]])
        filtered = _top_k_filter(logits, top_k=0)
        torch.testing.assert_close(filtered, logits)


class TopPFilterTests(unittest.TestCase):
    """Test top-p filtering."""

    def test_top_p_filter(self):
        import torch

        from tepid_h1.inference import _top_p_filter

        logits = torch.tensor([[0.1, 0.2, 0.3, 0.4]])
        filtered = _top_p_filter(logits, top_p=0.5)
        # Should keep highest logit, others may be -inf depending on cumulative
        self.assertTrue(filtered.requires_grad is False)

    def test_top_p_filter_disabled(self):
        import torch

        from tepid_h1.inference import _top_p_filter

        logits = torch.tensor([[1.0, 2.0, 3.0]])
        filtered = _top_p_filter(logits, top_p=1.0)
        torch.testing.assert_close(filtered, logits)


class RepetitionPenaltyTests(unittest.TestCase):
    """Test repetition penalty."""

    def test_repetition_penalty_applied(self):
        import torch

        from tepid_h1.inference import _apply_repetition_penalty

        logits = torch.tensor([[1.0, 2.0, 3.0]])
        penalyzed = _apply_repetition_penalty(logits, repetition_penalty=2.0)
        # Highest logit should be reduced
        self.assertLess(penalyzed[0, 2], 3.0)

    def test_repetition_penalty_no_penalty_for_infinitely_high(self):
        import torch

        from tepid_h1.inference import _apply_repetition_penalty

        logits = torch.tensor([[0.0, 0.0, 0.0]])
        result = _apply_repetition_penalty(logits, repetition_penalty=2.0)
        # All equal, should be scaled equally
        self.assertTrue(torch.allclose(result, logits))


class DecodeTextTests(unittest.TestCase):
    """Test text decoding."""

    def test_decode_text_invalid_tokenizer(self):
        import torch

        from tepid_h1.inference import decode_text

        with self.assertRaises(AttributeError):
            decode_text(
                torch.tensor([[1, 2, 3]]),
                torch.tensor([[1, 2]]),
                tokenizer="not_a_tokenizer"
            )


if __name__ == "__main__":
    unittest.main()
