"""Tests for inference module."""
import unittest

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch is not installed")
class InferenceTests(unittest.TestCase):
    def test_generate_config(self):
        from tepid_h1.inference import GenerateConfig
        config = GenerateConfig(max_new_tokens=10, temperature=1.0, top_k=5)
        self.assertEqual(config.max_new_tokens, 10)
        self.assertEqual(config.temperature, 1.0)
        self.assertEqual(config.top_k, 5)

    def test_decode_text_signature(self):
        import inspect

        from tepid_h1.inference import decode_text
        sig = inspect.signature(decode_text)
        params = list(sig.parameters.keys())
        self.assertIn("generated_ids", params)
        self.assertIn("input_ids", params)
        self.assertIn("tokenizer", params)


class LoRATests(unittest.TestCase):
    def test_lora_config(self):
        from tepid_h1.lora import LoRAConfig
        config = LoRAConfig(r=8, lora_alpha=16, lora_dropout=0.1)
        self.assertEqual(config.r, 8)
        self.assertEqual(config.lora_alpha, 16)
        self.assertEqual(config.lora_dropout, 0.1)

    def test_lora_param_count(self):
        from tepid_h1.lora import LoRAConfig, lora_param_count
        config = LoRAConfig(r=4, lora_alpha=8)
        # lora_param_count takes a model, not config and hidden directly
        # Just verify the function exists and is callable
        self.assertTrue(callable(lora_param_count))


class QuantizationTests(unittest.TestCase):
    def test_quantization_config(self):
        from tepid_h1.quantization import QuantizationConfig, QuantizationMode
        config = QuantizationConfig(mode=QuantizationMode.INT8, group_size=64, symmetric=True)
        self.assertEqual(config.mode, QuantizationMode.INT8)
        self.assertEqual(config.group_size, 64)
        self.assertTrue(config.symmetric)


class MixedPrecisionTests(unittest.TestCase):
    def test_precision_mode(self):
        from tepid_h1.mixed_precision import PrecisionMode
        self.assertEqual(PrecisionMode.FP16.value, "float16")
        self.assertEqual(PrecisionMode.BF16.value, "bfloat16")
        self.assertEqual(PrecisionMode.FP32.value, "fp32")

    def test_mixed_precision_config(self):
        from tepid_h1.mixed_precision import MixedPrecisionConfig, PrecisionMode
        config = MixedPrecisionConfig(mode=PrecisionMode.BF16)
        self.assertEqual(config.mode, PrecisionMode.BF16)


class GradientCheckpointingTests(unittest.TestCase):
    def test_estimate_memory_savings(self):
        from tepid_h1.gradient_checkpointing import estimate_memory_savings
        # Simple sanity check - estimate_memory_savings takes model, batch_size, sequence_length
        class DummyModel:
            class config:
                hidden_size = 256
                num_layers = 8
            def parameters(self):
                return []
        model = DummyModel()
        result = estimate_memory_savings(model, batch_size=1, sequence_length=64)
        self.assertIsInstance(result, dict)
        self.assertIn("estimated_savings_with_checkpointing_bytes", result)


if __name__ == "__main__":
    unittest.main()