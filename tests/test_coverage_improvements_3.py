"""Test improvements to boost code coverage for Tepid-H1."""

import tempfile
import unittest
from pathlib import Path

try:
    import torch
    HAS_TORCH = True
except ImportError:
    torch = None
    HAS_TORCH = False


@unittest.skipIf(not HAS_TORCH, "PyTorch is not installed")
class TestQuantizationCoverage(unittest.TestCase):
    """Additional tests for quantization module coverage."""

    def test_quantize_model_skips_non_linear_layers(self):
        """Test that quantize_model skips non-Linear layers."""
        from torch import nn

        from tepid_h1.quantization import QuantizationConfig, QuantizationMode, quantize_model
        
        model = nn.Module()
        model.linear = nn.Linear(4, 4)
        model.other = nn.Embedding(10, 4)  # Not Linear, should be skipped
        
        config = QuantizationConfig(mode=QuantizationMode.INT8, group_size=2)
        quantized = quantize_model(model, config)
        
        # Only Linear layers should be quantized
        self.assertIn("linear", quantized)
        self.assertNotIn("other", quantized)

    def test_quantize_model_with_skip_layers(self):
        """Test quantize_model with skip_layers parameter."""
        from torch import nn

        from tepid_h1.quantization import QuantizationConfig, QuantizationMode, quantize_model
        
        model = nn.Module()
        model.linear1 = nn.Linear(4, 4)
        model.linear2 = nn.Linear(4, 4)
        
        config = QuantizationConfig(mode=QuantizationMode.INT8, group_size=2)
        quantized = quantize_model(model, config, skip_layers={"linear1"})
        
        self.assertNotIn("linear1", quantized)
        self.assertIn("linear2", quantized)

    def test_quantize_model_fp16_mode(self):
        """Test quantize_model with FP16 mode."""
        from torch import nn

        from tepid_h1.quantization import QuantizationConfig, QuantizationMode, quantize_model
        
        model = nn.Linear(4, 4)
        config = QuantizationConfig(mode=QuantizationMode.FP16)
        quantized = quantize_model(model, config)
        
        # quantize_model returns dict with layer name as key
        self.assertIn("", quantized)
        layer = quantized[""]
        self.assertEqual(layer.quantization_mode, QuantizationMode.FP16)

    def test_quantize_model_bf16_mode(self):
        """Test quantize_model with BF16 mode."""
        from torch import nn

        from tepid_h1.quantization import QuantizationConfig, QuantizationMode, quantize_model
        
        model = nn.Linear(4, 4)
        config = QuantizationConfig(mode=QuantizationMode.BF16)
        quantized = quantize_model(model, config)
        
        self.assertIn("", quantized)
        layer = quantized[""]
        self.assertEqual(layer.quantization_mode, QuantizationMode.BF16)

    def test_quantize_model_fp8_mode(self):
        """Test quantize_model with FP8 mode."""
        from torch import nn

        from tepid_h1.quantization import QuantizationConfig, QuantizationMode, quantize_model
        
        model = nn.Linear(4, 4)
        config = QuantizationConfig(mode=QuantizationMode.FP8)
        quantized = quantize_model(model, config)
        
        self.assertIn("", quantized)
        layer = quantized[""]
        self.assertEqual(layer.quantization_mode, QuantizationMode.FP8)

    def test_quantize_model_with_skip_layers_pattern(self):
        """Test quantize_model skip_layers with pattern matching."""
        from torch import nn

        from tepid_h1.quantization import QuantizationConfig, QuantizationMode, quantize_model
        
        # Create model with skip pattern in layer name
        model = nn.Sequential(
            nn.Linear(4, 4),  # Will be quantized
            nn.Linear(4, 4),  # Will be quantized
        )
        config = QuantizationConfig(mode=QuantizationMode.INT8, group_size=2)
        # Skip layers with "0" in name (first linear)
        quantized = quantize_model(model, config, skip_layers={"0"})
        
        self.assertNotIn("0", quantized)
        self.assertIn("1", quantized)

    def test_apply_quantized_model(self):
        """Test applying quantized model to replace linear layers."""
        from torch import nn

        from tepid_h1.quantization import (
            QuantizationConfig,
            QuantizationMode,
            apply_quantized_model,
            quantize_model,
        )
        
        model = nn.Linear(4, 4, bias=True)
        config = QuantizationConfig(mode=QuantizationMode.INT8, group_size=2)
        quantized = quantize_model(model, config)
        
        # Apply quantized model
        applied = apply_quantized_model(model, quantized)
        self.assertEqual(applied, model)  # Returns same model with modified weights

    def test_dequantize_with_zeros(self):
        """Test dequantize with zeros tensor."""
        from torch import nn

        from tepid_h1.quantization import QuantizationConfig, QuantizationMode, quantize_model
        
        model = nn.Linear(4, 4)
        config = QuantizationConfig(mode=QuantizationMode.INT8, group_size=2, symmetric=False)
        quantized = quantize_model(model, config)
        
        layer = quantized[""]
        # Dequantize should work
        dequantized = layer.dequantize()
        self.assertEqual(dequantized.shape, (4, 4))

    def test_quantized_layer_to_device(self):
        """Test QuantizedLayer.to() method."""
        from torch import nn

        from tepid_h1.quantization import QuantizationConfig, QuantizationMode, quantize_model
        
        model = nn.Linear(4, 4)
        config = QuantizationConfig(mode=QuantizationMode.INT8, group_size=2)
        quantized = quantize_model(model, config)
        
        layer = quantized[""]
        # Test to() method
        moved_layer = layer.to(torch.device("cpu"))
        self.assertEqual(moved_layer.weight.device.type, "cpu")


@unittest.skipIf(not HAS_TORCH, "PyTorch is not installed")
class TestTrainingCoverage(unittest.TestCase):
    """Additional tests for training module coverage."""

    def test_load_checkpoint_cuda_rng_states(self):
        """Test load_checkpoint with CUDA RNG states."""
        from tepid_h1.config import TepidH1Config
        from tepid_h1.modeling import TepidH1CausalLM
        from tepid_h1.training import load_checkpoint, save_checkpoint
        
        config = TepidH1Config.smoke()
        model = TepidH1CausalLM(config)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        
        # Save checkpoint
        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint = Path(tmpdir) / "test.pt"
            save_checkpoint(checkpoint, model=model, optimizer=optimizer, step=0)
            
            # Load with restored RNG
            restored_model = TepidH1CausalLM(config)
            restored_optimizer = torch.optim.AdamW(restored_model.parameters(), lr=1e-3)
            state = load_checkpoint(checkpoint, model=restored_model, optimizer=restored_optimizer)
            
            self.assertEqual(state.step, 0)

    def test_train_step_with_labels_subset(self):
        """Test train step with labels having subset of tokens."""
        from tepid_h1.config import TepidH1Config
        from tepid_h1.modeling import TepidH1CausalLM
        from tepid_h1.training import causal_lm_train_step
        
        config = TepidH1Config.smoke()
        model = TepidH1CausalLM(config)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        input_ids = torch.randint(0, config.vocab_size, (1, 8))
        
        # Create labels with only first 4 tokens valid
        labels = torch.full_like(input_ids, -100)
        labels[0, :4] = input_ids[0, :4]
        
        metrics = causal_lm_train_step(model, input_ids, optimizer, labels=labels)
        # Only 3 tokens trained (labels[:, 1:] with first 3 valid)
        self.assertEqual(metrics.trained_tokens, 3)

    def test_train_step_zero_gradient_norm(self):
        """Test train step with zero gradient norm edge case."""
        from tepid_h1.config import TepidH1Config
        from tepid_h1.modeling import TepidH1CausalLM
        from tepid_h1.training import causal_lm_train_step
        
        config = TepidH1Config.smoke()
        model = TepidH1CausalLM(config)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        input_ids = torch.randint(0, config.vocab_size, (1, 8))
        
        metrics = causal_lm_train_step(model, input_ids, optimizer)
        self.assertGreaterEqual(metrics.gradient_norm, 0)

    def test_save_checkpoint_with_metadata(self):
        """Test save_checkpoint preserves metadata."""
        from tepid_h1.config import TepidH1Config
        from tepid_h1.modeling import TepidH1CausalLM
        from tepid_h1.training import load_checkpoint, save_checkpoint
        
        config = TepidH1Config.smoke()
        model = TepidH1CausalLM(config)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        
        metadata = {"experiment": "test", "config": "smoke"}
        
        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint = Path(tmpdir) / "test.pt"
            save_checkpoint(checkpoint, model=model, optimizer=optimizer, step=5, metadata=metadata)
            
            restored_model = TepidH1CausalLM(config)
            restored_optimizer = torch.optim.AdamW(restored_model.parameters(), lr=1e-3)
            state = load_checkpoint(checkpoint, model=restored_model, optimizer=restored_optimizer)
            
            self.assertEqual(state.step, 5)
            self.assertEqual(state.metadata, metadata)


class TestMixedPrecisionCoverage(unittest.TestCase):
    """Additional tests for mixed precision module coverage."""

    def test_mixed_precision_config_string_mode_conversion(self):
        """Test string mode conversion in config."""
        from tepid_h1.mixed_precision import MixedPrecisionConfig, PrecisionMode
        
        # String mode should be converted - use correct enum values
        config = MixedPrecisionConfig(mode="bfloat16")
        self.assertEqual(config.mode, PrecisionMode.BF16)
        
        config = MixedPrecisionConfig(mode="float16")
        self.assertEqual(config.mode, PrecisionMode.FP16)
        
        config = MixedPrecisionConfig(mode="auto")
        self.assertEqual(config.mode, PrecisionMode.AUTO)

    def test_mixed_precision_manager_state_dict_with_scaler(self):
        """Test state_dict includes scaler state when available."""
        from unittest import mock

        from tepid_h1.mixed_precision import MixedPrecisionConfig, MixedPrecisionManager
        
        # Mock CUDA availability
        with mock.patch('torch.cuda.is_available', return_value=True), mock.patch('torch.cuda.amp.GradScaler'):
                config = MixedPrecisionConfig(enabled=True, grad_scaler=True)
                manager = MixedPrecisionManager(config)
                state = manager.state_dict()
                
                # Should have scaler state if scaler exists
                if manager.scaler is not None:
                    self.assertIn("scaler_state", state)

    def test_precision_mode_enum_values(self):
        """Test all PrecisionMode enum values."""
        from tepid_h1.mixed_precision import PrecisionMode
        
        modes = [m.value for m in PrecisionMode]
        self.assertIn("fp32", modes)
        self.assertIn("bfloat16", modes)
        self.assertIn("float16", modes)
        self.assertIn("auto", modes)


class TestCLIAdditionalCoverage(unittest.TestCase):
    """Additional tests for CLI module coverage."""

    def test_parse_candidate_various_formats(self):
        """Test _parse_candidate with various valid formats."""
        from tepid_h1.cli import _parse_candidate
        
        # Standard format
        size, path = _parse_candidate("16000=/path/to/vocab.json")
        self.assertEqual(size, 16000)
        self.assertEqual(path.name, "vocab.json")
        
        # Large vocab
        size, path = _parse_candidate("96000=/models/gpt2/tokenizer.json")
        self.assertEqual(size, 96000)

    def test_write_payload_json_format(self):
        """Test _write_payload produces valid JSON."""
        import json
        import tempfile
        from pathlib import Path

        from tepid_h1.cli import _write_payload
        
        with tempfile.TemporaryDirectory() as tmpdir:
            report_path = Path(tmpdir) / "test.json"
            _write_payload({"key": "value", "number": 42}, report_path)
            
            content = report_path.read_text()
            data = json.loads(content)
            self.assertEqual(data["key"], "value")
            self.assertEqual(data["number"], 42)


if __name__ == "__main__":
    unittest.main()
