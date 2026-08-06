"""Tests for quantization edge cases."""

import unittest

import torch

from tepid_h1.quantization import (
    QuantizationConfig,
    QuantizationMode,
    _quantize_int4,
    _quantize_int8,
)


class TestQuantizationEdgeCases(unittest.TestCase):
    """Tests for quantization edge cases."""

    def test_quantize_int8_grouped_symmetric(self):
        """Test grouped symmetric quantization."""
        weight = torch.randn(4, 16)
        config = QuantizationConfig(
            mode=QuantizationMode.INT8,
            group_size=4,
            symmetric=True,
        )
        quantized, scales, _ = _quantize_int8(weight, config)
        self.assertEqual(quantized.shape, weight.shape)
        self.assertEqual(quantized.dtype, torch.int8)
        self.assertEqual(scales.shape, torch.Size([4, 4, 1]))

    def test_quantize_int8_grouped_asymmetric(self):
        """Test grouped asymmetric quantization."""
        weight = torch.randn(4, 16)
        config = QuantizationConfig(
            mode=QuantizationMode.INT8,
            group_size=4,
            symmetric=False,
        )
        quantized, scales, zeros = _quantize_int8(weight, config)
        self.assertEqual(quantized.shape, weight.shape)
        self.assertEqual(quantized.dtype, torch.int8)
        self.assertEqual(scales.shape, torch.Size([4, 4, 1]))
        self.assertIsNotNone(zeros)

    def test_quantize_int4_basic(self):
        """Test INT4 quantization packs nibbles into uint8."""
        weight = torch.randn(4, 16)
        config = QuantizationConfig(
            mode=QuantizationMode.INT4,
            group_size=4,
            symmetric=True,
        )
        quantized, _scales, _zeros = _quantize_int4(weight, config)
        # INT4 packs two values per byte, so shape changes
        self.assertEqual(quantized.shape, torch.Size([4, 8]))
        self.assertEqual(quantized.dtype, torch.uint8)

    def test_quantize_nf4(self):
        """Test NF4 quantization."""
        weight = torch.randn(4, 8)
        config = QuantizationConfig(
            mode=QuantizationMode.NF4,
            group_size=0,
            symmetric=True,
        )
        quantized, scales, _ = _quantize_int8(weight, config)
        self.assertEqual(quantized.shape, weight.shape)
        self.assertEqual(scales.dim(), 0)  # per-tensor

    def test_quantize_nf4_asymmetric_rejected(self):
        """Test that NF4 with asymmetric raises ValueError."""
        with self.assertRaises(ValueError):
            QuantizationConfig(
                mode=QuantizationMode.NF4,
                group_size=0,
                symmetric=False,
            )

    def test_quantize_nf4_grouped_rejected(self):
        """Test that NF4 with group_size > 0 raises ValueError."""
        with self.assertRaises(ValueError):
            QuantizationConfig(
                mode=QuantizationMode.NF4,
                group_size=4,
                symmetric=True,
            )

    def test_quantize_int8_padded(self):
        """Test that padding is added when needed."""
        weight = torch.randn(4, 7)  # Not divisible by group_size=4
        config = QuantizationConfig(
            mode=QuantizationMode.INT8,
            group_size=4,
            symmetric=True,
        )
        quantized, _scales, _zeros = _quantize_int8(weight, config)
        self.assertEqual(quantized.shape, weight.shape)


if __name__ == "__main__":
    unittest.main()
