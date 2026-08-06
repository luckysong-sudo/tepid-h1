"""Tests for quantization coverage gaps - INT4 with valid group_size."""
import unittest

import torch

from tepid_h1.quantization import (
    QuantizationConfig,
    QuantizationMode,
    _quantize_int4,
)


class TestQuantizationINT4Coverage(unittest.TestCase):
    """Test INT4 quantization coverage gaps."""

    def test_quantize_int4_symmetric_grouped(self):
        """Test INT4 symmetric with group_size > 0."""
        weight = torch.randn(4, 16)
        config = QuantizationConfig(
            mode=QuantizationMode.INT4,
            group_size=4,
            symmetric=True,
        )
        quantized, _scales, _zeros = _quantize_int4(weight, config)
        # INT4 packs two values per byte
        self.assertEqual(quantized.shape, torch.Size([4, 8]))
        self.assertIsNone(_zeros)

    def test_quantize_int4_asymmetric_grouped(self):
        """Test INT4 asymmetric with group_size > 0."""
        weight = torch.randn(4, 16)
        config = QuantizationConfig(
            mode=QuantizationMode.INT4,
            group_size=4,
            symmetric=False,
        )
        quantized, _scales, _zeros = _quantize_int4(weight, config)
        self.assertEqual(quantized.shape, torch.Size([4, 8]))
        self.assertIsNotNone(_zeros)

    def test_quantize_int4_small_tensor(self):
        """Test INT4 with small tensor."""
        weight = torch.randn(1, 4)
        config = QuantizationConfig(
            mode=QuantizationMode.INT4,
            group_size=4,
            symmetric=True,
        )
        quantized, _scales, _zeros = _quantize_int4(weight, config)
        # 4 elements -> 2 bytes after packing
        self.assertEqual(quantized.shape, torch.Size([1, 2]))
        self.assertIsNone(_zeros)

    def test_quantize_int4_large_group_size(self):
        """Test INT4 with large group_size."""
        weight = torch.randn(2, 16)
        config = QuantizationConfig(
            mode=QuantizationMode.INT4,
            group_size=16,
            symmetric=True,
        )
        quantized, _scales, _zeros = _quantize_int4(weight, config)
        # 16 elements -> 8 bytes after packing
        self.assertEqual(quantized.shape, torch.Size([2, 8]))
        self.assertIsNone(_zeros)

    def test_quantize_int4_single_element(self):
        """Test INT4 with single element tensor."""
        weight = torch.randn(1, 1)
        config = QuantizationConfig(
            mode=QuantizationMode.INT4,
            group_size=1,
            symmetric=True,
        )
        quantized, _scales, _zeros = _quantize_int4(weight, config)
        # 1 element -> 1 byte
        self.assertEqual(quantized.shape, torch.Size([1, 1]))
        self.assertIsNone(_zeros)


if __name__ == "__main__":
    unittest.main()
