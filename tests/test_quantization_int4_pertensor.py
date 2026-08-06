"""Tests for quantization per-tensor INT4 path."""
from __future__ import annotations

import unittest

try:
    import torch
except ImportError:
    torch = None

from tepid_h1.quantization import QuantizationConfig, QuantizationMode, _quantize_int4


class TestQuantizationInt4PerTensor(unittest.TestCase):
    """Test quantization.py INT4 per-tensor path with group_size=0 (lines 183-188)."""

    def test_int4_per_tensor_group_size_zero_rejected(self):
        """Test that group_size=0 is rejected by QuantizationConfig."""
        with self.assertRaises(ValueError):
            QuantizationConfig(
                mode=QuantizationMode.INT4,
                group_size=0,
                symmetric=True,
            )

    def test_int4_per_tensor_asymmetric_rejected(self):
        """Test that group_size=0 with asymmetric is also rejected."""
        with self.assertRaises(ValueError):
            QuantizationConfig(
                mode=QuantizationMode.INT4,
                group_size=0,
                symmetric=False,
            )

    def test_int4_grouped_symmetric_works(self):
        """Test INT4 quantization with valid group_size symmetric."""
        weight = torch.randn(4, 16)
        config = QuantizationConfig(
            mode=QuantizationMode.INT4,
            group_size=4,
            symmetric=True,
        )

        quantized, _scales, _zeros = _quantize_int4(weight, config)

        assert quantized.dtype == torch.uint8
        assert _scales is not None


class TestQuantizationInt4EdgeCases:
    """Edge case tests for INT4 quantization."""

    def test_int4_single_element(self):
        """Test INT4 quantization with single element."""
        weight = torch.tensor([3.14])
        config = QuantizationConfig(
            mode=QuantizationMode.INT4,
            group_size=1,
            symmetric=False,
        )

        quantized, _scales, zeros = _quantize_int4(weight, config)

        assert quantized.shape == (1,)
        assert quantized.dtype == torch.uint8
        assert _scales is not None
        assert zeros is not None

    def test_int4_large_group_size(self):
        """Test INT4 quantization with large group_size."""
        weight = torch.randn(4, 32)
        config = QuantizationConfig(
            mode=QuantizationMode.INT4,
            group_size=32,  # Larger than last dimension
            symmetric=True,
        )

        quantized, _scales, _zeros = _quantize_int4(weight, config)

        assert quantized.dtype == torch.uint8
        assert _scales.numel() == 4  # One scale per row


if __name__ == "__main__":
    unittest.main()
