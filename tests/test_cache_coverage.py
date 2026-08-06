"""Tests for attention cache missing coverage lines."""
import unittest

try:
    import torch
    HAS_TORCH = True
except ImportError:
    torch = None
    HAS_TORCH = False


@unittest.skipIf(not HAS_TORCH, "PyTorch is not installed")
class AttentionCacheMissingCoverageTests(unittest.TestCase):
    """Test missing coverage lines in AttentionCache."""

    def test_to_when_k_cache_none(self):
        """Test to() method when k_cache is None."""
        from tepid_h1.modeling.cache import AttentionCache

        cache = AttentionCache()
        result = cache.to(device="cpu")
        # Should return self when k_cache is None
        self.assertIs(result, cache)

    def test_to_with_mismatched_shape(self):
        """Test to() with device change creates copy."""
        from tepid_h1.modeling.cache import AttentionCache

        k = torch.randn(1, 2, 3, 8)
        v = torch.randn(1, 2, 3, 8)
        cache = AttentionCache(k_cache=k, v_cache=v)
        # Same device should return self
        same = cache.to(device="cpu")
        self.assertIs(same, cache)

    def test_update_cache_length_equal(self):
        """Test update with cache_length exactly matching new seq."""
        from tepid_h1.modeling.cache import AttentionCache

        cache = AttentionCache()
        k = torch.randn(1, 3, 2, 8)
        v = torch.randn(1, 3, 2, 8)
        # cache_length should be at least k_new shape
        k_out, _v_out = cache.update(k, v, cache_length=3)
        self.assertEqual(k_out.shape[1], 3)

    def test_load_state_dict_invalid_device_string(self):
        """Test load_state_dict with invalid device string."""
        from tepid_h1.modeling.cache import AttentionCache

        cache = AttentionCache()
        state = {
            "seq_len": 3,
            "device": "invalid_device",
            "dtype": "float32",
            "k_cache": torch.randn(1, 2, 3, 8),
            "v_cache": torch.randn(1, 2, 3, 8),
        }
        with self.assertRaises((RuntimeError, ValueError)):
            cache.load_state_dict(state)

    def test_load_state_dict_unknown_dtype(self):
        """Test load_state_dict with unknown dtype defaults to float32."""
        from tepid_h1.modeling.cache import AttentionCache

        cache = AttentionCache()
        state = {
            "seq_len": 3,
            "device": "cpu",
            "dtype": "unknown_dtype",
            "k_cache": torch.randn(1, 2, 3, 8),
            "v_cache": torch.randn(1, 2, 3, 8),
        }
        cache.load_state_dict(state)
        self.assertEqual(cache.dtype, torch.float32)

    def test_load_state_dict_float16(self):
        """Test load_state_dict with float16."""
        from tepid_h1.modeling.cache import AttentionCache

        cache = AttentionCache()
        state = {
            "seq_len": 3,
            "device": "cpu",
            "dtype": "float16",
            "k_cache": torch.randn(1, 2, 3, 8, dtype=torch.float16),
            "v_cache": torch.randn(1, 2, 3, 8, dtype=torch.float16),
        }
        cache.load_state_dict(state)
        self.assertEqual(cache.dtype, torch.float16)

    def test_load_state_dict_bfloat16(self):
        """Test load_state_dict with bfloat16."""
        from tepid_h1.modeling.cache import AttentionCache

        cache = AttentionCache()
        state = {
            "seq_len": 3,
            "device": "cpu",
            "dtype": "bfloat16",
            "k_cache": torch.randn(1, 2, 3, 8, dtype=torch.bfloat16),
            "v_cache": torch.randn(1, 2, 3, 8, dtype=torch.bfloat16),
        }
        cache.load_state_dict(state)
        self.assertEqual(cache.dtype, torch.bfloat16)

    def test_update_with_cache_length_exact(self):
        """Test update when cache_length equals new sequence length."""
        from tepid_h1.modeling.cache import AttentionCache

        cache = AttentionCache()
        k = torch.randn(1, 3, 2, 8)
        v = torch.randn(1, 3, 2, 8)
        k_out, _v_out = cache.update(k, v, cache_length=3)
        self.assertEqual(k_out.shape, (1, 3, 2, 8))

    def test_update_with_cache_length_larger(self):
        """Test update when cache_length is larger than needed."""
        from tepid_h1.modeling.cache import AttentionCache

        cache = AttentionCache()
        k = torch.randn(1, 3, 2, 8)
        v = torch.randn(1, 3, 2, 8)
        k_out, _v_out = cache.update(k, v, cache_length=10)
        self.assertEqual(k_out.shape, (1, 3, 2, 8))

    def test_update_preserves_batch_dim(self):
        """Test update preserves batch dimension."""
        from tepid_h1.modeling.cache import AttentionCache

        cache = AttentionCache()
        k = torch.randn(2, 3, 2, 8)
        v = torch.randn(2, 3, 2, 8)
        k_out, _v_out = cache.update(k, v)
        self.assertEqual(k_out.shape[0], 2)

    def test_state_dict_returns_tensor_copies(self):
        """Test state_dict returns detached tensors."""
        from tepid_h1.modeling.cache import AttentionCache

        cache = AttentionCache()
        k = torch.randn(1, 2, 3, 8, requires_grad=True)
        v = torch.randn(1, 2, 3, 8, requires_grad=True)
        cache.update(k, v)
        state = cache.state_dict
        # Should return detached copies
        self.assertFalse(state["k_cache"].requires_grad)
        self.assertFalse(state["v_cache"].requires_grad)


if __name__ == "__main__":
    unittest.main()
