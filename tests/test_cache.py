"""Tests for attention cache module."""
import unittest

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch is not installed")
class AttentionCacheTests(unittest.TestCase):
    def test_create_empty_cache(self):
        from tepid_h1.modeling.cache import AttentionCache
        cache = AttentionCache()
        self.assertTrue(cache.is_empty)
        self.assertEqual(cache.seq_len, 0)

    def test_create_cache_with_tensors(self):
        from tepid_h1.modeling.cache import AttentionCache
        k = torch.randn(1, 2, 4, 8)
        v = torch.randn(1, 2, 4, 8)
        cache = AttentionCache(k_cache=k, v_cache=v)
        self.assertFalse(cache.is_empty)
        self.assertEqual(cache.seq_len, 4)

    def test_update_empty_cache(self):
        from tepid_h1.modeling.cache import AttentionCache
        cache = AttentionCache()
        k_new = torch.randn(1, 2, 3, 8)
        v_new = torch.randn(1, 2, 3, 8)
        k_out, v_out = cache.update(k_new, v_new)
        self.assertEqual(k_out.shape, (1, 2, 3, 8))
        self.assertEqual(cache.seq_len, 2)

    def test_update_appends_to_cache(self):
        from tepid_h1.modeling.cache import AttentionCache
        cache = AttentionCache()
        k1 = torch.randn(1, 3, 2, 8)
        v1 = torch.randn(1, 3, 2, 8)
        cache.update(k1, v1)
        k2 = torch.randn(1, 2, 2, 8)
        v2 = torch.randn(1, 2, 2, 8)
        k_out, v_out = cache.update(k2, v2)
        self.assertEqual(k_out.shape, (1, 5, 2, 8))
        self.assertEqual(cache.seq_len, 5)

    def test_reset(self):
        from tepid_h1.modeling.cache import AttentionCache
        cache = AttentionCache()
        k = torch.randn(1, 2, 3, 8)
        v = torch.randn(1, 2, 3, 8)
        cache.update(k, v)
        cache.reset()
        self.assertTrue(cache.is_empty)

    def test_to_device(self):
        from tepid_h1.modeling.cache import AttentionCache
        cache = AttentionCache()
        k = torch.randn(1, 2, 3, 8)
        v = torch.randn(1, 2, 3, 8)
        cache.update(k, v)
        cached = cache.to(device="cpu")
        self.assertEqual(str(cached.device), "cpu")

    def test_state_dict_roundtrip(self):
        from tepid_h1.modeling.cache import AttentionCache
        cache = AttentionCache()
        k = torch.randn(1, 2, 3, 8)
        v = torch.randn(1, 2, 3, 8)
        cache.update(k, v)
        state = cache.state_dict
        self.assertEqual(state["seq_len"], 2)
        self.assertIn("float32", state["dtype"])

    def test_k_requires_v(self):
        from tepid_h1.modeling.cache import AttentionCache
        k = torch.randn(1, 2, 3, 8)
        with self.assertRaises(ValueError):
            AttentionCache(k_cache=k)

    def test_v_requires_k(self):
        from tepid_h1.modeling.cache import AttentionCache
        v = torch.randn(1, 2, 3, 8)
        with self.assertRaises(ValueError):
            AttentionCache(v_cache=v)


if __name__ == "__main__":
    unittest.main()