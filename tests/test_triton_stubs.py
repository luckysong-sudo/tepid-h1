"""Tests for Triton-optimized backends (stub tests for CPU environment)."""
import unittest


class TritonStubTests(unittest.TestCase):
    """Test Triton stubs when triton is not installed."""

    def test_triton_gqa_attention_stub_raises(self):
        """Test TritonGQAAttention raises ImportError when triton not installed."""
        from tepid_h1.modeling import TritonGQAAttention
        with self.assertRaises(ImportError):
            TritonGQAAttention()

    def test_triton_delta_memory_stub_raises(self):
        """Test TritonGatedDeltaMemory raises ImportError when triton not installed."""
        from tepid_h1.modeling import TritonGatedDeltaMemory
        with self.assertRaises(ImportError):
            TritonGatedDeltaMemory(None)

    def test_triton_moe_stub_raises(self):
        """Test TritonRoutedMoE raises ImportError when triton not installed."""
        from tepid_h1.modeling import TritonRoutedMoE
        with self.assertRaises(ImportError):
            TritonRoutedMoE(None)

    def test_moe_router_stats_stub_raises(self):
        """Test MoERouterStats raises ImportError when triton not installed."""
        from tepid_h1.modeling import MoERouterStats
        with self.assertRaises(ImportError):
            MoERouterStats()

    def test_create_triton_gqa_attention_raises(self):
        """Test create_triton_gqa_attention raises ImportError."""
        from tepid_h1.modeling import create_triton_gqa_attention
        with self.assertRaises(ImportError):
            create_triton_gqa_attention(None)

    def test_create_triton_delta_memory_raises(self):
        """Test create_triton_delta_memory raises ImportError."""
        from tepid_h1.modeling import create_triton_delta_memory
        with self.assertRaises(ImportError):
            create_triton_delta_memory(None)

    def test_create_triton_moe_raises(self):
        """Test create_triton_moe raises ImportError."""
        from tepid_h1.modeling import create_triton_moe
        with self.assertRaises(ImportError):
            create_triton_moe(None)

    def test_create_sequence_mixer_raises(self):
        """Test create_sequence_mixer raises ImportError."""
        from tepid_h1.modeling import create_sequence_mixer
        with self.assertRaises(ImportError):
            create_sequence_mixer(None, None)

    def test_create_channel_mixer_raises(self):
        """Test create_channel_mixer raises ImportError."""
        from tepid_h1.modeling import create_channel_mixer
        with self.assertRaises(ImportError):
            create_channel_mixer(None, None)

    def test_get_backend_info_returns_default(self):
        """Test get_backend_info returns default info when triton not installed."""
        from tepid_h1.modeling import get_backend_info
        info = get_backend_info()
        self.assertEqual(info["backend"], "reference")
        self.assertFalse(info["cuda_available"])

    def test_backend_config_stub_exists(self):
        """Test BackendConfig stub class exists."""
        from tepid_h1.modeling import BackendConfig
        self.assertTrue(issubclass(BackendConfig, object))

    def test_backend_type_stub_exists(self):
        """Test BackendType stub class exists."""
        from tepid_h1.modeling import BackendType
        self.assertTrue(issubclass(BackendType, object))

    def test_create_channel_mixer_raises(self):
        """Test create_channel_mixer raises ImportError."""
        from tepid_h1.modeling import create_channel_mixer
        with self.assertRaises(ImportError):
            create_channel_mixer(None, None)


if __name__ == "__main__":
    unittest.main()
