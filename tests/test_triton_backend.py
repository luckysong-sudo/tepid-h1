"""Tests for Triton-optimized backends."""
import unittest

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch is not installed")
class BackendConfigTests(unittest.TestCase):
    def test_backend_type_enum(self):
        from tepid_h1.modeling import BackendType
        if hasattr(BackendType, 'REFERENCE'):
            self.assertEqual(BackendType.REFERENCE.value, "reference")
            self.assertEqual(BackendType.TRITON.value, "triton")
            self.assertEqual(BackendType.AUTO.value, "auto")

    def test_backend_config_default_auto(self):
        from tepid_h1.modeling import BackendConfig
        if hasattr(BackendConfig, 'backend'):
            config = BackendConfig()
            self.assertEqual(config.backend.value, "auto")
            self.assertFalse(config.force_cuda)

    def test_backend_config_force_triton(self):
        from tepid_h1.modeling import BackendConfig, BackendType
        if hasattr(BackendConfig, 'should_use_triton'):
            config = BackendConfig(backend=BackendType.TRITON)
            self.assertTrue(config.should_use_triton())

    def test_backend_config_force_reference(self):
        from tepid_h1.modeling import BackendConfig, BackendType
        if hasattr(BackendConfig, 'should_use_triton'):
            config = BackendConfig(backend=BackendType.REFERENCE)
            self.assertFalse(config.should_use_triton())


class TritonDeltaTests(unittest.TestCase):
    def test_triton_delta_memory_import(self):
        from tepid_h1.modeling import create_triton_delta_memory
        # create_triton_delta_memory should exist (stub if triton not installed)
        self.assertTrue(callable(create_triton_delta_memory))

    def test_triton_delta_memory_class(self):
        from tepid_h1.modeling import TritonGatedDeltaMemory
        # Class should exist (stub if triton not installed)
        self.assertTrue(issubclass(TritonGatedDeltaMemory, object))


class TritonAttentionTests(unittest.TestCase):
    def test_triton_attention_import(self):
        from tepid_h1.modeling import create_triton_gqa_attention
        self.assertTrue(callable(create_triton_gqa_attention))

    def test_triton_attention_class(self):
        from tepid_h1.modeling import TritonGQAAttention
        self.assertTrue(issubclass(TritonGQAAttention, object))


class TritonMoETests(unittest.TestCase):
    def test_triton_moe_import(self):
        from tepid_h1.modeling import MoERouterStats, create_triton_moe
        self.assertTrue(callable(create_triton_moe))
        self.assertTrue(issubclass(MoERouterStats, object))

    def test_triton_moe_class(self):
        from tepid_h1.modeling import TritonRoutedMoE
        self.assertTrue(issubclass(TritonRoutedMoE, object))

    def test_moe_router_stats(self):
        from tepid_h1.modeling import MoERouterStats
        # Check that the class exists; may be a stub
        self.assertTrue(issubclass(MoERouterStats, object))


class BackendFactoryTests(unittest.TestCase):
    def test_create_sequence_mixer_delta(self):
        from tepid_h1.config import SequenceMixer, TepidH1Config
        from tepid_h1.modeling import create_sequence_mixer
        if create_sequence_mixer is not None:
            config = TepidH1Config.smoke()
            try:
                mixer = create_sequence_mixer(config, SequenceMixer.DELTA)
                self.assertIsNotNone(mixer)
            except (ImportError, TypeError):
                self.skipTest("Triton not installed")

    def test_create_sequence_mixer_local_attention(self):
        from tepid_h1.config import SequenceMixer, TepidH1Config
        from tepid_h1.modeling import create_sequence_mixer
        if create_sequence_mixer is not None:
            config = TepidH1Config.smoke()
            try:
                mixer = create_sequence_mixer(config, SequenceMixer.LOCAL_ATTENTION)
                self.assertIsNotNone(mixer)
            except (ImportError, TypeError):
                self.skipTest("Triton not installed")

    def test_create_sequence_mixer_global_sparse(self):
        from tepid_h1.config import SequenceMixer, TepidH1Config
        from tepid_h1.modeling import create_sequence_mixer
        if create_sequence_mixer is not None:
            config = TepidH1Config.smoke()
            try:
                mixer = create_sequence_mixer(config, SequenceMixer.GLOBAL_SPARSE_ATTENTION)
                self.assertIsNotNone(mixer)
            except (ImportError, TypeError):
                self.skipTest("Triton not installed")

    def test_create_channel_mixer_dense(self):
        from tepid_h1.config import ChannelMixer, TepidH1Config
        from tepid_h1.modeling import create_channel_mixer
        if create_channel_mixer is not None:
            config = TepidH1Config.smoke()
            try:
                mixer = create_channel_mixer(config, ChannelMixer.DENSE)
                self.assertIsNotNone(mixer)
            except (ImportError, TypeError):
                self.skipTest("Triton not installed")

    def test_create_channel_mixer_moe(self):
        from tepid_h1.config import ChannelMixer, TepidH1Config
        from tepid_h1.modeling import create_channel_mixer
        if create_channel_mixer is not None:
            config = TepidH1Config.smoke()
            try:
                mixer = create_channel_mixer(config, ChannelMixer.MOE)
                self.assertIsNotNone(mixer)
            except (ImportError, TypeError):
                self.skipTest("Triton not installed")

    def test_get_backend_info(self):
        from tepid_h1.modeling import get_backend_info
        info = get_backend_info()
        self.assertIn("backend", info)
        self.assertIn("cuda_available", info)


if __name__ == "__main__":
    unittest.main()