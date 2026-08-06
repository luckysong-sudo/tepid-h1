"""Tests for Triton backend configuration (requires GPU/triton)."""
import unittest
from importlib.util import find_spec

_HAS_TRITON = find_spec("triton") is not None


@unittest.skipIf(not _HAS_TRITON, "Triton not installed")
class TritonBackendConfigTests(unittest.TestCase):
    """Test BackendConfig and factory functions with GPU."""

    def test_backend_type_enum_values(self):
        from tepid_h1.modeling.triton_backend import BackendType

        self.assertEqual(BackendType.REFERENCE.value, "reference")
        self.assertEqual(BackendType.TRITON.value, "triton")
        self.assertEqual(BackendType.AUTO.value, "auto")

    def test_backend_config_default(self):
        from tepid_h1.modeling.triton_backend import BackendConfig

        config = BackendConfig()
        self.assertEqual(config.backend.value, "auto")
        self.assertFalse(config.force_cuda)

    def test_backend_config_force_triton(self):
        from tepid_h1.modeling.triton_backend import BackendConfig, BackendType

        config = BackendConfig(backend=BackendType.TRITON)
        self.assertTrue(config.should_use_triton())

    def test_backend_config_force_reference(self):
        from tepid_h1.modeling.triton_backend import BackendConfig, BackendType

        config = BackendConfig(backend=BackendType.REFERENCE)
        self.assertFalse(config.should_use_triton())

    def test_create_sequence_mixer_delta(self):
        from tepid_h1.config import SequenceMixer, TepidH1Config
        from tepid_h1.modeling.triton_backend import (
            BackendConfig,
            BackendType,
            create_sequence_mixer,
        )

        config = TepidH1Config.smoke()
        backend_config = BackendConfig(backend=BackendType.REFERENCE)

        mixer = create_sequence_mixer(config, SequenceMixer.DELTA, backend_config)
        self.assertIsNotNone(mixer)

    def test_create_sequence_mixer_local_attention(self):
        from tepid_h1.config import SequenceMixer, TepidH1Config
        from tepid_h1.modeling.triton_backend import (
            BackendConfig,
            BackendType,
            create_sequence_mixer,
        )

        config = TepidH1Config.smoke()
        backend_config = BackendConfig(backend=BackendType.REFERENCE)

        mixer = create_sequence_mixer(config, SequenceMixer.LOCAL_ATTENTION, backend_config)
        self.assertIsNotNone(mixer)

    def test_create_sequence_mixer_global_sparse(self):
        from tepid_h1.config import SequenceMixer, TepidH1Config
        from tepid_h1.modeling.triton_backend import (
            BackendConfig,
            BackendType,
            create_sequence_mixer,
        )

        config = TepidH1Config.smoke()
        backend_config = BackendConfig(backend=BackendType.REFERENCE)

        mixer = create_sequence_mixer(config, SequenceMixer.GLOBAL_SPARSE_ATTENTION, backend_config)
        self.assertIsNotNone(mixer)

    def test_create_sequence_mixer_unknown(self):
        from tepid_h1.config import TepidH1Config
        from tepid_h1.modeling.triton_backend import BackendConfig, create_sequence_mixer

        config = TepidH1Config.smoke()
        backend_config = BackendConfig()

        with self.assertRaises(ValueError):
            create_sequence_mixer(config, "unknown", backend_config)

    def test_create_channel_mixer_dense(self):
        from tepid_h1.config import ChannelMixer, TepidH1Config
        from tepid_h1.modeling.triton_backend import (
            BackendConfig,
            BackendType,
            create_channel_mixer,
        )

        config = TepidH1Config.smoke()
        backend_config = BackendConfig(backend=BackendType.REFERENCE)

        mixer = create_channel_mixer(config, ChannelMixer.DENSE, backend_config)
        self.assertIsNotNone(mixer)

    def test_create_channel_mixer_moe(self):
        from tepid_h1.config import ChannelMixer, TepidH1Config
        from tepid_h1.modeling.triton_backend import (
            BackendConfig,
            BackendType,
            create_channel_mixer,
        )

        config = TepidH1Config.smoke()
        backend_config = BackendConfig(backend=BackendType.REFERENCE)

        mixer = create_channel_mixer(config, ChannelMixer.MOE, backend_config)
        self.assertIsNotNone(mixer)

    def test_create_channel_mixer_unknown(self):
        from tepid_h1.config import TepidH1Config
        from tepid_h1.modeling.triton_backend import BackendConfig, create_channel_mixer

        config = TepidH1Config.smoke()
        backend_config = BackendConfig()

        with self.assertRaises(ValueError):
            create_channel_mixer(config, "unknown", backend_config)

    def test_get_backend_info_default(self):
        from tepid_h1.modeling.triton_backend import get_backend_info

        info = get_backend_info()
        self.assertIn("backend", info)
        self.assertIn("cuda_available", info)
        self.assertIn("using_triton", info)

    def test_get_backend_info_triton(self):
        from tepid_h1.modeling.triton_backend import BackendConfig, BackendType, get_backend_info

        backend_config = BackendConfig(backend=BackendType.TRITON)
        info = get_backend_info(backend_config)
        self.assertEqual(info["backend"], "triton")
        self.assertTrue(info["using_triton"])

    def test_get_backend_info_reference(self):
        from tepid_h1.modeling.triton_backend import BackendConfig, BackendType, get_backend_info

        backend_config = BackendConfig(backend=BackendType.REFERENCE)
        info = get_backend_info(backend_config)
        self.assertEqual(info["backend"], "reference")
        self.assertFalse(info["using_triton"])


if __name__ == "__main__":
    unittest.main()
