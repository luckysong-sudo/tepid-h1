"""Tests for export module."""
import tempfile
import unittest
from pathlib import Path

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch is not installed")
class ModelExporterTests(unittest.TestCase):
    def test_get_export_config(self):
        from tepid_h1.config import TepidH1Config
        from tepid_h1.export import ModelExporter
        config = TepidH1Config.smoke()
        model = torch.nn.Linear(10, 10)
        exporter = ModelExporter(model, config)
        export_config = exporter.get_export_config()
        self.assertEqual(export_config["vocab_size"], config.vocab_size)
        self.assertEqual(export_config["num_layers"], config.num_layers)

    def test_export_safe_tensor(self):
        from tepid_h1.config import TepidH1Config
        from tepid_h1.export import ModelExporter
        config = TepidH1Config.smoke()
        model = torch.nn.Linear(config.hidden_size, config.vocab_size)
        exporter = ModelExporter(model, config)
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "model.safetensors"
            exporter.export_safe_tensor(output_path)
            self.assertTrue(output_path.exists())
            config_path = Path(tmpdir) / "config.json"
            self.assertTrue(config_path.exists())


if __name__ == "__main__":
    unittest.main()