"""Tests for export module with full coverage."""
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
            content = config_path.read_text()
            self.assertIn("vocab_size", content)

    def test_export_safe_tensor_with_metadata(self):
        from tepid_h1.config import TepidH1Config
        from tepid_h1.export import ModelExporter
        config = TepidH1Config.smoke()
        model = torch.nn.Linear(config.hidden_size, config.vocab_size)
        exporter = ModelExporter(model, config)
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "model.safetensors"
            exporter.export_safe_tensor(output_path, metadata={"author": "test"})
            config_path = Path(tmpdir) / "config.json"
            content = config_path.read_text()
            self.assertIn("author", content)

    def test_export_torchscript_with_input(self):
        from tepid_h1.config import TepidH1Config
        from tepid_h1.export import ModelExporter
        config = TepidH1Config.smoke()
        model = torch.nn.Linear(config.hidden_size, config.vocab_size)
        exporter = ModelExporter(model, config)
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "model.pt"
            example_input = torch.randn(1, 4, config.hidden_size)
            result = exporter.export_torchscript(output_path, example_input=example_input)
            self.assertTrue(result.exists())

    def test_export_torchscript_without_input(self):
        from tepid_h1.config import TepidH1Config
        from tepid_h1.export import ModelExporter
        config = TepidH1Config.smoke()
        model = torch.nn.Linear(config.hidden_size, config.vocab_size)
        exporter = ModelExporter(model, config)
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "model.pt"
            result = exporter.export_torchscript(output_path)
            self.assertTrue(result.exists())

    @unittest.skipUnless(torch.cuda.is_available(), "ONNX requires GPU")
    def test_export_onnx(self):
        from tepid_h1.config import TepidH1Config
        from tepid_h1.export import ModelExporter
        config = TepidH1Config.smoke()
        model = torch.nn.Linear(config.hidden_size, config.vocab_size)
        exporter = ModelExporter(model, config)
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "model.onnx"
            result = exporter.export_onnx(output_path, input_shape=(1, 4))
            self.assertTrue(result.exists())

    def test_export_for_inference(self):
        from tepid_h1.config import TepidH1Config
        from tepid_h1.export import ModelExporter
        config = TepidH1Config.smoke()
        model = torch.nn.Linear(config.hidden_size, config.vocab_size)
        exporter = ModelExporter(model, config)
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir) / "exports"
            exports = exporter.export_for_inference(output_dir, formats=["safetensors"])
            self.assertIn("safetensors", exports)
            self.assertTrue(exports["safetensors"].exists())

    @unittest.skipUnless(torch.cuda.is_available(), "ONNX requires GPU")
    def test_export_for_inference_multiple_formats(self):
        from tepid_h1.config import TepidH1Config
        from tepid_h1.export import ModelExporter
        config = TepidH1Config.smoke()
        model = torch.nn.Linear(config.hidden_size, config.vocab_size)
        exporter = ModelExporter(model, config)
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir) / "exports"
            exports = exporter.export_for_inference(
                output_dir,
                formats=["torchscript", "safetensors"],
            )
            self.assertIn("torchscript", exports)
            self.assertIn("safetensors", exports)
            self.assertTrue(exports["torchscript"].exists())
            self.assertTrue(exports["safetensors"].exists())

    def test_export_config_all_fields(self):
        from tepid_h1.config import TepidH1Config
        from tepid_h1.export import ModelExporter
        config = TepidH1Config.smoke()
        model = torch.nn.Linear(config.hidden_size, config.vocab_size)
        exporter = ModelExporter(model, config)
        export_config = exporter.get_export_config()
        self.assertIn("vocab_size", export_config)
        self.assertIn("hidden_size", export_config)
        self.assertIn("num_layers", export_config)
        self.assertIn("num_query_heads", export_config)
        self.assertIn("num_kv_heads", export_config)
        self.assertIn("head_dim", export_config)


if __name__ == "__main__":
    unittest.main()
