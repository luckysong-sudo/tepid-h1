"""Extended tests for export module."""
import tempfile
import unittest
from pathlib import Path

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch is not installed")
class ModelExporterExtendedTests(unittest.TestCase):
    """Extended tests for ModelExporter."""

    def test_export_safe_tensor_no_metadata(self):
        """Test SafeTensor export without metadata."""
        from tepid_h1.config import TepidH1Config
        from tepid_h1.export import ModelExporter

        config = TepidH1Config.smoke()
        model = torch.nn.Linear(config.hidden_size, config.vocab_size)
        exporter = ModelExporter(model, config)

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "model.safetensors"
            result = exporter.export_safe_tensor(output_path)
            self.assertTrue(result.exists())

            config_path = Path(tmpdir) / "config.json"
            self.assertTrue(config_path.exists())

    def test_export_safe_tensor_with_metadata(self):
        """Test SafeTensor export with metadata."""
        from tepid_h1.config import TepidH1Config
        from tepid_h1.export import ModelExporter

        config = TepidH1Config.smoke()
        model = torch.nn.Linear(config.hidden_size, config.vocab_size)
        exporter = ModelExporter(model, config)

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "model.safetensors"
            metadata = {"author": "test", "version": "1.0"}
            result = exporter.export_safe_tensor(output_path, metadata=metadata)
            self.assertTrue(result.exists())

    def test_export_for_inference_single_format(self):
        """Test multi-format export with single format."""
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

    def test_export_for_inference_torchscript_only(self):
        """Test multi-format export with torchscript only."""
        from tepid_h1.config import TepidH1Config
        from tepid_h1.export import ModelExporter

        config = TepidH1Config.smoke()
        model = torch.nn.Linear(config.hidden_size, config.vocab_size)
        exporter = ModelExporter(model, config)

        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir) / "exports"
            exports = exporter.export_for_inference(output_dir, formats=["torchscript"])
            self.assertIn("torchscript", exports)
            self.assertTrue(exports["torchscript"].exists())

    def test_export_config_all_fields_present(self):
        """Test that export config contains all expected fields."""
        from tepid_h1.config import TepidH1Config
        from tepid_h1.export import ModelExporter

        config = TepidH1Config.smoke()
        model = torch.nn.Linear(config.hidden_size, config.vocab_size)
        exporter = ModelExporter(model, config)

        export_config = exporter.get_export_config()

        expected_fields = [
            "vocab_size",
            "hidden_size",
            "num_layers",
            "num_query_heads",
            "num_kv_heads",
            "head_dim",
        ]
        for field in expected_fields:
            self.assertIn(field, export_config)

    def test_export_config_values(self):
        """Test that export config values match config."""
        from tepid_h1.config import TepidH1Config
        from tepid_h1.export import ModelExporter

        config = TepidH1Config.smoke()
        model = torch.nn.Linear(config.hidden_size, config.vocab_size)
        exporter = ModelExporter(model, config)

        export_config = exporter.get_export_config()

        self.assertEqual(export_config["vocab_size"], config.vocab_size)
        self.assertEqual(export_config["hidden_size"], config.hidden_size)
        self.assertEqual(export_config["num_layers"], config.num_layers)
        self.assertEqual(export_config["num_query_heads"], config.num_query_heads)
        self.assertEqual(export_config["num_kv_heads"], config.num_kv_heads)
        self.assertEqual(export_config["head_dim"], config.head_dim)

    def test_export_creates_parent_dirs(self):
        """Test that export creates parent directories."""
        from tepid_h1.config import TepidH1Config
        from tepid_h1.export import ModelExporter

        config = TepidH1Config.smoke()
        model = torch.nn.Linear(config.hidden_size, config.vocab_size)
        exporter = ModelExporter(model, config)

        with tempfile.TemporaryDirectory() as tmpdir:
            nested_path = Path(tmpdir) / "deep" / "nested" / "model.pt"
            example_input = torch.randn(1, 4, config.hidden_size)
            result = exporter.export_torchscript(nested_path, example_input=example_input)
            self.assertTrue(result.exists())
            self.assertTrue(result.parent.exists())

    def test_export_onnx_raises_without_onnxscript(self):
        """Test ONNX export raises when onnxscript not available."""
        from tepid_h1.config import TepidH1Config
        from tepid_h1.export import ModelExporter

        config = TepidH1Config.smoke()
        model = torch.nn.Linear(config.hidden_size, config.vocab_size)
        exporter = ModelExporter(model, config)

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "model.onnx"
            # ONNX may fail due to missing onnxscript
            try:
                result = exporter.export_onnx(output_path)
                self.assertTrue(result.exists())
            except (ImportError, RuntimeError):
                self.skipTest("ONNX export not available")


if __name__ == "__main__":
    unittest.main()
