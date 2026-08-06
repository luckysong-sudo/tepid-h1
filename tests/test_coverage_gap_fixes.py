"""Tests for CLI and experiments coverage gaps."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock

try:
    import torch
except ImportError:
    torch = None


class TestCLITokenizerBenchmark(unittest.TestCase):
    """Test tokenizer-benchmark command path coverage."""

    def test_load_tokenizer_success(self):
        """Test _load_tokenizer returns tokenizer when installed."""
        from tepid_h1.cli import _load_tokenizer

        mock_tokenizer = MagicMock()
        mock_tokenizer.get_vocab_size.return_value = 64000

        # Create a temp tokenizer module
        mock_tokenizers = MagicMock()
        mock_tokenizers.Tokenizer = MagicMock()
        mock_tokenizers.Tokenizer.from_file.return_value = mock_tokenizer

        with patch.dict('sys.modules', {'tokenizers': mock_tokenizers}):
            result = _load_tokenizer(Path("/fake/path.json"))
            self.assertEqual(result, mock_tokenizer)

    def test_parse_candidate_edge_cases(self):
        """Test _parse_candidate with edge case values."""
        from tepid_h1.cli import _parse_candidate

        # Test with large vocab size
        size, path = _parse_candidate("96000=/path/to/large.vocab.json")
        self.assertEqual(size, 96000)
        self.assertEqual(path.name, "large.vocab.json")

        # Test with underscore path
        size, path = _parse_candidate("32000=/path/to/my_vocab.json")
        self.assertEqual(size, 32000)
        self.assertEqual(path.name, "my_vocab.json")

    def test_write_payload_empty_dict(self):
        """Test _write_payload with empty dict."""
        import io
        import sys
        from tepid_h1.cli import _write_payload

        old_stdout = sys.stdout
        sys.stdout = io.StringIO()
        try:
            _write_payload({}, None)
            output = sys.stdout.getvalue()
            self.assertEqual(output.strip(), "{}")
        finally:
            sys.stdout = old_stdout


@unittest.skipIf(torch is None, "PyTorch is not installed")
class TestTrainingCoverageGaps(unittest.TestCase):
    """Test training module coverage gaps."""

    def test_serialized_model_config_tepid(self):
        """Test _serialized_model_config with TepidH1CausalLM."""
        from tepid_h1.training import _serialized_model_config
        from tepid_h1.modeling import TepidH1CausalLM
        from tepid_h1.config import TepidH1Config

        config = TepidH1Config.smoke()
        model = TepidH1CausalLM(config)
        result = _serialized_model_config(model)
        self.assertIn("vocab_size", result)
        self.assertIn("hidden_size", result)

    def test_evaluation_loss_none_raises(self):
        """Test evaluation raises when output.loss is None."""
        from tepid_h1.training import evaluate_causal_lm, NonFiniteTrainingError
        from tepid_h1.config import TepidH1Config
        from tepid_h1.modeling import TepidH1CausalLM

        config = TepidH1Config.smoke()
        model = TepidH1CausalLM(config)
        input_ids = torch.randint(0, config.vocab_size, (2, 6))
        batches = [input_ids]

        # Monkey-patch to return None loss
        original_forward = model.forward

        def none_loss_forward(*args, **kwargs):
            # Return a dummy object with loss=None
            class DummyOutput:
                loss = None
            return DummyOutput()

        model.forward = none_loss_forward
        try:
            with self.assertRaises(NonFiniteTrainingError):
                evaluate_causal_lm(model, batches)
        finally:
            model.forward = original_forward

    def test_load_checkpoint_scheduler_step_mismatch(self):
        """Test load_checkpoint raises when scheduler step doesn't match."""
        from tepid_h1.training import load_checkpoint, save_checkpoint, WarmupCosineScheduler
        from tepid_h1.config import TepidH1Config
        from tepid_h1.modeling import TepidH1CausalLM

        config = TepidH1Config.smoke()
        model = TepidH1CausalLM(config)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        scheduler = WarmupCosineScheduler(optimizer, warmup_steps=0, total_steps=10)

        with tempfile.NamedTemporaryFile(suffix='.pt', delete=False) as f:
            checkpoint_path = f.name

        try:
            # Save checkpoint at step 5
            save_checkpoint(checkpoint_path, model=model, optimizer=optimizer, scheduler=scheduler, step=5)

            # Create new model and load with mismatched scheduler step
            model2 = TepidH1CausalLM(config)
            optimizer2 = torch.optim.AdamW(model2.parameters(), lr=1e-3)
            scheduler2 = WarmupCosineScheduler(optimizer2, warmup_steps=0, total_steps=10)
            # Set completed_steps to mismatch
            scheduler2.completed_steps = 3

            with self.assertRaisesRegex(ValueError, "scheduler step does not match"):
                load_checkpoint(checkpoint_path, model=model2, scheduler=scheduler2)
        finally:
            Path(checkpoint_path).unlink(missing_ok=True)

    def test_save_checkpoint_with_metadata(self):
        """Test save_checkpoint with metadata."""
        from tepid_h1.training import save_checkpoint
        from tepid_h1.config import TepidH1Config
        from tepid_h1.modeling import TepidH1CausalLM

        config = TepidH1Config.smoke()
        model = TepidH1CausalLM(config)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

        with tempfile.NamedTemporaryFile(suffix='.pt', delete=False) as f:
            checkpoint_path = f.name

        try:
            save_checkpoint(
                checkpoint_path,
                model=model,
                optimizer=optimizer,
                scheduler=None,
                step=10,
                metadata={"custom_key": "custom_value"}
            )
            # Verify checkpoint was saved
            self.assertTrue(Path(checkpoint_path).exists())
        finally:
            Path(checkpoint_path).unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
