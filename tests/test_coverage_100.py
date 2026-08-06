"""Tests to improve coverage for tepid-h1 project.

This test file targets previously uncovered code paths to maximize test coverage.
"""
import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch
from torch import nn


# ============================================================================
# stats.py:45 - Empty line handling in load_paired_corpus_records
# ============================================================================
class TestStatsCoverage:
    """Test stats module edge cases."""

    def test_load_paired_corpus_with_empty_lines(self):
        """Test that empty lines are skipped (line 45)."""
        from tepid_h1.data.stats import load_paired_corpus_records

        with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False) as f:
            f.write('{"id": "1", "source_id": "s1", "domain": "d1", "token_ids": [1, 2, 3]}\n')
            f.write('\n')  # Empty line - should be skipped (line 45)
            f.write('  \n')  # Whitespace only - should be skipped
            f.write('{"id": "2", "source_id": "s1", "domain": "d1", "token_ids": [4, 5, 6]}\n')
            temp_path = f.name

        try:
            records = load_paired_corpus_records(temp_path)
            assert len(records) == 2
            assert records[0]["id"] == "1"
            assert records[1]["id"] == "2"
        finally:
            Path(temp_path).unlink()

    def test_load_paired_corpus_invalid_json(self):
        """Test JSONDecodeError handling."""
        from tepid_h1.data.stats import load_paired_corpus_records

        with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False) as f:
            f.write('not valid json\n')
            temp_path = f.name

        try:
            with pytest.raises(ValueError, match="invalid JSON"):
                load_paired_corpus_records(temp_path)
        finally:
            Path(temp_path).unlink()

    def test_load_paired_corpus_missing_field(self):
        """Test missing required field."""
        from tepid_h1.data.stats import load_paired_corpus_records

        with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False) as f:
            f.write('{"id": "1", "source_id": "s1"}\n')  # Missing domain and token_ids
            temp_path = f.name

        try:
            with pytest.raises(ValueError, match="missing field"):
                load_paired_corpus_records(temp_path)
        finally:
            Path(temp_path).unlink()


# ============================================================================
# tokenizer_benchmark.py:116 - Empty token_ids handling
# ============================================================================
class TestTokenizerBenchmarkCoverage:
    """Test tokenizer benchmark edge cases."""

    def test_empty_token_ids_raises(self):
        """Test that empty token_ids raises ValueError (line 116)."""
        from dataclasses import dataclass

        from tepid_h1.data.tokenizer_benchmark import benchmark_candidate

        @dataclass
        class Sample:
            text: str
            domain: str

        samples = [Sample(text="hello", domain="test")]

        def encode(text):
            return []  # Return empty tokens

        with pytest.raises(ValueError, match="emitted no tokens"):
            benchmark_candidate(
                name="test_tokenizer",
                vocab_size=64000,
                encode=encode,
                samples=samples,
            )


# ============================================================================
# cli.py - Additional command coverage
# ============================================================================
class TestCLICoverage:
    """Test CLI command branches."""

    def test_plan_command_output(self):
        """Test plan command output."""
        import sys

        from tepid_h1.cli import main

        with patch.object(sys, 'argv', ['cli', 'plan']):
            result = main()
            assert result == 0

    def test_data_audit_command(self):
        """Test data-audit command."""
        import sys

        from tepid_h1.cli import main

        inventory = {
            "schema_version": 1,
            "inventory_id": "inv-1",
            "sources": [
                {"id": "s1", "name": "test", "sha256": "abc123"}
            ]
        }

        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump(inventory, f)
            temp_path = f.name

        try:
            with patch.object(sys, 'argv', ['cli', 'data-audit', temp_path]):
                result = main()
                assert result in [0, 2]
        finally:
            Path(temp_path).unlink()

    def test_decontaminate_command(self):
        """Test decontaminate command."""
        import sys

        from tepid_h1.cli import main

        with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False) as f1:
            f1.write('{"id": "1", "source_id": "s1", "domain": "d1", "text": "hello world"}\n')
            path1 = f1.name

        with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False) as f2:
            f2.write('{"id": "2", "source_id": "s2", "domain": "d2", "text": "goodbye world"}\n')
            path2 = f2.name

        try:
            with patch.object(sys, 'argv', [
                'cli', 'decontaminate',
                '--training', path1,
                '--benchmark', path2
            ]):
                result = main()
                assert result in [0, 3]
        finally:
            Path(path1).unlink()
            Path(path2).unlink()


# ============================================================================
# delta_backend.py - Validation config coverage
# ============================================================================
class TestDeltaBackendCoverage:
    """Test delta backend validation edge cases."""

    def test_invalid_backend_value(self):
        """Test invalid backend value raises ValueError."""
        from tepid_h1.evaluation.delta_backend import DeltaBackendValidationConfig

        with pytest.raises(ValueError, match="backend must be"):
            DeltaBackendValidationConfig(backend="invalid")

    def test_invalid_device_value(self):
        """Test invalid device value raises ValueError."""
        from tepid_h1.evaluation.delta_backend import DeltaBackendValidationConfig

        with pytest.raises(ValueError, match="device must be"):
            DeltaBackendValidationConfig(device="invalid")

    def test_invalid_dtype_value(self):
        """Test invalid dtype value raises ValueError."""
        from tepid_h1.evaluation.delta_backend import DeltaBackendValidationConfig

        with pytest.raises(ValueError, match="dtype must be"):
            DeltaBackendValidationConfig(dtype="invalid")

    def test_cpu_requires_float32(self):
        """Test CPU device requires float32."""
        from tepid_h1.evaluation.delta_backend import DeltaBackendValidationConfig

        with pytest.raises(ValueError, match="CPU Delta validation"):
            DeltaBackendValidationConfig(device="cpu", dtype="bfloat16")

    def test_invalid_batch_size(self):
        """Test invalid batch size raises ValueError."""
        from tepid_h1.evaluation.delta_backend import DeltaBackendValidationConfig

        with pytest.raises(ValueError, match="batch_size must be positive"):
            DeltaBackendValidationConfig(batch_size=0)

    def test_invalid_sequence_length(self):
        """Test invalid sequence length raises ValueError."""
        from tepid_h1.evaluation.delta_backend import DeltaBackendValidationConfig

        with pytest.raises(ValueError, match="sequence_length must be between"):
            DeltaBackendValidationConfig(sequence_length=1)

        with pytest.raises(ValueError, match="sequence_length must be between"):
            DeltaBackendValidationConfig(sequence_length=8193)

    def test_invalid_iterations(self):
        """Test invalid iterations raises ValueError."""
        from tepid_h1.evaluation.delta_backend import DeltaBackendValidationConfig

        with pytest.raises(ValueError, match="iterations must be between"):
            DeltaBackendValidationConfig(iterations=0)

        with pytest.raises(ValueError, match="iterations must be between"):
            DeltaBackendValidationConfig(iterations=101)

    def test_invalid_target_device_label(self):
        """Test empty target_device_label raises ValueError."""
        from tepid_h1.evaluation.delta_backend import DeltaBackendValidationConfig

        with pytest.raises(ValueError, match="target_device_label must be non-empty"):
            DeltaBackendValidationConfig(target_device_label="   ")


# ============================================================================
# experiments.py - Various edge cases
# ============================================================================
class TestExperimentsCoverage:
    """Test experiments edge cases."""

    def test_validate_corpus_record_empty_string_field(self):
        """Test _validate_corpus_record with empty string fields."""
        from tepid_h1.experiments import _validate_corpus_record

        with pytest.raises(ValueError, match="requires non-empty string"):
            _validate_corpus_record({"id": "", "source_id": "s1", "domain": "d1", "token_ids": [1, 2, 3]}, line_number=1, sequence_length=3, vocab_size=100)

        with pytest.raises(ValueError, match="requires non-empty string"):
            _validate_corpus_record({"id": "1", "source_id": "   ", "domain": "d1", "token_ids": [1, 2, 3]}, line_number=1, sequence_length=3, vocab_size=100)

        with pytest.raises(ValueError, match="requires non-empty string"):
            _validate_corpus_record({"id": "1", "source_id": "s1", "domain": "", "token_ids": [1, 2, 3]}, line_number=1, sequence_length=3, vocab_size=100)

    def test_validate_corpus_record_insufficient_tokens(self):
        """Test _validate_corpus_record with insufficient tokens."""
        from tepid_h1.experiments import _validate_corpus_record

        with pytest.raises(ValueError, match="requires at least 5 token_ids"):
            _validate_corpus_record({"id": "1", "source_id": "s1", "domain": "d1", "token_ids": [1, 2]}, line_number=1, sequence_length=5, vocab_size=100)

    def test_validate_corpus_record_invalid_token_id(self):
        """Test _validate_corpus_record with invalid token IDs."""
        from tepid_h1.experiments import _validate_corpus_record

        with pytest.raises(ValueError, match="token_ids must be integers"):
            _validate_corpus_record({"id": "1", "source_id": "s1", "domain": "d1", "token_ids": [1, 2, 200]}, line_number=1, sequence_length=3, vocab_size=100)

        with pytest.raises(ValueError, match="token_ids must be integers"):
            _validate_corpus_record({"id": "1", "source_id": "s1", "domain": "d1", "token_ids": [1, 2, True]}, line_number=1, sequence_length=3, vocab_size=100)

    def test_records_to_batches(self):
        """Test _records_to_batches function."""
        from dataclasses import dataclass

        from tepid_h1.experiments import _records_to_batches

        @dataclass
        class Config:
            steps: int = 2
            batch_size: int = 2
            sequence_length: int = 3

        records = [
            {"id": "1", "source_id": "s1", "domain": "d1", "token_ids": [1, 2, 3, 4, 5]},
            {"id": "2", "source_id": "s1", "domain": "d1", "token_ids": [6, 7, 8, 9, 10]},
            {"id": "3", "source_id": "s1", "domain": "d1", "token_ids": [11, 12, 13, 14, 15]},
            {"id": "4", "source_id": "s1", "domain": "d1", "token_ids": [16, 17, 18, 19, 20]},
        ]

        batches = _records_to_batches(records, Config())
        assert len(batches) == 2
        assert batches[0].shape == (2, 3)

    def test_records_to_batches_with_start_step(self):
        """Test _records_to_batches with start_step."""
        from dataclasses import dataclass

        from tepid_h1.experiments import _records_to_batches

        @dataclass
        class Config:
            steps: int = 1
            batch_size: int = 1
            sequence_length: int = 3

        records = [
            {"id": "1", "source_id": "s1", "domain": "d1", "token_ids": [1, 2, 3]},
            {"id": "2", "source_id": "s1", "domain": "d1", "token_ids": [4, 5, 6]},
        ]

        batches = _records_to_batches(records, Config(), start_step=1)
        assert batches[0][0, 0].item() == 4

    def test_validate_governed_split_isolation_same_file(self):
        """Test isolation validation with same file."""
        from dataclasses import dataclass

        from tepid_h1.experiments import validate_governed_split_isolation

        @dataclass
        class MockCorpus:
            file_sha256: str
            source_id: str
            record_ids: tuple

        training = MockCorpus("abc", "s1", ("1", "2"))
        validation = MockCorpus("abc", "s2", ("3", "4"))

        with pytest.raises(ValueError, match="corpus files must be different"):
            validate_governed_split_isolation(training, validation)

    def test_validate_governed_split_isolation_same_source(self):
        """Test isolation validation with same source_id."""
        from dataclasses import dataclass

        from tepid_h1.experiments import validate_governed_split_isolation

        @dataclass
        class MockCorpus:
            file_sha256: str
            source_id: str
            record_ids: tuple

        training = MockCorpus("abc", "s1", ("1", "2"))
        validation = MockCorpus("def", "s1", ("3", "4"))

        with pytest.raises(ValueError, match="different source_id"):
            validate_governed_split_isolation(training, validation)

    def test_validate_governed_split_isolation_overlapping_ids(self):
        """Test isolation validation with overlapping record IDs."""
        from dataclasses import dataclass

        from tepid_h1.experiments import validate_governed_split_isolation

        @dataclass
        class MockCorpus:
            file_sha256: str
            source_id: str
            record_ids: tuple

        training = MockCorpus("abc", "s1", ("1", "2", "3"))
        validation = MockCorpus("def", "s2", ("3", "4", "5"))

        with pytest.raises(ValueError, match="overlap"):
            validate_governed_split_isolation(training, validation)


# ============================================================================
# mixed_precision.py - Additional coverage
# ============================================================================
class TestMixedPrecisionCoverage:
    """Test mixed precision edge cases."""

    def test_scale_loss_without_scaler(self):
        """Test scale_loss when scaler is None."""
        import torch

        from tepid_h1.mixed_precision import MixedPrecisionConfig, MixedPrecisionManager

        config = MixedPrecisionConfig(enabled=False)
        manager = MixedPrecisionManager(config)

        loss = torch.tensor(1.5)
        result = manager.scale_loss(loss)
        assert torch.equal(result, loss)

    def test_unscale_grads_without_scaler(self):
        """Test unscale_grads when scaler is None."""
        from tepid_h1.mixed_precision import MixedPrecisionConfig, MixedPrecisionManager

        config = MixedPrecisionConfig(enabled=False)
        manager = MixedPrecisionManager(config)

        optimizer = MagicMock()
        manager.unscale_grads(optimizer)

    def test_step_without_scaler(self):
        """Test step when scaler is None."""
        from tepid_h1.mixed_precision import MixedPrecisionConfig, MixedPrecisionManager

        config = MixedPrecisionConfig(enabled=False)
        manager = MixedPrecisionManager(config)

        optimizer = MagicMock()
        manager.step(optimizer)

    def test_to_device_fp16(self):
        """Test to_device with FP16 mode."""
        import torch

        from tepid_h1.mixed_precision import (
            MixedPrecisionConfig,
            MixedPrecisionManager,
            PrecisionMode,
        )

        config = MixedPrecisionConfig(enabled=True, mode=PrecisionMode.FP16)
        manager = MixedPrecisionManager(config)

        tensor = torch.tensor([1.0, 2.0, 3.0])
        result = manager.to_device(tensor, torch.device("cpu"))
        assert result.dtype == torch.float16


# ============================================================================
# training.py - Edge cases
# ============================================================================
class TestTrainingCoverage:
    """Test training edge cases."""

    def test_evaluate_empty_batches(self):
        """Test evaluate_causal_lm with empty batches."""
        from tepid_h1.training import evaluate_causal_lm

        with pytest.raises(ValueError, match="requires at least one batch"):
            evaluate_causal_lm(MagicMock(), ())

    def test_save_checkpoint_invalid_step(self):
        """Test save_checkpoint with invalid step."""
        from tepid_h1.training import save_checkpoint

        with pytest.raises(ValueError, match="checkpoint step must be non-negative"):
            save_checkpoint("/tmp/test.pt", model=MagicMock(), optimizer=MagicMock(), step=-1)

    def test_load_checkpoint_unsupported_schema(self):
        """Test load_checkpoint with unsupported schema."""
        import tempfile
        from pathlib import Path

        from tepid_h1.training import load_checkpoint

        with tempfile.NamedTemporaryFile(suffix='.pt', delete=False) as f:
            torch.save({"schema_version": 99}, f.name)
            temp_path = f.name

        try:
            with pytest.raises(ValueError, match="unsupported checkpoint schema"):
                load_checkpoint(temp_path, model=MagicMock(), optimizer=MagicMock())
        finally:
            Path(temp_path).unlink()

    def test_load_checkpoint_invalid_step_type(self):
        """Test load_checkpoint with invalid step type."""
        import tempfile
        from pathlib import Path

        from tepid_h1.config import TepidH1Config
        from tepid_h1.modeling import TepidH1CausalLM
        from tepid_h1.training import load_checkpoint

        config = TepidH1Config.smoke()
        model = TepidH1CausalLM(config)

        with tempfile.NamedTemporaryFile(suffix='.pt', delete=False) as f:
            torch.save({
                "schema_version": 1,
                "config": config.to_dict(),
                "step": "invalid",
                "model_state": model.state_dict(),
                "optimizer_state": None,
                "scheduler_state": None,
                "rng_state": torch.get_rng_state(),
            }, f.name)
            temp_path = f.name

        try:
            with pytest.raises(ValueError, match="checkpoint step must be a non-negative integer"):
                load_checkpoint(temp_path, model=model, optimizer=MagicMock())
        finally:
            Path(temp_path).unlink()

    def test_load_checkpoint_invalid_metadata_type(self):
        """Test load_checkpoint with invalid metadata type."""
        import tempfile
        from pathlib import Path

        from tepid_h1.config import TepidH1Config
        from tepid_h1.modeling import TepidH1CausalLM
        from tepid_h1.training import load_checkpoint

        config = TepidH1Config.smoke()
        model = TepidH1CausalLM(config)

        with tempfile.NamedTemporaryFile(suffix='.pt', delete=False) as f:
            torch.save({
                "schema_version": 1,
                "config": config.to_dict(),
                "step": 0,
                "metadata": "not a dict",
                "model_state": model.state_dict(),
                "optimizer_state": None,
                "scheduler_state": None,
                "rng_state": torch.get_rng_state(),
            }, f.name)
            temp_path = f.name

        try:
            with pytest.raises(TypeError, match="checkpoint metadata must be a mapping"):
                load_checkpoint(temp_path, model=model, optimizer=MagicMock())
        finally:
            Path(temp_path).unlink()

    def test_load_checkpoint_invalid_model_state(self):
        """Test load_checkpoint with invalid model_state type."""
        import tempfile
        from pathlib import Path

        from tepid_h1.config import TepidH1Config
        from tepid_h1.modeling import TepidH1CausalLM
        from tepid_h1.training import load_checkpoint

        config = TepidH1Config.smoke()
        model = TepidH1CausalLM(config)

        with tempfile.NamedTemporaryFile(suffix='.pt', delete=False) as f:
            torch.save({
                "schema_version": 1,
                "config": config.to_dict(),
                "step": 0,
                "metadata": {},
                "model_state": "not a dict",
                "optimizer_state": None,
                "scheduler_state": None,
                "rng_state": torch.get_rng_state(),
            }, f.name)
            temp_path = f.name

        try:
            with pytest.raises(TypeError, match="checkpoint model_state must be a mapping"):
                load_checkpoint(temp_path, model=model, optimizer=MagicMock())
        finally:
            Path(temp_path).unlink()


# ============================================================================
# quantization.py - Edge cases
# ============================================================================
class TestQuantizationCoverage:
    """Test quantization edge cases."""

    def test_pack_int4_zero_tensor(self):
        """Test _pack_int4 with zero tensor."""
        import torch

        from tepid_h1.quantization import _pack_int4

        weights = torch.zeros(4, 4)
        packed = _pack_int4(weights)
        assert packed.shape[0] == 4

    def test_dequantize_int4_empty_last_dim(self):
        """Test _dequantize_int4 with empty last dimension."""
        import torch

        from tepid_h1.quantization import _dequantize_int4

        packed = torch.zeros(4, 0, dtype=torch.uint8)
        scales = torch.ones(4, 1)
        zeros = None

        result = _dequantize_int4(packed, scales, zeros, (4, 0), torch.float32, 128)
        assert result.shape[0] == 4

    def test_dequantize_tensor_without_zeros(self):
        """Test _dequantize_tensor without zeros."""
        import torch

        from tepid_h1.quantization import _dequantize_tensor

        quantized = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        scales = torch.tensor([[2.0], [4.0]])
        zeros = None

        result = _dequantize_tensor(quantized, scales, zeros, torch.float32, 2)
        expected = torch.tensor([[2.0, 4.0], [12.0, 16.0]])
        assert torch.allclose(result, expected)

    def test_quantize_model_with_skip_layers(self):
        """Test quantize_model with skip_layers."""

        from tepid_h1.quantization import QuantizationConfig, quantize_model

        class SimpleModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear1 = nn.Linear(10, 10)
                self.linear2 = nn.Linear(10, 10)
                self.skip_layer = nn.Linear(10, 10)

        model = SimpleModel()
        config = QuantizationConfig()

        quantized = quantize_model(model, config, skip_layers={"skip_layer"})
        assert "linear1" in quantized
        assert "linear2" in quantized
        assert "skip_layer" not in quantized

    def test_quantize_model_no_linear_layers(self):
        """Test quantize_model with no Linear layers."""

        from tepid_h1.quantization import QuantizationConfig, quantize_model

        class NoLinearModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = nn.Conv2d(3, 16, 3)

        model = NoLinearModel()
        config = QuantizationConfig()

        quantized = quantize_model(model, config)
        assert len(quantized) == 0


# ============================================================================
# inference.py - Edge cases
# ============================================================================
class TestInferenceCoverage:
    """Test inference edge cases."""

    def test_generate_config_validation(self):
        """Test GenerateConfig validation."""
        from tepid_h1.inference import GenerateConfig

        config = GenerateConfig(max_new_tokens=64, temperature=1.0)
        assert config.max_new_tokens == 64
        assert config.temperature == 1.0

        with pytest.raises((ValueError, TypeError)):
            GenerateConfig(max_new_tokens=0)

        with pytest.raises(ValueError):
            GenerateConfig(temperature=-1.0)

    def test_inference_engine_init(self):
        """Test InferenceEngine initialization."""
        from tepid_h1.config import TepidH1Config
        from tepid_h1.inference import InferenceEngine
        from tepid_h1.modeling import TepidH1CausalLM

        config = TepidH1Config.smoke()
        model = TepidH1CausalLM(config)
        engine = InferenceEngine(model)
        assert engine.model is model


# ============================================================================
# export.py - Edge cases
# ============================================================================
class TestExportCoverage:
    """Test export edge cases."""

    def test_exporter_init(self):
        """Test ModelExporter initialization."""
        from tepid_h1.export import ModelExporter

        class MockModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(10, 10)

        model = MockModel()
        exporter = ModelExporter(model, config={})
        assert exporter.model is model


# ============================================================================
# zero_gpu.py - Edge cases
# ============================================================================
class TestZeroGPUCoverage:
    """Test zero GPU integration edge cases."""

    def test_zero_gpu_job_config_validation(self):
        """Test ZeroGPUJobConfig validation."""
        from tepid_h1.integrations.zero_gpu import ZeroGPUJobConfig

        config = ZeroGPUJobConfig(steps=2, trials=2)
        assert config.steps == 2
        assert config.trials == 2

        with pytest.raises(ValueError, match="steps must be between"):
            ZeroGPUJobConfig(steps=6)

        with pytest.raises(ValueError, match="trials must be between"):
            ZeroGPUJobConfig(trials=4)

        with pytest.raises(ValueError, match="dtype must be"):
            ZeroGPUJobConfig(dtype="invalid")


# ============================================================================
# logging_utils.py - Edge cases
# ============================================================================
class TestLoggingUtilsCoverage:
    """Test logging utilities edge cases."""

    def test_setup_logging(self):
        """Test setup_logging with valid level."""
        import logging

        from tepid_h1.logging_utils import setup_logging

        logger = setup_logging(level="DEBUG")
        assert logger.level == logging.DEBUG

    def test_text_formatter(self):
        """Test text formatter."""
        import logging

        from tepid_h1.logging_utils import _TextFormatter

        formatter = _TextFormatter()
        record = logging.LogRecord(
            name="test", level=logging.INFO, pathname="", lineno=0,
            msg="test message", args=(), exc_info=None
        )
        output = formatter.format(record)
        assert "test message" in output

    def test_json_formatter(self):
        """Test JSON formatter."""
        import logging

        from tepid_h1.logging_utils import _JsonFormatter

        formatter = _JsonFormatter()
        record = logging.LogRecord(
            name="test", level=logging.WARNING, pathname="", lineno=0,
            msg="warning msg", args=(), exc_info=None
        )
        output = formatter.format(record)
        data = json.loads(output)
        assert data["message"] == "warning msg"
        assert data["level"] == "WARNING"


# ============================================================================
# lora.py - Edge cases
# ============================================================================
class TestLoRACoverage:
    """Test LoRA edge cases."""

    def test_lora_config_validation(self):
        """Test LoRA config validation."""
        from tepid_h1.lora import LoRAConfig

        config = LoRAConfig()
        assert config.r > 0
        assert config.lora_alpha > 0
        assert config.lora_dropout >= 0

        config = LoRAConfig(r=8, lora_alpha=16, lora_dropout=0.1)
        assert config.r == 8
        assert config.lora_alpha == 16
        assert config.lora_dropout == 0.1

        with pytest.raises(ValueError, match="r must be a positive integer"):
            LoRAConfig(r=0)

        with pytest.raises(ValueError, match="lora_alpha must be positive"):
            LoRAConfig(lora_alpha=-1)

        with pytest.raises(ValueError, match="lora_dropout must be in"):
            LoRAConfig(lora_dropout=1.5)

    def test_lora_linear_init(self):
        """Test LoRA linear layer initialization."""
        from tepid_h1.lora import LoRAConfig, LoRALinear

        base_layer = nn.Linear(10, 10)
        config = LoRAConfig(r=4)

        lora_linear = LoRALinear(base_layer, config, module_name="test")
        assert lora_linear.r == 4
        assert hasattr(lora_linear, 'lora_A')
        assert hasattr(lora_linear, 'lora_B')


# ============================================================================
# modeling/__init__.py - Stub classes
# ============================================================================
class TestModelingStubs:
    """Test modeling stub classes when Triton is not available."""

    def test_triton_stub_raises_import_error(self):
        """Test that Triton stub classes raise ImportError."""
        from tepid_h1.modeling import TritonGatedDeltaMemory, TritonGQAAttention, TritonRoutedMoE

        for cls in [TritonGatedDeltaMemory, TritonGQAAttention, TritonRoutedMoE]:
            with pytest.raises(ImportError, match="Triton is not installed"):
                cls(None)


# ============================================================================
# cache.py - Edge cases
# ============================================================================
class TestCacheCoverage:
    """Test cache edge cases."""

    def test_cache_empty_init(self):
        """Test cache with empty initialization."""
        from tepid_h1.modeling.cache import AttentionCache

        cache = AttentionCache()
        assert cache.k_cache is None
        assert cache.v_cache is None

    def test_cache_k_requires_v(self):
        """Test that k_cache requires v_cache."""
        import torch

        from tepid_h1.modeling.cache import AttentionCache

        with pytest.raises(ValueError, match="k_cache requires v_cache"):
            AttentionCache(k_cache=torch.randn(1, 2, 4, 8))

    def test_cache_v_requires_k(self):
        """Test that v_cache requires k_cache."""
        import torch

        from tepid_h1.modeling.cache import AttentionCache

        with pytest.raises(ValueError, match="v_cache requires k_cache"):
            AttentionCache(v_cache=torch.randn(1, 2, 4, 8))

    def test_cache_to_device(self):
        """Test cache device transfer."""
        import torch

        from tepid_h1.modeling.cache import AttentionCache

        cache = AttentionCache(
            k_cache=torch.randn(2, 4, 8, 16),
            v_cache=torch.randn(2, 4, 8, 16)
        )
        result = cache.to(device=torch.device("cpu"))
        assert result is cache

    def test_cache_update_first_update(self):
        """Test cache first update."""
        import torch

        from tepid_h1.modeling.cache import AttentionCache

        cache = AttentionCache()
        k_new = torch.randn(1, 2, 4, 8)
        v_new = torch.randn(1, 2, 4, 8)
        result_k, _result_v = cache.update(k_new, v_new)
        assert cache.seq_len == 2
        assert result_k.shape == (1, 2, 4, 8)

    def test_cache_reset(self):
        """Test cache reset."""
        import torch

        from tepid_h1.modeling.cache import AttentionCache

        cache = AttentionCache(
            k_cache=torch.randn(1, 2, 4, 8),
            v_cache=torch.randn(1, 2, 4, 8)
        )
        cache.reset()
        assert cache.k_cache is None
        assert cache.v_cache is None
        assert cache.seq_len == 0

    def test_cache_is_empty(self):
        """Test cache is_empty property."""
        from tepid_h1.modeling.cache import AttentionCache

        cache = AttentionCache()
        assert cache.is_empty is True

        cache.k_cache = torch.randn(1, 2, 4, 8)
        cache.v_cache = torch.randn(1, 2, 4, 8)
        assert cache.is_empty is False

    def test_cache_state_dict(self):
        """Test cache state_dict and load_state_dict."""
        import torch

        from tepid_h1.modeling.cache import AttentionCache

        cache = AttentionCache(
            k_cache=torch.randn(1, 2, 4, 8),
            v_cache=torch.randn(1, 2, 4, 8)
        )

        state = cache.state_dict
        assert "k_cache" in state
        assert "v_cache" in state
        assert state["seq_len"] == 4

        new_cache = AttentionCache()
        new_cache.load_state_dict(state)
        assert new_cache.seq_len == 4


# ============================================================================
# layers.py - Edge cases
# ============================================================================
class TestLayersCoverage:
    """Test layers edge cases."""

    def test_swi_glu_forward(self):
        """Test SwiGLU forward pass."""
        import torch

        from tepid_h1.modeling.layers import SwiGLU

        swiglu = SwiGLU(hidden_size=64, intermediate_size=128)
        x = torch.randn(2, 8, 64)
        output = swiglu(x)
        assert output.shape == (2, 8, 64)

    def test_rms_norm(self):
        """Test RMSNorm forward pass."""
        import torch

        from tepid_h1.modeling.layers import RMSNorm

        norm = RMSNorm(hidden_size=64, eps=1e-6)
        x = torch.randn(2, 8, 64)
        output = norm(x)
        assert output.shape == (2, 8, 64)

    def test_moerouter_stats(self):
        """Test MoERouterStats balance report."""
        import torch

        from tepid_h1.modeling.layers import MoERouterStats

        stats = MoERouterStats(
            expert_counts=torch.tensor([10, 20, 30, 40]),
            router_probabilities=torch.tensor([[0.1, 0.2, 0.3, 0.4]])
        )
        report = stats.balance_report()
        assert "total_assignments" in report
        assert "active_experts" in report

    def test_moerouter_stats_invalid_cv(self):
        """Test MoERouterStats with invalid max_load_cv."""
        import torch

        from tepid_h1.modeling.layers import MoERouterStats

        stats = MoERouterStats(
            expert_counts=torch.tensor([10, 20, 30, 40]),
            router_probabilities=torch.tensor([[0.1, 0.2, 0.3, 0.4]])
        )
        with pytest.raises(ValueError, match="max_load_cv must be non-negative"):
            stats.balance_report(max_load_cv=-0.1)


# ============================================================================
# retrieval.py - Edge cases
# ============================================================================
class TestRetrievalCoverage:
    """Test retrieval edge cases."""

    def test_generate_retrieval_suite(self):
        """Test generate_retrieval_suite."""
        from tepid_h1.evaluation.retrieval import generate_retrieval_suite

        suite = generate_retrieval_suite(lengths=[8192], positions=[0.5], seed=42)
        assert len(suite) == 1
        assert suite[0].case_id is not None

    def test_generate_retrieval_suite_invalid_lengths(self):
        """Test generate_retrieval_suite with invalid lengths."""
        from tepid_h1.evaluation.retrieval import generate_retrieval_suite

        with pytest.raises(ValueError, match="retrieval lengths must contain"):
            generate_retrieval_suite(lengths=[16])

    def test_retrieval_case_record_methods(self):
        """Test RetrievalCase record methods."""
        from tepid_h1.evaluation.retrieval import RetrievalCase

        case = RetrievalCase(
            case_id="test-1",
            target_tokens=100,
            insertion_fraction=0.5,
            insertion_index=50,
            prompt="What is the capital of France?",
            expected_answer="Paris"
        )

        prompt_record = case.prompt_record()
        assert prompt_record["case_id"] == "test-1"
        assert prompt_record["task"] == "key_value_exact_retrieval"

        answer_record = case.answer_record()
        assert answer_record["answer"] == "Paris"
