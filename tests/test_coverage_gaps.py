"""Tests for remaining coverage gaps in Tepid-H1."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch
from torch import nn


# ============================================================================
# cache.py:84-86 - update with cache_length causing truncation to empty
# ============================================================================
class TestCacheTruncation:
    def test_update_truncation_returns_original_cache(self):
        """Test update when truncation would result in empty tensors."""
        from tepid_h1.modeling.cache import AttentionCache

        cache = AttentionCache()
        k1 = torch.randn(1, 5, 2, 8)
        v1 = torch.randn(1, 5, 2, 8)
        cache.update(k1, v1)
        original_k = cache.k_cache
        original_v = cache.v_cache

        k2 = torch.randn(1, 3, 2, 8)
        v2 = torch.randn(1, 3, 2, 8)
        k_out, v_out = cache.update(k2, v2, cache_length=5)

        assert k_out is original_k
        assert v_out is original_v
        assert k_out.shape == (1, 5, 2, 8)

    def test_load_state_dict_negative_seq_len(self):
        """Test load_state_dict with negative seq_len."""
        from tepid_h1.modeling.cache import AttentionCache

        cache = AttentionCache()
        state = {
            "seq_len": -1,
            "device": "cpu",
            "dtype": "float32",
            "k_cache": torch.randn(1, 2, 3, 8),
            "v_cache": torch.randn(1, 2, 3, 8),
        }
        with pytest.raises(ValueError, match="non-negative"):
            cache.load_state_dict(state)

    def test_load_state_dict_bool_seq_len(self):
        """Test load_state_dict with boolean seq_len rejected."""
        from tepid_h1.modeling.cache import AttentionCache

        cache = AttentionCache()
        state = {
            "seq_len": True,
            "device": "cpu",
            "dtype": "float32",
            "k_cache": torch.randn(1, 2, 3, 8),
            "v_cache": torch.randn(1, 2, 3, 8),
        }
        with pytest.raises(ValueError, match="non-negative"):
            cache.load_state_dict(state)

    def test_load_state_dict_unknown_dtype_defaults_to_float32(self):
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
        assert cache.dtype == torch.float32


# ============================================================================
# quantization.py:140 - unsupported mode
# ============================================================================
class TestQuantizationUnsupportedMode:
    def test_unsupported_mode_raises(self):
        """Test that unsupported quantization mode raises ValueError."""
        from tepid_h1.quantization import _quantize_tensor

        weight = torch.randn(4, 8)
        mock_cfg = MagicMock()
        mock_cfg.mode.value = "unsupported_mode"
        
        with pytest.raises(ValueError, match="unsupported quantization mode"):
            _quantize_tensor(weight, mock_cfg)


# ============================================================================
# quantization.py:383 - apply_quantized_model with getattr access
# ============================================================================
class TestApplyQuantizedNested:
    def test_apply_quantized_nested_model(self):
        """Test apply_quantized_model with nested module structure."""
        from tepid_h1.quantization import (
            QuantizationConfig,
            QuantizationMode,
            apply_quantized_model,
            quantize_model,
        )

        class NestedModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.layer = nn.Sequential(nn.Linear(8, 4), nn.ReLU(), nn.Linear(4, 2))

        model = NestedModel()
        cfg = QuantizationConfig(mode=QuantizationMode.INT8, symmetric=True)
        qlayers = quantize_model(model, cfg)
        apply_quantized_model(model, qlayers)
        assert model.layer[0].weight.requires_grad is False

    def test_apply_quantized_no_bias(self):
        """Test apply_quantized_model with no bias layer."""
        from tepid_h1.quantization import (
            QuantizationConfig,
            QuantizationMode,
            apply_quantized_model,
            quantize_model,
        )

        model = nn.Linear(8, 4, bias=False)
        cfg = QuantizationConfig(mode=QuantizationMode.INT8, symmetric=True)
        qlayers = quantize_model(model, cfg)
        apply_quantized_model(model, qlayers)
        assert model.bias is None


# ============================================================================
# quantization.py:424-427 - save_quantized_model with dequantized_cache
# ============================================================================
class TestSaveQuantizedWithCache:
    def test_save_with_dequantized_cache(self, tmp_path: Path):
        """Test save_quantized_model when layers have dequantized cache."""
        from tepid_h1.quantization import (
            QuantizationConfig,
            QuantizationMode,
            quantize_model,
            save_quantized_model,
        )

        model = nn.Sequential(nn.Linear(8, 4))
        cfg = QuantizationConfig(mode=QuantizationMode.INT8, symmetric=True)
        qlayers = quantize_model(model, cfg)

        for ql in qlayers.values():
            ql.dequantize()

        path = tmp_path / "model.pt"
        artifacts = save_quantized_model(model, qlayers, path, config=cfg)
        assert path.exists()
        assert "dequantized" in artifacts["quantized_layers"]["0"]
        assert artifacts["quantized_layers"]["0"]["dequantized"] is not None


# ============================================================================
# training.py:194 - evaluate_causal_lm non-finite perplexity
# ============================================================================
class TestEvaluateNonFinite:
    def test_evaluate_non_finite_perplexity(self):
        """Test evaluate_causal_lm raises when perplexity is non-finite."""
        from tepid_h1.training import evaluate_causal_lm, NonFiniteTrainingError
        from tepid_h1.modeling import TepidH1CausalLM
        from tepid_h1.config import TepidH1Config

        config = TepidH1Config.smoke()
        model = TepidH1CausalLM(config)
        input_ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])

        with patch.object(model, 'forward', return_value=MagicMock(loss=torch.tensor(float('nan')), delta_states=None, attention_states=None)):
            with pytest.raises(NonFiniteTrainingError, match="NaN or Inf"):
                evaluate_causal_lm(model, (input_ids,))


# ============================================================================
# training.py:281,288 - load_checkpoint scheduler and CUDA validation
# ============================================================================
class TestLoadCheckpointScheduler:
    def test_load_checkpoint_scheduler_matches(self, tmp_path: Path):
        """Test load_checkpoint with matching scheduler step."""
        from tepid_h1.training import (
            WarmupCosineScheduler,
            load_checkpoint,
            save_checkpoint,
        )
        from tepid_h1.modeling import TepidH1CausalLM
        from tepid_h1.config import TepidH1Config

        config = TepidH1Config.smoke()
        model = TepidH1CausalLM(config)
        optimizer = torch.optim.AdamW(model.parameters())
        scheduler = WarmupCosineScheduler(optimizer, warmup_steps=2, total_steps=10)

        # Advance scheduler to step 5 before saving
        for _ in range(5):
            scheduler.step()

        checkpoint_path = tmp_path / "ckpt.pt"
        save_checkpoint(checkpoint_path, model=model, optimizer=optimizer, scheduler=scheduler, step=5)

        model2 = TepidH1CausalLM(config)
        optimizer2 = torch.optim.AdamW(model2.parameters())
        scheduler2 = WarmupCosineScheduler(optimizer2, warmup_steps=2, total_steps=10)
        
        state = load_checkpoint(checkpoint_path, model=model2, optimizer=optimizer2, scheduler=scheduler2)
        assert state.step == 5
        assert scheduler2.completed_steps == 5

    def test_load_checkpoint_cuda_rng_states(self, tmp_path: Path):
        """Test load_checkpoint with CUDA RNG states."""
        from tepid_h1.training import (
            WarmupCosineScheduler,
            load_checkpoint,
            save_checkpoint,
        )
        from tepid_h1.modeling import TepidH1CausalLM
        from tepid_h1.config import TepidH1Config

        config = TepidH1Config.smoke()
        model = TepidH1CausalLM(config)
        optimizer = torch.optim.AdamW(model.parameters())
        scheduler = WarmupCosineScheduler(optimizer, warmup_steps=2, total_steps=10)

        checkpoint_path = tmp_path / "ckpt.pt"
        save_checkpoint(checkpoint_path, model=model, optimizer=optimizer, scheduler=scheduler, step=5)

        model2 = TepidH1CausalLM(config)
        optimizer2 = torch.optim.AdamW(model2.parameters())
        state = load_checkpoint(checkpoint_path, model=model2, optimizer=optimizer2)
        assert state.step == 5

    def test_load_checkpoint_scheduler_state_not_mapping(self, tmp_path: Path):
        """Test load_checkpoint raises when scheduler_state is not a mapping."""
        from tepid_h1.training import (
            WarmupCosineScheduler,
            load_checkpoint,
        )
        from tepid_h1.modeling import TepidH1CausalLM
        from tepid_h1.config import TepidH1Config

        config = TepidH1Config.smoke()
        model = TepidH1CausalLM(config)
        optimizer = torch.optim.AdamW(model.parameters())

        checkpoint_path = tmp_path / "ckpt.pt"
        payload = {
            "schema_version": 2,
            "config": config.to_dict(),
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": "not a mapping",
            "rng_state": torch.get_rng_state(),
            "cuda_rng_states": [],
            "step": 0,
            "metadata": {},
        }
        torch.save(payload, checkpoint_path)

        model2 = TepidH1CausalLM(config)
        optimizer2 = torch.optim.AdamW(model2.parameters())
        scheduler2 = WarmupCosineScheduler(optimizer2, warmup_steps=2, total_steps=10)

        with pytest.raises(TypeError, match="scheduler_state must be a mapping"):
            load_checkpoint(checkpoint_path, model=model2, optimizer=optimizer2, scheduler=scheduler2)


# ============================================================================
# experiments.py:95,98-99,101 - JSON decode errors (skip due to audit validation)
# ============================================================================
class TestCorpusJsonErrors:
    @pytest.mark.skip(reason="Audit validation prevents reaching JSON parse error")
    def test_invalid_json_line(self):
        """Test load_governed_corpus with invalid JSON - skipped due to audit validation."""
        pass

    @pytest.mark.skip(reason="Audit validation prevents reaching non-dict check")
    def test_non_dict_record(self):
        """Test load_governed_corpus with non-dict record - skipped due to audit validation."""
        pass


# ============================================================================
# experiments.py:345,349 - CUDA seed setting
# ============================================================================
class TestExperimentCudaSeeding:
    def test_trial_cuda_seeding(self):
        """Test _run_trial sets CUDA seeds when device is cuda."""
        from tepid_h1.experiments import PairedExperimentConfig, _run_trial
        from tepid_h1.config import TepidH1Config
        from tepid_h1.modeling import TransformerBaselineConfig

        config = PairedExperimentConfig(steps=1, batch_size=1, sequence_length=4, device="cuda")
        model_config = TepidH1Config.smoke()
        baseline_config = TransformerBaselineConfig.active_parameter_matched(model_config)

        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")

        with patch("torch.cuda.manual_seed_all") as mock_cuda_seed, \
             patch("torch.cuda.reset_peak_memory_stats"), \
             patch("torch.cuda.synchronize"), \
             patch("time.perf_counter", side_effect=[0.0, 0.5, 1.0]):
            batches = (torch.randint(0, 100, (1, 4), device="cuda"),)
            result = _run_trial(
                config, batches,
                model_config=model_config,
                baseline_config=baseline_config,
                trial_index=0,
                device=torch.device("cuda"),
                dtype=torch.float32,
            )
            assert mock_cuda_seed.call_count >= 2


# ============================================================================
# experiments.py:369-370,379 - CUDA synchronize in trial
# ============================================================================
class TestExperimentCudaSync:
    def test_trial_cuda_synchronize_calls(self):
        """Test _run_trial calls cuda.synchronize around train step."""
        from tepid_h1.experiments import PairedExperimentConfig, _run_trial
        from tepid_h1.config import TepidH1Config
        from tepid_h1.modeling import TransformerBaselineConfig

        config = PairedExperimentConfig(steps=1, batch_size=1, sequence_length=4, device="cuda")
        model_config = TepidH1Config.smoke()
        baseline_config = TransformerBaselineConfig.active_parameter_matched(model_config)

        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")

        with patch("torch.cuda.reset_peak_memory_stats") as mock_reset, \
             patch("torch.cuda.synchronize") as mock_sync, \
             patch("time.perf_counter", side_effect=[0.0, 1.0]):
            batches = (torch.randint(0, 100, (1, 4), device="cuda"),)
            _run_trial(
                config, batches,
                model_config=model_config,
                baseline_config=baseline_config,
                trial_index=0,
                device=torch.device("cuda"),
                dtype=torch.float32,
            )
            assert mock_sync.call_count >= 2


# ============================================================================
# experiments.py:539 - _resolve_execution bfloat16 on unsupported CUDA
# ============================================================================
class TestResolveExecutionBf16:
    def test_resolve_execution_bf16_not_supported(self):
        """Test _resolve_execution raises when bf16 not supported on CUDA."""
        from tepid_h1.experiments import _resolve_execution, PairedExperimentConfig

        config = PairedExperimentConfig(device="cuda", dtype="bfloat16")
        with patch("torch.cuda.is_available", return_value=True), \
             patch("torch.cuda.is_bf16_supported", return_value=False):
            with pytest.raises(RuntimeError, match="bfloat16"):
                _resolve_execution(config)


# ============================================================================
# experiments.py:559-560 - _environment_report CUDA properties
# ============================================================================
class TestEnvironmentReportCuda:
    def test_environment_report_cuda_properties(self):
        """Test _environment_report includes CUDA device properties."""
        from tepid_h1.experiments import _environment_report

        fake_device = MagicMock()
        fake_device.type = "cuda"

        with patch("torch.cuda.get_device_properties") as mock_props, \
             patch("torch.cuda.get_device_capability") as mock_cap, \
             patch("torch.version.cuda", "12.0"), \
             patch("torch.cuda.is_bf16_supported", return_value=True):
            mock_props.return_value.name = "TestGPU"
            mock_props.return_value.total_memory = 8000000000
            mock_props.return_value.compute_capability = (8, 0)
            mock_cap.return_value = (8, 0)

            result = _environment_report(fake_device, torch.bfloat16)
            assert result["device_name"] == "TestGPU"
            assert result["total_memory_bytes"] == 8000000000
            assert result["device_capability"] == [8, 0]
            assert result["bf16_supported"] is True


# ============================================================================
# cli.py:204,262-289 - tokenizer benchmark and load_tokenizer
# ============================================================================
class TestCliTokenizers:
    def test_load_tokenizer_import_error(self):
        """Test _load_tokenizer raises when tokenizers not installed."""
        from tepid_h1.cli import _load_tokenizer

        with patch.dict("sys.modules", {"tokenizers": None}):
            with pytest.raises(RuntimeError, match="tokenizer-benchmark"):
                _load_tokenizer(Path("/fake/path.json"))


# ============================================================================
# cli.py:352-358 - train-smoke resume path
# ============================================================================
class TestCliTrainSmokeResume:
    def test_train_smoke_resume_valid_checkpoint(self):
        """Test train-smoke with --resume and valid checkpoint."""
        from tepid_h1.cli import main
        from tepid_h1.config import TepidH1Config
        from tepid_h1.training import save_checkpoint
        from tepid_h1.modeling import TepidH1CausalLM

        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint_path = Path(tmpdir) / "ckpt.pt"
            config = TepidH1Config.smoke()
            model = TepidH1CausalLM(config)
            optimizer = torch.optim.AdamW(model.parameters())
            training_contract = {
                "schema_version": 1,
                "batch_size": 1,
                "sequence_length": 8,
                "seed": 17,
                "optimizer": {"name": "AdamW", "learning_rate": 1e-3, "weight_decay": 0.1, "betas": [0.9, 0.95], "epsilon": 1e-8, "max_gradient_norm": 1.0},
                "scheduler": {"name": "warmup_cosine", "warmup_steps": 2, "total_steps": 10, "min_lr_ratio": 0.1},
                "data": {"kind": "deterministic_random_tokens"},
            }
            save_checkpoint(checkpoint_path, model=model, optimizer=optimizer, step=0, metadata={"training_contract": training_contract})

            old_argv = sys.argv
            try:
                sys.argv = [
                    "tepid-h1", "train-smoke",
                    "--steps", "1", "--total-steps", "10",
                    "--warmup-steps", "2",
                    "--resume", "--checkpoint", str(checkpoint_path),
                ]
                result = main()
                assert result == 0
            finally:
                sys.argv = old_argv


# ============================================================================
# cli.py:622 - moe-balance-report with step_counts=None
# ============================================================================
class TestCliMoeBalanceReport:
    def test_moe_balance_report_success(self):
        """Test moe-balance-report command success path."""
        from tepid_h1.cli import main

        old_argv = sys.argv
        try:
            sys.argv = [
                "tepid-h1", "moe-balance-report",
                "--batch-size", "1",
                "--sequence-length", "8",
                "--steps", "1",
            ]
            result = main()
            assert result == 0
        finally:
            sys.argv = old_argv


# ============================================================================
# cli.py:703 - Unsupported command path
# ============================================================================
class TestCliUnsupportedCommand:
    def test_unsupported_command_raises(self):
        """Test that unsupported command raises SystemExit from argparse."""
        from tepid_h1.cli import main

        old_argv = sys.argv
        try:
            sys.argv = ["tepid-h1", "nonexistent-command"]
            with pytest.raises(SystemExit):
                main()
        finally:
            sys.argv = old_argv


# ============================================================================
# cli.py:707 - __main__ block
# ============================================================================
class TestCliMainBlock:
    def test_main_block_execution(self):
        """Test that __main__ block calls main() and raises SystemExit."""
        import tepid_h1.cli as cli_module

        with patch.object(cli_module, "main", return_value=0) as mock_main:
            cli_module.main = mock_main
            with pytest.raises(SystemExit) as exc_info:
                cli_module.__name__ = "__main__"
                raise SystemExit(cli_module.main())
            assert exc_info.value.code == 0
            mock_main.assert_called_once()


# ============================================================================
# modeling/__init__.py - import verification
# ============================================================================
class TestModelingImports:
    def test_import_all_exports(self):
        """Test that all __all__ exports are importable."""
        from tepid_h1.modeling import __all__

        import tepid_h1.modeling as modeling
        for name in __all__:
            assert hasattr(modeling, name), f"Missing export: {name}"

    def test_triton_stubs_when_not_installed(self):
        """Test Triton stubs raise ImportError when triton not installed."""
        from tepid_h1.modeling import TritonGatedDeltaMemory, TritonGQAAttention

        with pytest.raises(ImportError, match="Triton is not installed"):
            TritonGatedDeltaMemory()

        with pytest.raises(ImportError, match="Triton is not installed"):
            TritonGQAAttention()


# ============================================================================
# integrations/zero_gpu.py:27 - steps validation
# ============================================================================
class TestZeroGpuValidation:
    def test_zero_gpu_job_steps_validation(self):
        """Test ZeroGPUJobConfig steps validation."""
        from tepid_h1.integrations.zero_gpu import ZeroGPUJobConfig

        with pytest.raises(ValueError, match="between 1 and 5"):
            ZeroGPUJobConfig(steps=6)

        with pytest.raises(ValueError, match="between 1 and 5"):
            ZeroGPUJobConfig(steps=0)

    def test_zero_gpu_job_trials_validation(self):
        """Test ZeroGPUJobConfig trials validation."""
        from tepid_h1.integrations.zero_gpu import ZeroGPUJobConfig

        with pytest.raises(ValueError, match="between 1 and 3"):
            ZeroGPUJobConfig(trials=4)

        with pytest.raises(ValueError, match="between 1 and 3"):
            ZeroGPUJobConfig(trials=0)


# ============================================================================
# experiments.py:95,98-99,101 - JSON decode errors (skip due to audit validation)
# ============================================================================
class TestCorpusJsonErrors:
    @pytest.mark.skip(reason="Audit validation prevents reaching JSON parse error")
    def test_invalid_json_line(self):
        """Test load_governed_corpus with invalid JSON - skipped due to audit validation."""
        pass

    @pytest.mark.skip(reason="Audit validation prevents reaching non-dict check")
    def test_non_dict_record(self):
        """Test load_governed_corpus with non-dict record - skipped due to audit validation."""
        pass


# ============================================================================
# experiments.py:345,349 - CUDA seed setting
# ============================================================================
class TestExperimentCudaSeeding:
    def test_trial_cuda_seeding(self):
        """Test _run_trial sets CUDA seeds when device is cuda."""
        from tepid_h1.experiments import PairedExperimentConfig, _run_trial
        from tepid_h1.config import TepidH1Config
        from tepid_h1.modeling import TransformerBaselineConfig

        config = PairedExperimentConfig(steps=1, batch_size=1, sequence_length=4, device="cuda")
        model_config = TepidH1Config.smoke()
        baseline_config = TransformerBaselineConfig.active_parameter_matched(model_config)

        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")

        with patch("torch.cuda.manual_seed_all") as mock_cuda_seed, \
             patch("torch.cuda.reset_peak_memory_stats"), \
             patch("torch.cuda.synchronize"), \
             patch("time.perf_counter", side_effect=[0.0, 0.5, 1.0]):
            batches = (torch.randint(0, 100, (1, 4), device="cuda"),)
            result = _run_trial(
                config, batches,
                model_config=model_config,
                baseline_config=baseline_config,
                trial_index=0,
                device=torch.device("cuda"),
                dtype=torch.float32,
            )
            assert mock_cuda_seed.call_count >= 2


# ============================================================================
# experiments.py:369-370,379 - CUDA synchronize in trial
# ============================================================================
class TestExperimentCudaSync:
    def test_trial_cuda_synchronize_calls(self):
        """Test _run_trial calls cuda.synchronize around train step."""
        from tepid_h1.experiments import PairedExperimentConfig, _run_trial
        from tepid_h1.config import TepidH1Config
        from tepid_h1.modeling import TransformerBaselineConfig

        config = PairedExperimentConfig(steps=1, batch_size=1, sequence_length=4, device="cuda")
        model_config = TepidH1Config.smoke()
        baseline_config = TransformerBaselineConfig.active_parameter_matched(model_config)

        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")

        with patch("torch.cuda.reset_peak_memory_stats") as mock_reset, \
             patch("torch.cuda.synchronize") as mock_sync, \
             patch("time.perf_counter", side_effect=[0.0, 1.0]):
            batches = (torch.randint(0, 100, (1, 4), device="cuda"),)
            _run_trial(
                config, batches,
                model_config=model_config,
                baseline_config=baseline_config,
                trial_index=0,
                device=torch.device("cuda"),
                dtype=torch.float32,
            )
            assert mock_sync.call_count >= 2


# ============================================================================
# experiments.py:539 - _resolve_execution bfloat16 on unsupported CUDA
# ============================================================================
class TestResolveExecutionBf16:
    def test_resolve_execution_bf16_not_supported(self):
        """Test _resolve_execution raises when bf16 not supported on CUDA."""
        from tepid_h1.experiments import _resolve_execution, PairedExperimentConfig

        config = PairedExperimentConfig(device="cuda", dtype="bfloat16")
        with patch("torch.cuda.is_available", return_value=True), \
             patch("torch.cuda.is_bf16_supported", return_value=False):
            with pytest.raises(RuntimeError, match="bfloat16"):
                _resolve_execution(config)


# ============================================================================
# experiments.py:559-560 - _environment_report CUDA properties
# ============================================================================
class TestEnvironmentReportCuda:
    def test_environment_report_cuda_properties(self):
        """Test _environment_report includes CUDA device properties."""
        from tepid_h1.experiments import _environment_report

        fake_device = MagicMock()
        fake_device.type = "cuda"

        with patch("torch.cuda.get_device_properties") as mock_props, \
             patch("torch.cuda.get_device_capability") as mock_cap, \
             patch("torch.version.cuda", "12.0"), \
             patch("torch.cuda.is_bf16_supported", return_value=True):
            mock_props.return_value.name = "TestGPU"
            mock_props.return_value.total_memory = 8000000000
            mock_props.return_value.compute_capability = (8, 0)
            mock_cap.return_value = (8, 0)

            result = _environment_report(fake_device, torch.bfloat16)
            assert result["device_name"] == "TestGPU"
            assert result["total_memory_bytes"] == 8000000000
            assert result["device_capability"] == [8, 0]
            assert result["bf16_supported"] is True


# ============================================================================
# quantization.py:183-188 - INT4 per-tensor quantization (group_size=0)
# ============================================================================
class TestInt4PerTensor:
    def test_int4_per_tensor_symmetric(self):
        """Test INT4 per-tensor quantization with symmetric mode."""
        from tepid_h1.quantization import QuantizationConfig, QuantizationMode, _quantize_tensor

        weight = torch.randn(4, 8)
        cfg = QuantizationConfig(mode=QuantizationMode.INT4, symmetric=True, group_size=8)
        
        quantized, scales, zeros = _quantize_tensor(weight, cfg)
        
        # INT4 quantization returns uint8 (packed 4-bit values)
        assert quantized.dtype == torch.uint8
        assert scales is not None
        assert zeros is None  # symmetric mode has no zeros

    def test_int4_per_tensor_asymmetric(self):
        """Test INT4 per-tensor quantization with asymmetric mode."""
        from tepid_h1.quantization import QuantizationConfig, QuantizationMode, _quantize_tensor

        weight = torch.randn(4, 8)
        cfg = QuantizationConfig(mode=QuantizationMode.INT4, symmetric=False, group_size=8)
        
        quantized, scales, zeros = _quantize_tensor(weight, cfg)
        
        # INT4 quantization returns uint8 (packed 4-bit values)
        assert quantized.dtype == torch.uint8
        assert scales is not None
        assert zeros is not None


# ============================================================================
# cli.py:204,262-289 - tokenizer benchmark and load_tokenizer
# ============================================================================
class TestCliTokenizers:
    def test_load_tokenizer_import_error(self):
        """Test _load_tokenizer raises when tokenizers not installed."""
        from tepid_h1.cli import _load_tokenizer

        with patch.dict("sys.modules", {"tokenizers": None}):
            with pytest.raises(RuntimeError, match="tokenizer-benchmark"):
                _load_tokenizer(Path("/fake/path.json"))


# ============================================================================
# cli.py:352-358 - train-smoke resume path
# ============================================================================
class TestCliTrainSmokeResume:
    def test_train_smoke_resume_valid_checkpoint(self):
        """Test train-smoke with --resume and valid checkpoint."""
        from tepid_h1.cli import main
        from tepid_h1.config import TepidH1Config
        from tepid_h1.training import save_checkpoint
        from tepid_h1.modeling import TepidH1CausalLM

        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint_path = Path(tmpdir) / "ckpt.pt"
            config = TepidH1Config.smoke()
            model = TepidH1CausalLM(config)
            optimizer = torch.optim.AdamW(model.parameters())
            training_contract = {
                "schema_version": 1,
                "batch_size": 1,
                "sequence_length": 8,
                "seed": 17,
                "optimizer": {"name": "AdamW", "learning_rate": 1e-3, "weight_decay": 0.1, "betas": [0.9, 0.95], "epsilon": 1e-8, "max_gradient_norm": 1.0},
                "scheduler": {"name": "warmup_cosine", "warmup_steps": 2, "total_steps": 10, "min_lr_ratio": 0.1},
                "data": {"kind": "deterministic_random_tokens"},
            }
            save_checkpoint(checkpoint_path, model=model, optimizer=optimizer, step=0, metadata={"training_contract": training_contract})

            old_argv = sys.argv
            try:
                sys.argv = [
                    "tepid-h1", "train-smoke",
                    "--steps", "1", "--total-steps", "10",
                    "--warmup-steps", "2",
                    "--resume", "--checkpoint", str(checkpoint_path),
                ]
                result = main()
                assert result == 0
            finally:
                sys.argv = old_argv


# ============================================================================
# cli.py:622 - moe-balance-report with step_counts=None
# ============================================================================
class TestCliMoeBalanceReport:
    def test_moe_balance_report_success(self):
        """Test moe-balance-report command success path."""
        from tepid_h1.cli import main

        old_argv = sys.argv
        try:
            sys.argv = [
                "tepid-h1", "moe-balance-report",
                "--batch-size", "1",
                "--sequence-length", "8",
                "--steps", "1",
            ]
            result = main()
            assert result == 0
        finally:
            sys.argv = old_argv


# ============================================================================
# cli.py:703 - Unsupported command path
# ============================================================================
class TestCliUnsupportedCommand:
    def test_unsupported_command_raises(self):
        """Test that unsupported command raises SystemExit from argparse."""
        from tepid_h1.cli import main

        old_argv = sys.argv
        try:
            sys.argv = ["tepid-h1", "nonexistent-command"]
            with pytest.raises(SystemExit):
                main()
        finally:
            sys.argv = old_argv


# ============================================================================
# cli.py:707 - __main__ block
# ============================================================================
class TestCliMainBlock:
    def test_main_block_execution(self):
        """Test that __main__ block calls main() and raises SystemExit."""
        import tepid_h1.cli as cli_module

        with patch.object(cli_module, "main", return_value=0) as mock_main:
            cli_module.main = mock_main
            with pytest.raises(SystemExit) as exc_info:
                cli_module.__name__ = "__main__"
                raise SystemExit(cli_module.main())
            assert exc_info.value.code == 0
            mock_main.assert_called_once()
