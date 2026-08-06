"""Extended tests for delta backend validation edge cases."""
import unittest

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch is not installed")
class DeltaBackendEdgeCaseTests(unittest.TestCase):
    """Edge case tests for delta backend validation."""

    def test_validate_with_verify_gradients_false(self):
        """Test validation without gradient verification."""
        from tepid_h1.evaluation.delta_backend import (
            DeltaBackendValidationConfig,
            validate_delta_backend,
        )

        report = validate_delta_backend(
            DeltaBackendValidationConfig(
                sequence_length=3,
                iterations=1,
                seed=80,
                verify_gradients=False,
                target_device_label="test-device",
            )
        )

        self.assertTrue(report["numerical_passed"])
        # Should not have gradient comparisons when verify_gradients=False
        self.assertNotIn("input_gradient", report["comparisons"])

    def test_resolve_device_cuda_unavailable(self):
        """Test device resolution when CUDA is not available."""
        from tepid_h1.evaluation.delta_backend import (
            DeltaBackendValidationConfig,
            _resolve_device,
        )

        config = DeltaBackendValidationConfig(device="cuda")
        # Should raise when CUDA is requested but not available
        with self.assertRaisesRegex(RuntimeError, "CUDA"):
            _resolve_device(config)

    def test_tolerance_for_different_dtypes(self):
        """Test tolerance values for different dtypes."""
        from tepid_h1.evaluation.delta_backend import _tolerance

        # float32
        tol_fp32 = _tolerance(torch.float32)
        self.assertEqual(tol_fp32["rtol"], 1e-4)
        self.assertEqual(tol_fp32["atol"], 1e-5)

        # bfloat16
        tol_bf16 = _tolerance(torch.bfloat16)
        self.assertEqual(tol_bf16["rtol"], 5e-2)
        self.assertEqual(tol_bf16["atol"], 5e-2)

        # float16
        tol_fp16 = _tolerance(torch.float16)
        self.assertEqual(tol_fp16["rtol"], 1e-2)
        self.assertEqual(tol_fp16["atol"], 1e-2)

    def test_environment_report_cpu(self):
        """Test environment report for CPU device."""
        from tepid_h1.evaluation.delta_backend import _environment

        device = torch.device("cpu")
        report = _environment(device, torch.float32)

        self.assertEqual(report["device_type"], "cpu")
        self.assertEqual(report["dtype"], "float32")
        self.assertIn("python", report)
        self.assertIn("torch", report)

    def test_environment_report_cuda(self):
        """Test environment report for CUDA device (when available)."""
        from tepid_h1.evaluation.delta_backend import _environment

        if torch.cuda.is_available():
            device = torch.device("cuda:0")
            report = _environment(device, torch.float32)
            self.assertEqual(report["device_type"], "cuda")
            self.assertIn("device_name", report)
            self.assertIn("cuda_runtime", report)
        else:
            # Skip if no CUDA
            self.skipTest("CUDA not available")

    def test_compare_function_with_different_tolerances(self):
        """Test comparison function with various tolerance values."""
        from tepid_h1.evaluation.delta_backend import _compare

        a = torch.tensor([1.0, 2.0, 3.0])
        b = torch.tensor([1.0 + 1e-6, 2.0 + 1e-6, 3.0 + 1e-6])

        # Should pass with loose tolerance
        result = _compare(a, b, rtol=1e-3, atol=1e-3)
        self.assertTrue(result["passed"])

        # Should fail with tight tolerance
        result = _compare(a, b, rtol=1e-8, atol=1e-9)
        self.assertFalse(result["passed"])

    def test_synchronize_no_op_on_cpu(self):
        """Test synchronize is a no-op on CPU."""
        from tepid_h1.evaluation.delta_backend import _synchronize

        device = torch.device("cpu")
        # Should not raise
        _synchronize(device)

    def test_synchronize_on_cuda(self):
        """Test synchronize on CUDA device."""
        from tepid_h1.evaluation.delta_backend import _synchronize

        if torch.cuda.is_available():
            device = torch.device("cuda:0")
            # Should not raise
            _synchronize(device)
        else:
            self.skipTest("CUDA not available")

    def test_qualification_reason_all_pass(self):
        """Test qualification reason when all conditions pass."""
        from tepid_h1.evaluation.delta_backend import _qualification_reason

        reason = _qualification_reason(True, True, 1.5)
        self.assertEqual(reason, "numerical parity and positive declared target-hardware speedup passed")

    def test_qualification_reason_numerical_fail(self):
        """Test qualification reason when numerical check fails."""
        from tepid_h1.evaluation.delta_backend import _qualification_reason

        reason = _qualification_reason(False, True, 1.5)
        self.assertEqual(reason, "numerical parity failed")

    def test_qualification_reason_no_target_hardware(self):
        """Test qualification reason when target hardware not declared."""
        from tepid_h1.evaluation.delta_backend import _qualification_reason

        reason = _qualification_reason(True, False, 1.5)
        self.assertIn("not declared", reason)

    def test_qualification_reason_no_speedup(self):
        """Test qualification reason when no speedup."""
        from tepid_h1.evaluation.delta_backend import _qualification_reason

        reason = _qualification_reason(True, True, 0.5)
        self.assertIn("speedup", reason.lower())

    def test_required_gradient_no_grad_raises(self):
        """Test _required_gradient raises when grad is None."""
        from tepid_h1.evaluation.delta_backend import _required_gradient

        tensor = torch.tensor([1.0], requires_grad=False)
        with self.assertRaisesRegex(RuntimeError, "gradient was not produced"):
            _required_gradient(tensor, "test tensor")

    def test_compare_chunked_with_even_split(self):
        """Test chunked comparison with even split."""
        from tepid_h1.evaluation.delta_backend import _compare_chunked
        from tepid_h1.config import TepidH1Config
        from tepid_h1.modeling.layers import GatedDeltaMemoryReference, GatedDeltaMemoryEager

        model_config = TepidH1Config.smoke()
        reference = GatedDeltaMemoryReference(model_config)
        candidate = GatedDeltaMemoryEager(model_config)

        input_tensor = torch.randn(1, 4, model_config.hidden_size)
        initial_state = torch.randn(1, model_config.num_query_heads, model_config.head_dim, model_config.head_dim)

        result = _compare_chunked(
            reference, candidate, input_tensor, initial_state,
            rtol=1e-4, atol=1e-5
        )

        self.assertIn("passed", result)
        self.assertIn("output", result)
        self.assertIn("final_state", result)
        self.assertEqual(result["split_index"], 2)  # 4 // 2 = 2
