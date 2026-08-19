import unittest

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch is not installed")
class DeltaBackendValidationTests(unittest.TestCase):
    def test_eager_compiler_boundary_matches_reference(self):
        from tepid_h1.evaluation.delta_backend import (
            DeltaBackendValidationConfig,
            validate_delta_backend,
        )

        report = validate_delta_backend(
            DeltaBackendValidationConfig(
                sequence_length=3,
                iterations=1,
                seed=79,
                target_device_label="declared-but-not-cuda",
            )
        )

        self.assertTrue(report["numerical_passed"])
        self.assertFalse(report["qualification"]["m1_shape_evidence"])
        self.assertEqual(report["implementations"]["candidate"], "GatedDeltaMemoryEager")
        self.assertTrue(all(item["passed"] for item in report["comparisons"].values()))
        self.assertFalse(report["qualification"]["target_hardware_evidence"])
        self.assertFalse(report["qualification"]["optimization_qualified"])
        self.assertGreater(report["timing"]["reference_tokens_per_second"], 0)
        self.assertGreater(report["timing"]["candidate_tokens_per_second"], 0)
        self.assertIn("not declared", report["qualification"]["reason"])

    def test_invalid_validation_config_is_rejected(self):
        from tepid_h1.evaluation.delta_backend import DeltaBackendValidationConfig

        with self.assertRaisesRegex(ValueError, "backend"):
            DeltaBackendValidationConfig(backend="unknown")
        with self.assertRaisesRegex(ValueError, "model_variant"):
            DeltaBackendValidationConfig(model_variant="1.3b")
        with self.assertRaisesRegex(ValueError, "sequence_length"):
            DeltaBackendValidationConfig(sequence_length=1)
        with self.assertRaisesRegex(ValueError, "sequence_length"):
            DeltaBackendValidationConfig(sequence_length=8193)
        with self.assertRaisesRegex(ValueError, "target_device_label"):
            DeltaBackendValidationConfig(target_device_label=" ")

    def test_forward_only_validation_omits_gradient_comparisons(self):
        from tepid_h1.evaluation.delta_backend import (
            DeltaBackendValidationConfig,
            validate_delta_backend,
        )

        report = validate_delta_backend(
            DeltaBackendValidationConfig(sequence_length=3, iterations=1, verify_gradients=False)
        )

        self.assertTrue(report["numerical_passed"])
        self.assertNotIn("input_gradient", report["comparisons"])

    def test_fullgraph_compile_accepts_implicit_initial_state(self):
        from tepid_h1.config import TepidH1Config
        from tepid_h1.modeling.layers import GatedDeltaMemoryEager

        torch.manual_seed(83)
        config = TepidH1Config.smoke()
        layer = GatedDeltaMemoryEager(config)
        compiled = torch.compile(layer, backend="eager", fullgraph=True)
        inputs = torch.randn(1, 3, config.hidden_size)

        output, state = compiled(inputs)

        self.assertEqual(output.shape, inputs.shape)
        self.assertEqual(
            state.shape,
            (1, config.num_query_heads, config.head_dim, config.head_dim),
        )


if __name__ == "__main__":
    unittest.main()
