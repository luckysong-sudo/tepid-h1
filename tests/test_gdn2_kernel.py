import unittest

import torch

from tepid_h1.config import TepidH1Config
from tepid_h1.evaluation.delta_backend import DeltaBackendValidationConfig
from tepid_h1.kernels import FLA_GDN2_VERSION, fla_gdn2_status
from tepid_h1.modeling import (
    GatedDeltaMemoryFLA,
    GatedDeltaMemoryFP32StateReference,
    GatedDeltaMemoryReference,
    TepidH1Model,
)


class FlaGdn2ContractTests(unittest.TestCase):
    def test_status_is_machine_readable_and_version_pinned(self):
        status = fla_gdn2_status().to_dict()

        self.assertEqual(status["package"], "fla-core")
        self.assertEqual(status["required_version"], FLA_GDN2_VERSION)
        self.assertIn("gdn2_import_available", status)
        self.assertIsInstance(status["reasons"], list)
        self.assertEqual(status["eligible"], not status["reasons"])

    def test_adapter_preserves_parameter_names_and_fails_closed_on_cpu(self):
        config = TepidH1Config.smoke()
        reference = GatedDeltaMemoryReference(config)
        candidate = GatedDeltaMemoryFLA(config)
        candidate.load_state_dict(reference.state_dict())

        self.assertEqual(reference.state_dict().keys(), candidate.state_dict().keys())
        with self.assertRaisesRegex(RuntimeError, "CUDA"):
            candidate(torch.randn(1, 3, config.hidden_size))

    def test_model_can_select_fla_without_importing_optional_dependency(self):
        model = TepidH1Model(TepidH1Config.smoke(), delta_backend="fla-gdn2")
        delta_layers = [
            layer.sequence_mixer
            for layer in model.layers
            if isinstance(layer.sequence_mixer, GatedDeltaMemoryFLA)
        ]

        self.assertEqual(len(delta_layers), 5)

    def test_fp32_state_oracle_matches_original_formula_in_float32(self):
        torch.manual_seed(109)
        config = TepidH1Config.smoke()
        original = GatedDeltaMemoryReference(config)
        fp32_state = GatedDeltaMemoryFP32StateReference(config)
        fp32_state.load_state_dict(original.state_dict())
        inputs = torch.randn(1, 5, config.hidden_size)
        state = torch.randn(
            1,
            config.num_query_heads,
            config.head_dim,
            config.head_dim,
        )

        original_output, original_state = original(inputs, state)
        candidate_output, candidate_state = fp32_state(inputs, state.float())

        torch.testing.assert_close(candidate_output, original_output, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(candidate_state, original_state, rtol=1e-5, atol=1e-6)

    def test_fla_validation_contract_rejects_unqualified_combinations(self):
        with self.assertRaisesRegex(ValueError, "CUDA"):
            DeltaBackendValidationConfig(candidate="fla-gdn2", device="cpu")
        with self.assertRaisesRegex(ValueError, "bfloat16 or float16"):
            DeltaBackendValidationConfig(
                candidate="fla-gdn2",
                device="cuda",
                dtype="float32",
            )
        with self.assertRaisesRegex(ValueError, "torch.compile"):
            DeltaBackendValidationConfig(
                candidate="fla-gdn2",
                backend="inductor",
                device="cuda",
                dtype="bfloat16",
            )


if __name__ == "__main__":
    unittest.main()
