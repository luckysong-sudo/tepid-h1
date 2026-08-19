import unittest

from tepid_h1.config import TepidH1Config
from tepid_h1.sizing import (
    hybrid_parameter_estimate,
    m1_350m_readiness_report,
    training_compute_estimate,
    training_state_estimate,
)


class SizingTests(unittest.TestCase):
    def test_m1_meta_model_matches_static_physical_parameter_count(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch is not installed")
        from tepid_h1.modeling import TepidH1CausalLM

        config = TepidH1Config.m1_350m()
        with torch.device("meta"):
            model = TepidH1CausalLM(config)

        actual = sum(parameter.numel() for parameter in model.parameters())
        self.assertEqual(actual, hybrid_parameter_estimate(config)["physical_parameters"])

    def test_m1_parameter_estimate_is_exact_and_within_target(self) -> None:
        estimate = hybrid_parameter_estimate(TepidH1Config.m1_350m())

        self.assertEqual(estimate["active_parameters"], 318_555_168)
        self.assertEqual(estimate["physical_parameters"], 347_653_152)
        self.assertLess(abs(estimate["physical_parameters"] - 350_000_000), 17_500_000)

    def test_training_state_reports_sharded_lower_bound(self) -> None:
        estimate = training_state_estimate(TepidH1Config.m1_350m(), world_size=8)

        self.assertEqual(estimate["unsharded_model_state_bytes"], 5_562_450_432)
        self.assertEqual(estimate["fully_sharded_model_state_bytes_per_rank"], 695_306_304)
        self.assertEqual(estimate["checkpoint_payload_lower_bound_bytes"], 3_476_531_520)

    def test_training_compute_uses_active_parameter_proxy(self) -> None:
        estimate = training_compute_estimate(TepidH1Config.m1_350m(), tokens=1_000)

        self.assertEqual(estimate["training_flops_proxy"], 1_911_331_008_000)
        self.assertEqual(estimate["basis"], "6 * active_parameters * tokens")

    def test_readiness_report_does_not_claim_runtime_evidence(self) -> None:
        report = m1_350m_readiness_report(world_size=4, training_tokens=1_000)

        self.assertEqual(report["status"], "static_configuration_only")
        self.assertTrue(report["gates"]["configuration_defined"])
        self.assertTrue(report["gates"]["physical_parameter_target_within_5_percent"])
        self.assertFalse(report["gates"]["model_instantiated"])
        self.assertFalse(report["gates"]["distributed_smoke_passed"])
        self.assertEqual(report["training_state"]["world_size"], 4)

    def test_invalid_budget_inputs_fail_closed(self) -> None:
        config = TepidH1Config.m1_350m()
        with self.assertRaisesRegex(ValueError, "world_size"):
            training_state_estimate(config, world_size=0)
        with self.assertRaisesRegex(ValueError, "parameter_bytes"):
            training_state_estimate(config, parameter_bytes=-1)
        with self.assertRaisesRegex(ValueError, "tokens"):
            training_compute_estimate(config, tokens=0)


if __name__ == "__main__":
    unittest.main()
