import json
import sys
import unittest
from io import StringIO
from unittest.mock import patch

from tepid_h1.qualification import (
    M1HostQualificationConfig,
    compare_recovery_metrics,
    m1_host_qualification_plan,
)


def _report(*steps):
    return {"steps": list(steps)}


def _step(step, *, loss=1.0):
    return {
        "step": step,
        "loss": loss,
        "gradient_norm": 0.5,
        "trained_tokens": 14,
        "learning_rate": 0.001,
        "tokens_per_second": 10.0,
        "step_seconds": 1.0,
    }


class M1HostQualificationTests(unittest.TestCase):
    def test_config_rejects_non_distributed_and_unbounded_values(self):
        with self.assertRaisesRegex(ValueError, "world_size"):
            M1HostQualificationConfig(world_size=1)
        with self.assertRaisesRegex(ValueError, "sequence_length"):
            M1HostQualificationConfig(sequence_length=64)
        with self.assertRaisesRegex(ValueError, "timeout_seconds"):
            M1HostQualificationConfig(timeout_seconds=29)

    def test_plan_declares_six_launches_and_default_cleanup(self):
        plan = m1_host_qualification_plan(M1HostQualificationConfig())

        self.assertEqual(plan["checks"]["architectures"], ["hybrid", "dense-baseline"])
        self.assertEqual(plan["torchrun"]["total_launches"], 6)
        self.assertEqual(plan["torchrun"]["processes_per_launch"], 2)
        self.assertTrue(plan["storage"]["cleanup_on_success_or_failure"])
        self.assertIn(
            "two-process coordinated preemption after one step",
            plan["checks"]["per_architecture"],
        )
        self.assertIn(
            "two-process automatic checkpoint discovery and resumed step",
            plan["checks"]["per_architecture"],
        )

    def test_exact_recovery_comparison_ignores_timing_but_rejects_metric_drift(self):
        first = _report(_step(1))
        resumed = _report(_step(2, loss=0.8))
        control = _report(
            {**_step(1), "step_seconds": 99.0},
            {**_step(2, loss=0.8), "tokens_per_second": 0.1},
        )

        matched = compare_recovery_metrics(first, resumed, control)
        drifted = compare_recovery_metrics(
            first,
            resumed,
            _report(_step(1), _step(2, loss=0.81)),
        )

        self.assertTrue(matched["passed"])
        self.assertFalse(drifted["passed"])
        self.assertFalse(drifted["comparisons"][1]["fields"]["loss"]["exact_match"])

    def test_cli_dry_run_is_machine_readable_and_does_not_launch(self):
        from tepid_h1.cli import main

        with patch.object(
            sys,
            "argv",
            ["tepid-h1", "m1-host-qualify", "--dry-run"],
        ), patch("sys.stdout", new=StringIO()) as stdout:
            result = main()

        payload = json.loads(stdout.getvalue())
        self.assertEqual(result, 0)
        self.assertEqual(payload["status"], "dry_run")
        self.assertEqual(payload["torchrun"]["total_launches"], 6)


if __name__ == "__main__":
    unittest.main()
