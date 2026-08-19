import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tepid_h1.qualification import evaluate_m1_gate_reports


def _host_report() -> dict:
    architecture = {
        "passed": True,
        "exact_recovery": {"passed": True},
        "archive_restore": {"passed": True},
        "runtime_telemetry": {"passed": True},
        "preemption": {"passed": True},
        "automatic_recovery": {"passed": True},
        "restart_supervisor": {"passed": True},
    }
    return {
        "schema_version": 1,
        "stage": "M1_350m_host_qualification",
        "status": "passed",
        "passed": True,
        "static_validation": {
            "models": {
                "hybrid": {"actual_parameters": 347_653_152, "matched": True},
                "dense-baseline": {"actual_parameters": 318_538_784, "matched": True},
            }
        },
        "architectures": {
            "hybrid": architecture,
            "dense-baseline": architecture,
        },
        "storage": {"cleanup_passed": True, "workspace_retained": False},
    }


def _delta_report() -> dict:
    return {
        "schema_version": 1,
        "experiment": "delta_backend_qualification",
        "config": {
            "candidate": "fla-gdn2",
            "model_variant": "350m",
            "device": "cuda",
            "dtype": "bfloat16",
            "sequence_length": 512,
            "target_device_label": "qualification-a100",
        },
        "environment": {
            "fla_gdn2": {
                "eligible": True,
                "required_version": "0.5.2",
                "installed_version": "0.5.2",
            }
        },
        "numerical_passed": True,
        "qualification": {
            "m1_width_evidence": True,
            "m1_training_sequence_evidence": True,
            "target_hardware_evidence": True,
            "optimization_qualified": True,
        },
        "timing": {"candidate_over_reference_speedup": 1.2},
    }


def _data_report() -> dict:
    checks = {
        name: {"passed": True, "reasons": [], "observed": {}}
        for name in (
            "inventory_audit",
            "tokenizer_selection",
            "decontamination",
            "manifest_integrity",
            "lineage_binding",
            "m1_vocabulary_contract",
        )
    }
    return {
        "schema_version": 1,
        "stage": "M1_350m_data_qualification",
        "status": "passed",
        "passed": True,
        "criteria": {"model_vocab_size": 81_920, "tokenizer_vocab_size": 80_000},
        "manifest": {
            "schema_version": 2,
            "corpus_id": "m1-governed-v1",
            "content_sha256": "b" * 64,
            "model_vocab_size": 81_920,
            "tokenizer_vocab_size": 80_000,
            "total_tokens": 10_000_000_000,
            "shard_count": 64,
        },
        "sources": {
            name: {"loaded": True, "sha256": character * 64}
            for name, character in (
                ("audit_report", "1"),
                ("tokenizer_report", "2"),
                ("decontamination_report", "3"),
                ("token_manifest", "4"),
            )
        },
        "checks": checks,
        "failed_checks": [],
    }


def _training_report(architecture: str, throughput: float) -> dict:
    return {
        "schema_version": 1,
        "stage": "M1_350m_distributed_smoke",
        "status": "completed_runtime_smoke",
        "config": {
            "architecture": architecture,
            "delta_backend": "fla-gdn2" if architecture == "hybrid" else "eager",
            "qualification_id": "m1-paired-run-001",
            "code_revision": "0123456789abcdef",
            "peak_flops_per_device": 312_000_000_000_000.0,
            "model_variant": "350m",
            "strategy": "fsdp",
            "dtype": "bfloat16",
            "steps": 100,
            "total_steps": 100,
            "sequence_length": 512,
            "micro_batch_size": 1,
            "gradient_accumulation_steps": 8,
            "checkpoint_every_steps": 10,
            "storage_gc_every_steps": 10,
        },
        "distributed": {
            "backend": "nccl",
            "world_size": 2,
            "device": "cuda:0",
            "multi_process_evidence": True,
        },
        "environment": {
            "target_hardware_evidence": True,
            "hardware_signature_sha256": "a" * 64,
            "topology": {
                "world_size": 2,
                "rank_count": 2,
                "cuda_rank_count": 2,
                "homogeneous_accelerators": True,
            },
        },
        "data": {"manifest_content_sha256": "b" * 64},
        "safety": {
            "atomic_progress_report": True,
            "cross_rank_loss_finite_vote": True,
            "cross_rank_gradient_finite_vote": True,
            "optimizer_step_after_global_finite_vote": True,
            "coordinated_preemption_checkpoint": True,
            "automatic_verified_checkpoint_selection": True,
            "checkpoint_storage_admission_before_write": True,
        },
        "steps": [
            {
                "step": step,
                "loss": 5.0,
                "gradient_norm": 1.0,
                "tokens_per_second": throughput,
                "step_seconds": 1.0,
            }
            for step in range(1, 101)
        ],
        "checkpoints": ["step-00000100"],
        "checkpoint_archives": [{"restore_probe_passed": True}],
        "checkpoint_admission": [
            {
                "schema_version": 1,
                "stage": "M1_checkpoint_storage_admission",
                "admitted": True,
                "checkpoint_reserve_bytes": 100,
                "hard_watermark_free_floor_bytes": 51,
                "required_free_bytes": 151,
                "hard_fraction": 0.95,
                "disk_after": {
                    "total_bytes": 1000,
                    "used_bytes": 800,
                    "free_bytes": 200,
                },
            }
            for _ in range(10)
        ],
        "telemetry": {
            "step_count": 100,
            "effective_tokens_per_second": throughput,
            "model_flops_utilization_proxy": 0.5,
            "peak_memory_reserved_bytes_per_rank_max": 20_000_000_000,
            "checkpoint_count": 10,
            "checkpoint_admission_count": 10,
            "archive_count": 10,
            "storage_cleanup_count": 10,
        },
    }


def _storage_report() -> dict:
    training_contract = {
        "architecture": "hybrid",
        "delta_backend": "fla-gdn2",
        "model_variant": "350m",
        "strategy": "fsdp",
        "dtype": "bfloat16",
        "sequence_length": 512,
        "micro_batch_size": 1,
        "gradient_accumulation_steps": 8,
        "total_steps": 100,
        "checkpoint_every_steps": 10,
        "storage_gc_every_steps": 10,
        "qualification_id": "m1-paired-run-001",
        "code_revision": "0123456789abcdef",
        "backend": "nccl",
        "world_size": 2,
        "device": "cuda:0",
        "manifest_content_sha256": "b" * 64,
    }
    return {
        "schema_version": 1,
        "stage": "M1_storage_supervisor",
        "status": "completed",
        "qualification_passed": True,
        "elapsed_seconds": 86_400,
        "training_report_path": "/target/run/training-report.json",
        "training_heartbeat_timeout_seconds": 300.0,
        "poll_interval_seconds": 60.0,
        "maximum_qualification_training_heartbeat_age_seconds": 300,
        "apply_cleanup": True,
        "purge_expired_trash": True,
        "cycle_count": 2,
        "maximum_recorded_cycles": 10_000,
        "continuity": {
            "schema_version": 1,
            "session_count": 1,
            "resumed": False,
            "qualification_eligible": True,
            "prior_report_sha256s": [],
            "prior_session_statuses": [],
            "accumulated_elapsed_at_session_start": 0.0,
            "session_started_at": 1.0,
            "unobserved_time_counted": False,
        },
        "archived_checkpoint_groups": ["step-00000090", "step-00000100"],
        "errors": [],
        "telemetry": {
            "disk_sample_count": 2,
            "archived_bytes": 1_000_000,
            "archive_restore_probe_count": 1,
            "trashed_bytes": 500_000,
            "purged_bytes": 500_000,
            "maximum_disk_used_fraction": 0.85,
            "archive_lag_seconds_p95": 60.0,
            "training_heartbeat_sample_count": 2,
            "training_heartbeat_unique_report_count": 2,
            "minimum_training_global_step": 1,
            "maximum_training_global_step": 100,
            "training_step_advanced": True,
            "maximum_training_heartbeat_age_seconds": 5.0,
            "training_contract": training_contract,
        },
        "cycles": [
            {
                "cycle": 1,
                "archives": [{"restore_probe_passed": True}],
                "cleanup": {"trashed_artifact_ids": ["old-checkpoint"]},
                "purge": {"deleted_artifact_ids": []},
                "training_heartbeat": {
                    "schema_version": 1,
                    "report_sha256": "c" * 64,
                    "generated_at": "2026-01-01T00:00:00+00:00",
                    "generated_timestamp": 1_767_225_600.0,
                    "observed_at": "2026-01-01T00:00:05+00:00",
                    "age_seconds": 5.0,
                    "status": "running",
                    "runtime_executed": True,
                    "current_global_step": 1,
                    "target_eligible": True,
                    "contract": training_contract,
                },
            },
            {
                "cycle": 2,
                "archives": [],
                "cleanup": {"trashed_artifact_ids": []},
                "purge": {"deleted_artifact_ids": ["old-checkpoint"]},
                "training_heartbeat": {
                    "schema_version": 1,
                    "report_sha256": "d" * 64,
                    "generated_at": "2026-01-02T00:00:00+00:00",
                    "generated_timestamp": 1_767_312_000.0,
                    "observed_at": "2026-01-02T00:00:04+00:00",
                    "age_seconds": 4.0,
                    "status": "running",
                    "runtime_executed": True,
                    "current_global_step": 100,
                    "target_eligible": True,
                    "contract": training_contract,
                },
            },
        ],
    }


def _storage_drill_report() -> dict:
    from tepid_h1.qualification import REQUIRED_STORAGE_DRILLS

    return {
        "schema_version": 1,
        "stage": "M1_storage_fault_qualification",
        "status": "passed",
        "passed": True,
        "config": {
            "storage_label": "target-object-storage",
            "environment_scope": "target",
        },
        "environment": {
            "separate_filesystem_devices": True,
            "target_storage_evidence": True,
        },
        "checks": {name: {"passed": True} for name in REQUIRED_STORAGE_DRILLS},
        "passed_drill_count": len(REQUIRED_STORAGE_DRILLS),
        "required_drill_count": len(REQUIRED_STORAGE_DRILLS),
        "storage": {"cleanup_passed": True, "workspace_retained": False},
    }


def _payload_sha256(payload: object) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _soak_supervisor_report(storage: dict, training: dict) -> dict:
    training_contract = storage["telemetry"]["training_contract"]
    return {
        "schema_version": 1,
        "stage": "M1_joint_training_storage_soak",
        "status": "completed",
        "passed": True,
        "qualification_required": True,
        "qualification_passed": True,
        "processes": {
            "training": {
                "pid": 1001,
                "process_group_id": 1001,
                "boot_id": "11111111-1111-1111-1111-111111111111",
                "start_ticks": 100,
                "returncode": 0,
                "process_group_isolated": True,
            },
            "storage": {
                "pid": 1002,
                "process_group_id": 1002,
                "boot_id": "11111111-1111-1111-1111-111111111111",
                "start_ticks": 101,
                "returncode": 0,
                "process_group_isolated": True,
            },
        },
        "training_ready_heartbeat": {
            "target_eligible": True,
            "contract": training_contract,
        },
        "events": [
            {"event": "starting_training"},
            {"event": "training_heartbeat_ready"},
            {"event": "storage_supervisor_started"},
            {"event": "training_supervisor_exited"},
            {"event": "storage_supervisor_exited"},
            {"event": "completed"},
        ],
        "terminations": [],
        "continuity": {
            "schema_version": 1,
            "session_count": 1,
            "resumed": False,
            "qualification_eligible": True,
            "prior_report_sha256s": [],
            "prior_session_statuses": [],
            "prior_storage_report_sha256s": [],
            "recovery_checks": [],
            "unobserved_time_counted": False,
        },
        "evidence": {
            "training_report_payload_sha256": _payload_sha256(training),
            "training_supervisor_report_payload_sha256": "e" * 64,
            "storage_report_payload_sha256": _payload_sha256(storage),
        },
        "safety": {
            "training_ready_before_storage_start": True,
            "single_archive_owner": True,
            "peer_failure_stops_process_group": True,
            "bounded_training_readiness": True,
            "bounded_post_storage_training_wait": True,
            "atomic_joint_heartbeat": True,
            "crash_resume_fails_closed": True,
            "orphan_process_groups_rejected": True,
            "unobserved_time_excluded": True,
        },
    }


class M1GateTests(unittest.TestCase):
    def _evaluate(self, **overrides):
        dense_training = _training_report("dense-baseline", 100.0)
        hybrid_training = _training_report("hybrid", 120.0)
        storage_soak = _storage_report()
        reports = {
            "host_report": _host_report(),
            "data_report": _data_report(),
            "delta_report": _delta_report(),
            "dense_training_report": dense_training,
            "hybrid_training_report": hybrid_training,
            "storage_soak_report": storage_soak,
            "soak_supervisor_report": _soak_supervisor_report(
                storage_soak,
                hybrid_training,
            ),
            "storage_drill_report": _storage_drill_report(),
        }
        reports.update(overrides)
        return evaluate_m1_gate_reports(**reports)

    def test_all_qualification_reports_produce_go(self) -> None:
        report = self._evaluate()

        self.assertTrue(report["passed"])
        self.assertEqual(report["stage"], "M1_350m_runtime_go_no_go")
        self.assertEqual(report["decision"], "GO")
        self.assertEqual(report["passed_gate_count"], 8)
        self.assertEqual(report["missing_or_failed_gates"], [])

    def test_missing_target_reports_fail_closed(self) -> None:
        report = self._evaluate(
            delta_report=None,
            dense_training_report=None,
            hybrid_training_report=None,
            storage_soak_report=None,
            storage_drill_report=None,
            data_report=None,
        )

        self.assertEqual(report["decision"], "NO-GO")
        self.assertTrue(report["gates"]["host_control_plane"]["passed"])
        self.assertEqual(report["passed_gate_count"], 1)
        self.assertEqual(len(report["missing_or_failed_gates"]), 7)

    def test_training_manifest_must_match_qualified_data(self) -> None:
        hybrid = _training_report("hybrid", 120.0)
        hybrid["data"]["manifest_content_sha256"] = "c" * 64

        report = self._evaluate(hybrid_training_report=hybrid)

        reasons = report["gates"]["hybrid_target_fsdp"]["reasons"]
        self.assertIn("training data manifest must match the qualified M1 data manifest", reasons)

    def test_training_without_cross_rank_safety_contract_fails(self) -> None:
        hybrid = _training_report("hybrid", 120.0)
        hybrid["safety"]["cross_rank_gradient_finite_vote"] = False

        report = self._evaluate(hybrid_training_report=hybrid)

        reasons = report["gates"]["hybrid_target_fsdp"]["reasons"]
        self.assertIn(
            "training safety.cross_rank_gradient_finite_vote must be true",
            reasons,
        )

    def test_training_admission_must_prove_real_free_space(self) -> None:
        hybrid = _training_report("hybrid", 120.0)
        hybrid["checkpoint_admission"][0]["disk_after"]["free_bytes"] = 100

        report = self._evaluate(hybrid_training_report=hybrid)

        reasons = report["gates"]["hybrid_target_fsdp"]["reasons"]
        self.assertIn(
            "every checkpoint storage admission must prove real free-space headroom",
            reasons,
        )

    def test_host_without_coordinated_preemption_evidence_fails(self) -> None:
        host = _host_report()
        host["architectures"]["hybrid"]["preemption"]["passed"] = False

        report = self._evaluate(host_report=host)

        reasons = report["gates"]["host_control_plane"]["reasons"]
        self.assertIn("hybrid coordinated preemption must pass", reasons)

    def test_short_cpu_or_slow_reports_cannot_qualify(self) -> None:
        delta = _delta_report()
        delta["config"]["device"] = "cpu"
        hybrid = _training_report("hybrid", 90.0)
        storage = _storage_report()
        storage["elapsed_seconds"] = 60

        report = self._evaluate(
            delta_report=delta,
            hybrid_training_report=hybrid,
            storage_soak_report=storage,
        )

        self.assertFalse(report["gates"]["delta_target_cuda"]["passed"])
        self.assertFalse(report["gates"]["end_to_end_performance"]["passed"])
        self.assertFalse(report["gates"]["storage_24h_cleanup"]["passed"])

    def test_storage_requires_real_trash_and_purge_activity(self) -> None:
        storage = _storage_report()
        for cycle in storage["cycles"]:
            cycle["cleanup"]["trashed_artifact_ids"] = []
            cycle["purge"]["deleted_artifact_ids"] = []

        report = self._evaluate(storage_soak_report=storage)

        reasons = report["gates"]["storage_24h_cleanup"]["reasons"]
        self.assertIn("the soak must move old artifacts into controlled trash", reasons)
        self.assertIn("the soak must permanently purge expired trash", reasons)

    def test_storage_resume_continuity_must_remain_qualification_eligible(self) -> None:
        storage = _storage_report()
        storage["continuity"] = {
            "schema_version": 1,
            "session_count": 2,
            "resumed": True,
            "qualification_eligible": False,
            "prior_report_sha256s": ["a" * 64],
            "prior_session_statuses": ["hard_watermark_pause_required"],
            "accumulated_elapsed_at_session_start": 43_200.0,
            "session_started_at": 2.0,
            "unobserved_time_counted": False,
        }

        report = self._evaluate(storage_soak_report=storage)

        self.assertIn(
            "storage supervisor continuity evidence must be complete and qualification-eligible",
            report["gates"]["storage_24h_cleanup"]["reasons"],
        )

    def test_storage_rejects_stale_training_heartbeat(self) -> None:
        storage = _storage_report()
        storage["cycles"][1]["training_heartbeat"]["age_seconds"] = 301.0
        storage["telemetry"]["maximum_training_heartbeat_age_seconds"] = 301.0

        report = self._evaluate(storage_soak_report=storage)

        reasons = report["gates"]["storage_24h_cleanup"]["reasons"]
        self.assertIn(
            "every storage cycle must contain a fresh target-training heartbeat",
            reasons,
        )
        self.assertIn(
            "training heartbeat age must remain within the declared timeout",
            reasons,
        )

    def test_storage_rejects_training_contract_mismatch(self) -> None:
        hybrid = _training_report("hybrid", 120.0)
        hybrid["config"]["qualification_id"] = "different-target-run"

        report = self._evaluate(hybrid_training_report=hybrid)

        self.assertIn(
            "storage soak training contract must match a submitted target training report",
            report["gates"]["storage_24h_cleanup"]["reasons"],
        )

    def test_storage_rejects_training_step_regression(self) -> None:
        storage = _storage_report()
        storage["cycles"][0]["training_heartbeat"]["current_global_step"] = 100
        storage["cycles"][1]["training_heartbeat"]["current_global_step"] = 1

        report = self._evaluate(storage_soak_report=storage)

        self.assertIn(
            "training global step must advance during the storage soak",
            report["gates"]["storage_24h_cleanup"]["reasons"],
        )

    def test_storage_requires_joint_supervisor_evidence(self) -> None:
        report = self._evaluate(soak_supervisor_report=None)

        self.assertIn(
            "joint training/storage supervisor must publish qualified completion evidence",
            report["gates"]["storage_24h_cleanup"]["reasons"],
        )

    def test_joint_supervisor_must_bind_submitted_report_payloads(self) -> None:
        storage = _storage_report()
        hybrid = _training_report("hybrid", 120.0)
        joint = _soak_supervisor_report(storage, hybrid)
        joint["evidence"]["storage_report_payload_sha256"] = "f" * 64

        report = self._evaluate(
            hybrid_training_report=hybrid,
            storage_soak_report=storage,
            soak_supervisor_report=joint,
        )

        self.assertIn(
            "joint supervisor must bind the submitted storage and training report payloads",
            report["gates"]["storage_24h_cleanup"]["reasons"],
        )

    def test_joint_and_storage_resume_sha_chains_can_qualify(self) -> None:
        storage = _storage_report()
        storage["continuity"] = {
            **storage["continuity"],
            "session_count": 2,
            "resumed": True,
            "prior_report_sha256s": ["a" * 64],
            "prior_session_statuses": ["running"],
            "accumulated_elapsed_at_session_start": 3600.0,
        }
        hybrid = _training_report("hybrid", 120.0)
        joint = _soak_supervisor_report(storage, hybrid)
        recovery_processes = [
            {
                "process": name,
                "pid": pid,
                "process_group_id": pid,
                "boot_id": "11111111-1111-1111-1111-111111111111",
                "start_ticks": pid,
                "stopped": True,
            }
            for name, pid in (("training", 9001), ("storage", 9002))
        ]
        joint["continuity"] = {
            "schema_version": 1,
            "session_count": 2,
            "resumed": True,
            "qualification_eligible": True,
            "prior_report_sha256s": ["b" * 64],
            "prior_session_statuses": ["running"],
            "prior_storage_report_sha256s": ["a" * 64],
            "recovery_checks": [
                {
                    "prior_joint_report_sha256": "b" * 64,
                    "prior_storage_report_sha256": "a" * 64,
                    "prior_process_groups_stopped": True,
                    "storage_resume_requested": True,
                    "unobserved_time_counted": False,
                    "processes": recovery_processes,
                }
            ],
            "unobserved_time_counted": False,
        }

        report = self._evaluate(
            hybrid_training_report=hybrid,
            storage_soak_report=storage,
            soak_supervisor_report=joint,
        )

        self.assertTrue(report["gates"]["storage_24h_cleanup"]["passed"])

    def test_joint_resume_storage_sha_chain_mismatch_fails_closed(self) -> None:
        storage = _storage_report()
        hybrid = _training_report("hybrid", 120.0)
        joint = _soak_supervisor_report(storage, hybrid)
        joint["continuity"]["prior_storage_report_sha256s"] = ["a" * 64]

        report = self._evaluate(
            hybrid_training_report=hybrid,
            storage_soak_report=storage,
            soak_supervisor_report=joint,
        )

        self.assertIn(
            "joint supervisor continuity evidence must be complete and qualification-eligible",
            report["gates"]["storage_24h_cleanup"]["reasons"],
        )

    def test_host_storage_drills_cannot_qualify_target_storage(self) -> None:
        drills = _storage_drill_report()
        drills["config"]["environment_scope"] = "host"
        drills["environment"]["separate_filesystem_devices"] = False
        drills["environment"]["target_storage_evidence"] = False

        report = self._evaluate(storage_drill_report=drills)

        gate = report["gates"]["storage_fault_drills"]
        self.assertFalse(gate["passed"])
        self.assertIn(
            "storage fault drills must run with target environment scope",
            gate["reasons"],
        )

    def test_mismatched_hardware_cannot_be_compared(self) -> None:
        hybrid = _training_report("hybrid", 120.0)
        hybrid["environment"]["hardware_signature_sha256"] = "c" * 64

        report = self._evaluate(hybrid_training_report=hybrid)

        reasons = report["gates"]["end_to_end_performance"]["reasons"]
        self.assertIn("Dense and Hybrid hardware signatures must match", reasons)

    def test_cli_writes_no_go_when_only_host_evidence_is_available(self) -> None:
        from tepid_h1.cli import main

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            host_path = root / "host.json"
            output_path = root / "gate.json"
            host_path.write_text(json.dumps(_host_report()), encoding="utf-8")
            argv = [
                "tepid-h1",
                "m1-gate-report",
                "--host-report",
                str(host_path),
                "--report",
                str(output_path),
            ]
            with patch("sys.argv", argv), patch("builtins.print"):
                result = main()

            report = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertEqual(result, 5)
            self.assertEqual(report["decision"], "NO-GO")
            self.assertTrue(report["sources"]["host"]["loaded"])
            self.assertIsNotNone(report["sources"]["host"]["sha256"])


if __name__ == "__main__":
    unittest.main()
