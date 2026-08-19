import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tepid_h1.data.decontamination import file_sha256
from tepid_h1.data.token_shards import pack_jsonl_token_corpus
from tepid_h1.qualification import build_m1_data_qualification_report


class M1DataQualificationTests(unittest.TestCase):
    def _build_evidence(self, root: Path) -> tuple[Path, Path, Path, Path]:
        source = root / "governed-tokenized.jsonl"
        source.write_text('{"id":"doc-1","text":"alpha","token_ids":[1,2,3]}\n', encoding="utf-8")

        audit_path = root / "audit.json"
        audit_path.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "passed": True,
                    "inventory_id": "m1-inventory-v1",
                    "source_count": 1,
                    "approved_source_count": 1,
                    "estimated_tokens": 1_000_000,
                    "inventory_file_sha256": "1" * 64,
                    "findings": [],
                }
            ),
            encoding="utf-8",
        )

        tokenizer_path = root / "tokenizer.json"
        candidates = [
            {
                "name": f"tokenizer-{size}",
                "vocab_size": size,
                "tokenizer_sha256": str(index) * 64,
            }
            for index, size in enumerate((64_000, 80_000, 96_000), start=2)
        ]
        tokenizer_path.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "candidates": candidates,
                    "selection": {
                        "selected": "tokenizer-80000",
                        "selected_vocab_size": 80_000,
                    },
                }
            ),
            encoding="utf-8",
        )

        decontamination_path = root / "decontamination.json"
        decontamination_path.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "clean": True,
                    "streaming": True,
                    "max_reported_matches": 1_000,
                    "reported_match_count": 0,
                    "matches_truncated": False,
                    "training_records": 1,
                    "contaminated_training_records": 0,
                    "contamination_rate": 0.0,
                    "exact_matches": 0,
                    "near_matches": 0,
                    "matches": [],
                    "training_file_sha256s": [file_sha256(source)],
                }
            ),
            encoding="utf-8",
        )

        manifest = pack_jsonl_token_corpus(
            (source,),
            root / "packed",
            corpus_id="m1-governed-v1",
            vocab_size=81_920,
            tokenizer_vocab_size=80_000,
            tokenizer_name="tokenizer-80000",
            tokenizer_sha256="3" * 64,
            eos_token_id=2,
            data_audit_report_sha256=file_sha256(audit_path),
            tokenizer_benchmark_report_sha256=file_sha256(tokenizer_path),
            decontamination_report_sha256=file_sha256(decontamination_path),
        )
        self.assertEqual(manifest.source_file_sha256s, (file_sha256(source),))
        return audit_path, tokenizer_path, decontamination_path, root / "packed" / "manifest.json"

    def test_complete_content_addressed_data_lineage_passes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = self._build_evidence(Path(directory))

            report = build_m1_data_qualification_report(
                audit_report_path=paths[0],
                tokenizer_report_path=paths[1],
                decontamination_report_path=paths[2],
                manifest_path=paths[3],
            )

            self.assertTrue(report["passed"])
            self.assertEqual(report["status"], "passed")
            self.assertEqual(report["manifest"]["model_vocab_size"], 81_920)
            self.assertEqual(report["manifest"]["tokenizer_vocab_size"], 80_000)
            self.assertTrue(all(check["passed"] for check in report["checks"].values()))

    def test_report_tampering_breaks_manifest_lineage(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = self._build_evidence(Path(directory))
            tokenizer_report = json.loads(paths[1].read_text(encoding="utf-8"))
            tokenizer_report["generated_at"] = "tampered"
            paths[1].write_text(json.dumps(tokenizer_report), encoding="utf-8")

            report = build_m1_data_qualification_report(
                audit_report_path=paths[0],
                tokenizer_report_path=paths[1],
                decontamination_report_path=paths[2],
                manifest_path=paths[3],
            )

            self.assertFalse(report["passed"])
            self.assertFalse(report["checks"]["lineage_binding"]["passed"])
            self.assertIn(
                "manifest tokenizer benchmark digest must match the supplied report",
                report["checks"]["lineage_binding"]["reasons"],
            )

    def test_cli_governed_pack_and_qualification_round_trip(self) -> None:
        from tepid_h1.cli import main

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = self._build_evidence(root)
            benchmark = root / "held-out.jsonl"
            benchmark.write_text(
                '{"id":"held-out-1","text":"unrelated benchmark text"}\n',
                encoding="utf-8",
            )
            decontamination_argv = [
                "tepid-h1",
                "decontaminate",
                "--training",
                str(root / "governed-tokenized.jsonl"),
                "--benchmark",
                str(benchmark),
                "--report",
                str(paths[2]),
            ]
            with patch("sys.argv", decontamination_argv), patch("builtins.print"):
                self.assertEqual(main(), 0)

            cli_packed = root / "cli-packed"
            pack_argv = [
                "tepid-h1",
                "token-shard-pack",
                "--input",
                str(root / "governed-tokenized.jsonl"),
                "--output-directory",
                str(cli_packed),
                "--corpus-id",
                "m1-cli-governed-v1",
                "--vocab-size",
                "81920",
                "--eos-token-id",
                "2",
                "--data-audit-report",
                str(paths[0]),
                "--tokenizer-benchmark-report",
                str(paths[1]),
                "--decontamination-report",
                str(paths[2]),
            ]
            with patch("sys.argv", pack_argv), patch("builtins.print"):
                self.assertEqual(main(), 0)

            qualification_path = root / "cli-data-qualification.json"
            qualification_argv = [
                "tepid-h1",
                "m1-data-qualify",
                "--audit-report",
                str(paths[0]),
                "--tokenizer-report",
                str(paths[1]),
                "--decontamination-report",
                str(paths[2]),
                "--manifest",
                str(cli_packed / "manifest.json"),
                "--report",
                str(qualification_path),
            ]
            with patch("sys.argv", qualification_argv), patch("builtins.print"):
                self.assertEqual(main(), 0)

            report = json.loads(qualification_path.read_text(encoding="utf-8"))
            self.assertTrue(report["passed"])
            self.assertEqual(report["manifest"]["corpus_id"], "m1-cli-governed-v1")


if __name__ == "__main__":
    unittest.main()
