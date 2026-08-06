"""Additional tests for CLI module."""
import tempfile
import unittest


class CLICommandTests(unittest.TestCase):
    """Test CLI commands."""

    def test_version_command(self):
        """Test version output."""
        from tepid_h1.cli import build_parser

        parser = build_parser()
        # Check that --version action exists
        version_actions = [a for a in parser._actions if hasattr(a, 'option_strings') and '--version' in a.option_strings]
        assert len(version_actions) == 1

    def test_plan_default_variant(self):
        """Test plan command with default variant."""
        from tepid_h1.cli import build_parser

        parser = build_parser()
        args = parser.parse_args(["plan"])
        assert args.command == "plan"
        assert args.variant == "prototype"

    def test_plan_reference_variant(self):
        """Test plan command with reference variant."""
        from tepid_h1.cli import build_parser

        parser = build_parser()
        args = parser.parse_args(["plan", "--variant", "reference"])
        assert args.variant == "reference"

    def test_data_audit_command(self):
        """Test data-audit command parsing."""
        from tepid_h1.cli import build_parser

        parser = build_parser()
        with tempfile.NamedTemporaryFile(suffix=".json") as f:
            args = parser.parse_args(["data-audit", f.name])
            assert args.command == "data-audit"
            assert args.inventory.exists()

    def test_decontaminate_command(self):
        """Test decontaminate command parsing."""
        from tepid_h1.cli import build_parser

        parser = build_parser()
        with tempfile.NamedTemporaryFile(suffix=".jsonl") as training:
            with tempfile.NamedTemporaryFile(suffix=".jsonl") as benchmark:
                args = parser.parse_args([
                    "decontaminate",
                    "--training", training.name,
                    "--benchmark", benchmark.name,
                ])
                assert args.command == "decontaminate"
                assert args.ngram_size == 5
                assert args.threshold == 0.8

    def test_tokenizer_benchmark_command(self):
        """Test tokenizer-benchmark command parsing."""
        from tepid_h1.cli import build_parser

        parser = build_parser()
        with tempfile.NamedTemporaryFile(suffix=".json") as corpus:
            args = parser.parse_args([
                "tokenizer-benchmark",
                "--corpus", corpus.name,
                "--candidate", "1000=C:\\path\\to\\vocab.json",
            ])
            assert args.command == "tokenizer-benchmark"

    def test_train_smoke_command(self):
        """Test train-smoke command parsing."""
        from tepid_h1.cli import build_parser

        parser = build_parser()
        args = parser.parse_args([
            "train-smoke",
            "--steps", "100",
            "--batch-size", "8",
            "--sequence-length", "512",
        ])
        assert args.command == "train-smoke"
        assert args.steps == 100

    def test_compare_smoke_command(self):
        """Test compare-smoke command parsing."""
        from tepid_h1.cli import build_parser

        parser = build_parser()
        with tempfile.NamedTemporaryFile(suffix=".json") as corpus:
            with tempfile.NamedTemporaryFile(suffix=".json") as inventory:
                args = parser.parse_args([
                    "compare-smoke",
                    "--corpus", corpus.name,
                    "--inventory", inventory.name,
                ])
                assert args.command == "compare-smoke"

    def test_moe_balance_report_command(self):
        """Test moe-balance-report command parsing."""
        from tepid_h1.cli import build_parser

        parser = build_parser()
        args = parser.parse_args(["moe-balance-report"])
        assert args.command == "moe-balance-report"

    def test_corpus_stats_command(self):
        """Test corpus-stats command parsing."""
        from tepid_h1.cli import build_parser

        parser = build_parser()
        with tempfile.NamedTemporaryFile(suffix=".jsonl") as corpus:
            args = parser.parse_args(["corpus-stats", corpus.name])
            assert args.command == "corpus-stats"


class CLIParserTests(unittest.TestCase):
    """Test CLI parser edge cases."""

    def test_invalid_command(self):
        """Test invalid command."""
        from tepid_h1.cli import build_parser

        parser = build_parser()
        with self.assertRaises(SystemExit):
            parser.parse_args(["invalid-command"])

    def test_decontaminate_requires_files(self):
        """Test decontaminate requires training and benchmark files."""
        from tepid_h1.cli import build_parser

        parser = build_parser()
        with self.assertRaises(SystemExit):
            parser.parse_args(["decontaminate"])


class CLIFunctionTests(unittest.TestCase):
    """Test CLI helper functions."""

    def test_parse_candidate_valid(self):
        """Test parsing valid candidate."""
        from tepid_h1.cli import _parse_candidate

        vocab_size, path = _parse_candidate("1000=C:\\path\\to\\vocab.json")
        assert vocab_size == 1000
        assert path.name == "vocab.json"

    def test_parse_candidate_invalid(self):
        """Test parsing invalid candidate."""
        from tepid_h1.cli import _parse_candidate

        with self.assertRaises(ValueError):
            _parse_candidate("invalid")

    def test_parse_candidate_non_numeric_vocab(self):
        """Test parsing candidate with non-numeric vocab."""
        from tepid_h1.cli import _parse_candidate

        with self.assertRaises(ValueError):
            _parse_candidate("abc=C:\\path\\to\\vocab.json")


if __name__ == "__main__":
    unittest.main()
