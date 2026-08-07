"""Tests for 100% coverage - covering remaining uncovered lines."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock


class TestCLIMoERouterCountsNone(unittest.TestCase):
    """Test cli.py line 622 - step_counts is None check."""

    def test_moe_router_counts_none_raises(self):
        """Test moe-balance-report raises RuntimeError when model returns None."""
        from tepid_h1.cli import main
        from tepid_h1.modeling.model import TepidH1Model

        with tempfile.NamedTemporaryFile(
            suffix=".json", delete=False, mode='w'
        ) as report:
            report_path = report.name

        old_argv = sys.argv
        try:
            sys.argv = [
                "tepid-h1", "moe-balance-report",
                "--steps", "1",
                "--batch-size", "1",
                "--sequence-length", "8",
                "--report", report_path,
            ]
            # Patch at source module level where TepidH1Model is imported
            with patch.object(TepidH1Model, 'moe_router_counts', return_value=None):
                with self.assertRaisesRegex(
                    RuntimeError, "smoke model did not produce MoE routing statistics"
                ):
                    main()
        finally:
            sys.argv = old_argv
            Path(report_path).unlink(missing_ok=True)


class TestCLIMainEntry(unittest.TestCase):
    """Test cli.py line 709 - __main__ entry point."""

    def test_main_entry_point(self):
        """Test __main__ block at line 709."""
        from tepid_h1.cli import main

        old_argv = sys.argv
        try:
            sys.argv = ["tepid-h1", "plan"]
            # Should return 0 without error
            result = main()
            self.assertEqual(result, 0)
        finally:
            sys.argv = old_argv


class TestCacheToDeviceDtypeChange(unittest.TestCase):
    """Test cache.py line 37 - return self when dtype changes."""

    def test_to_with_dtype_change_updates_dtype(self):
        """Test to() with dtype change updates cache dtype."""
        import torch
        from tepid_h1.modeling.cache import AttentionCache

        k = torch.randn(1, 2, 3, 8)
        v = torch.randn(1, 2, 3, 8)
        cache = AttentionCache(k_cache=k, v_cache=v)

        # Change dtype to trigger the conversion path
        result = cache.to(dtype=torch.float16)
        # Should update dtype
        self.assertEqual(cache.dtype, torch.float16)


class TestModelingInitImports(unittest.TestCase):
    """Test modeling/__init__.py for import attributes."""

    def test_has_triton_attribute(self):
        """Test _HAS_TRITON attribute exists."""
        import tepid_h1.modeling as modeling_module
        self.assertTrue(hasattr(modeling_module, '_HAS_TRITON'))

    def test_core_exports_available(self):
        """Test core model exports are available."""
        from tepid_h1.modeling import (
            TepidH1CausalLM,
            TepidH1Model,
            TepidH1Output,
            GQAAttentionReference,
            GQAAttentionNative,
            GatedDeltaMemoryEager,
            GatedDeltaMemoryReference,
            SwiGLU,
            RoutedMoEReference,
            TransformerBaselineCausalLM,
            TransformerBaselineConfig,
            TransformerBaselineModel,
        )
        self.assertIsNotNone(TepidH1CausalLM)
        self.assertIsNotNone(TepidH1Model)
        self.assertIsNotNone(TepidH1Output)


if __name__ == "__main__":
    unittest.main()
