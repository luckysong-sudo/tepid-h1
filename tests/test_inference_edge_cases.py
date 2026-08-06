"""Tests for inference edge cases."""

import unittest

import torch

from tepid_h1.inference import (
    _apply_repetition_penalty,
    _expand_states,
    _top_k_filter,
    _top_p_filter,
)


class TestInferenceEdgeCases(unittest.TestCase):
    """Tests for inference edge cases."""

    def test_top_k_filter_zero(self):
        """Test top-k filter with k=0 returns unchanged logits."""
        logits = torch.randn(1, 10)
        result = _top_k_filter(logits, 0)
        self.assertTrue(torch.equal(result, logits))

    def test_top_k_filter_single(self):
        """Test top-k filter with k=1."""
        logits = torch.randn(1, 10)
        result = _top_k_filter(logits, 1)
        # Should keep only highest logit
        self.assertEqual(torch.sum(result == float("-inf")), 9)

    def test_top_k_filter_equal_to_vocab(self):
        """Test top-k filter with k equal to vocab size."""
        logits = torch.randn(1, 10)
        result = _top_k_filter(logits, 10)
        # Should not modify logits when k == vocab size
        self.assertTrue(torch.equal(result, logits))

    def test_top_p_filter_zero(self):
        """Test top-p filter with p=0."""
        logits = torch.randn(1, 10)
        result = _top_p_filter(logits, 0.0)
        # Should keep only highest logit
        self.assertEqual(torch.sum(result == float("-inf")), 9)

    def test_top_p_filter_one(self):
        """Test top-p filter with p=1.0."""
        logits = torch.randn(1, 10)
        result = _top_p_filter(logits, 1.0)
        # Should not modify logits when p=1.0
        self.assertTrue(torch.equal(result, logits))

    def test_repetition_penalty_identity(self):
        """Test repetition penalty with penalty=1.0 (identity)."""
        logits = torch.randn(1, 10)
        result = _apply_repetition_penalty(logits, 1.0)
        self.assertTrue(torch.equal(result, logits))

    def test_repetition_penalty_non_2d(self):
        """Test repetition penalty with non-2D input."""
        logits = torch.randn(2, 3, 10)
        result = _apply_repetition_penalty(logits, 1.5)
        self.assertTrue(torch.equal(result, logits))

    def test_expand_states_none(self):
        """Test expanding states when input is None."""
        result = _expand_states(None, 2)
        self.assertIsNone(result)

    def test_expand_states_empty_tuple(self):
        """Test expanding empty tuple."""
        result = _expand_states((), 2)
        self.assertEqual(result, ())

    def test_expand_states_tensor(self):
        """Test expanding tensor states."""
        tensor = torch.randn(2, 4)
        result = _expand_states((tensor,), 2)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].shape, (4, 4))  # 2*2=4 sequences


if __name__ == "__main__":
    unittest.main()
