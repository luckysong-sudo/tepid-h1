"""Tests for agent runtime retry edge cases."""
import unittest
from unittest.mock import MagicMock

from tepid_h1.agent.runtime import AgentRuntime, RetryExhausted, RuntimeDependencies


class TestRuntimeRetryEdgeCases(unittest.TestCase):
    """Tests for runtime retry edge cases."""

    def _make_runtime(self, max_retries=1, backoff=0.01):
        deps = MagicMock(spec=RuntimeDependencies)
        deps.telemetry = None
        deps.model = MagicMock()
        deps.context_builder = MagicMock()
        deps.policy = MagicMock()
        deps.tools = MagicMock()
        deps.verifier = MagicMock()
        return AgentRuntime(deps, max_retries=max_retries, retry_backoff=backoff)

    def test_retry_with_model_validation_error_raises_directly(self):
        """ModelValidationError should be raised without retry."""
        from tepid_h1.agent.protocols import ModelValidationError

        runtime = self._make_runtime(max_retries=3, backoff=0.001)
        call_count = [0]

        def raises_model_validation_error(*args, **kwargs):
            call_count[0] += 1
            raise ModelValidationError("invalid model")

        with self.assertRaises(ModelValidationError):
            runtime._run_with_retry(raises_model_validation_error)
        # Should not retry for ModelValidationError
        self.assertEqual(call_count[0], 1)

    def test_retry_with_retry_exhausted_raises_directly(self):
        """RetryExhausted should be raised without retry."""
        runtime = self._make_runtime(max_retries=3, backoff=0.001)
        call_count = [0]

        def raises_retry_exhausted(*args, **kwargs):
            call_count[0] += 1
            raise RetryExhausted("already exhausted")

        with self.assertRaises(RetryExhausted):
            runtime._run_with_retry(raises_retry_exhausted)
        # Should not retry for RetryExhausted
        self.assertEqual(call_count[0], 1)

    def test_invalid_max_retries_raises(self):
        """Test that negative max_retries raises ValueError."""
        deps = MagicMock(spec=RuntimeDependencies)
        with self.assertRaisesRegex(ValueError, "max_retries must be non-negative"):
            AgentRuntime(deps, max_retries=-1)
