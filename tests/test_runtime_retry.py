"""Tests for retry logic edge cases in agent runtime."""

import time
import unittest
from unittest.mock import MagicMock

from tepid_h1.agent.runtime import AgentRuntime, RetryExhausted, RuntimeDependencies


class TestRuntimeRetry(unittest.TestCase):
    """Tests for runtime retry behavior."""

    def _make_runtime(self, max_retries=1, backoff=0.01):
        deps = MagicMock(spec=RuntimeDependencies)
        deps.telemetry = None
        deps.model = MagicMock()
        deps.context_builder = MagicMock()
        deps.policy = MagicMock()
        deps.tools = MagicMock()
        deps.verifier = MagicMock()
        return AgentRuntime(deps, max_retries=max_retries, retry_backoff=backoff)

    def test_retry_succeeds_on_last_attempt(self):
        """Test that operation succeeds on the final retry attempt."""
        runtime = self._make_runtime(max_retries=2, backoff=0.001)
        call_count = [0]

        def failing_then_success(*args, **kwargs):
            call_count[0] += 1
            if call_count[0] < 3:
                raise RuntimeError("transient error")
            return "success"

        result = runtime._run_with_retry(failing_then_success)
        self.assertEqual(result, "success")
        self.assertEqual(call_count[0], 3)

    def test_retry_exhausted_raises(self):
        """Test that RetryExhausted is raised after max retries."""
        runtime = self._make_runtime(max_retries=1, backoff=0.001)

        def always_fails(*args, **kwargs):
            raise RuntimeError("persistent error")

        with self.assertRaises(RetryExhausted) as ctx:
            runtime._run_with_retry(always_fails)

        self.assertIn("persistent error", str(ctx.exception))

    def test_retry_does_not_catch_runtime_error(self):
        """RuntimeError should propagate without being caught by retry."""
        runtime = self._make_runtime(max_retries=2, backoff=0.001)

        def raises_runtime_error(*args, **kwargs):
            raise RuntimeError("should not retry")

        with self.assertRaises(RuntimeError) as ctx:
            runtime._run_with_retry(raises_runtime_error)
        self.assertIn("should not retry", str(ctx.exception))

    def test_retry_sleeps_between_attempts(self):
        """Test that retries use exponential backoff."""
        runtime = self._make_runtime(max_retries=2, backoff=0.05)
        call_times = []

        def track_calls(*args, **kwargs):
            call_times.append(time.monotonic())
            raise RuntimeError("error")

        with self.assertRaises(RetryExhausted):
            runtime._run_with_retry(track_calls)

        # Should have 3 calls (initial + 2 retries)
        self.assertEqual(len(call_times), 3)
        # Verify time elapsed between calls
        self.assertGreater(call_times[1] - call_times[0], 0.04)
        self.assertGreater(call_times[2] - call_times[1], 0.04)

    def test_zero_retries(self):
        """Test that max_retries=0 means no retries."""
        runtime = self._make_runtime(max_retries=0, backoff=0.001)

        def fails_once(*args, **kwargs):
            raise RuntimeError("immediate failure")

        with self.assertRaises(RetryExhausted):
            runtime._run_with_retry(fails_once)

    def test_negative_retries_rejected(self):
        """Test that negative max_retries is rejected."""
        deps = MagicMock(spec=RuntimeDependencies)
        with self.assertRaises(ValueError):
            AgentRuntime(deps, max_retries=-1)

    def test_negative_backoff_rejected(self):
        """Test that negative retry_backoff is rejected."""
        deps = MagicMock(spec=RuntimeDependencies)
        with self.assertRaises(ValueError):
            AgentRuntime(deps, retry_backoff=-0.1)


if __name__ == "__main__":
    unittest.main()
