"""Tests for agent runtime coverage gaps."""
import unittest
from unittest.mock import MagicMock, patch

from tepid_h1.agent.runtime import AgentRuntime, RetryExhausted, RuntimeDependencies


class TestRuntimeCoverageGaps(unittest.TestCase):
    """Test runtime module coverage gaps."""

    def test_record_with_telemetry(self):
        """Test _record method when telemetry is present."""
        deps = MagicMock(spec=RuntimeDependencies)
        deps.telemetry = MagicMock()
        deps.model = MagicMock()
        deps.context_builder = MagicMock()
        deps.policy = MagicMock()
        deps.tools = MagicMock()
        deps.verifier = MagicMock()

        runtime = AgentRuntime(deps)
        state = MagicMock()
        action = MagicMock()
        result = MagicMock()

        runtime._record(state, action, result)
        deps.telemetry.record.assert_called_once_with(state, action, result)

    def test_record_without_telemetry(self):
        """Test _record method when telemetry is None."""
        deps = MagicMock(spec=RuntimeDependencies)
        deps.telemetry = None
        deps.model = MagicMock()
        deps.context_builder = MagicMock()
        deps.policy = MagicMock()
        deps.tools = MagicMock()
        deps.verifier = MagicMock()

        runtime = AgentRuntime(deps)
        state = MagicMock()
        action = MagicMock()
        result = MagicMock()

        # Should not raise
        runtime._record(state, action, result)

    def test_retry_loop_executes_at_least_once(self):
        """Test that _run_with_retry executes the callback."""
        deps = MagicMock(spec=RuntimeDependencies)
        deps.telemetry = None
        deps.model = MagicMock()
        deps.context_builder = MagicMock()
        deps.policy = MagicMock()
        deps.tools = MagicMock()
        deps.verifier = MagicMock()

        runtime = AgentRuntime(deps, max_retries=1, retry_backoff=0.001)

        call_count = [0]

        def successful_callback(*args, **kwargs):
            call_count[0] += 1
            return "success"

        result = runtime._run_with_retry(successful_callback)
        self.assertEqual(result, "success")
        self.assertEqual(call_count[0], 1)

    def test_retry_loop_with_single_failure(self):
        """Test _run_with_retry with one failure then success."""
        deps = MagicMock(spec=RuntimeDependencies)
        deps.telemetry = None
        deps.model = MagicMock()
        deps.context_builder = MagicMock()
        deps.policy = MagicMock()
        deps.tools = MagicMock()
        deps.verifier = MagicMock()

        runtime = AgentRuntime(deps, max_retries=2, retry_backoff=0.001)

        call_count = [0]

        def fail_then_success(*args, **kwargs):
            call_count[0] += 1
            if call_count[0] < 2:
                raise ValueError("transient error")
            return "success"

        result = runtime._run_with_retry(fail_then_success)
        self.assertEqual(result, "success")
        self.assertEqual(call_count[0], 2)


if __name__ == "__main__":
    unittest.main()
