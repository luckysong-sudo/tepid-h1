"""Additional tests for agent module coverage."""
import unittest

from tepid_h1.agent import (
    AgentRuntime,
    AllowlistPolicy,
    FinalAnswer,
    ListTelemetry,
    PolicyDecision,
    RuntimeDependencies,
    RuntimeState,
    StateContextBuilder,
    ToolCall,
    ToolRegistry,
    ToolResult,
)


class ScriptedModel:
    """Model that returns a final answer."""

    def __init__(self, answer="done"):
        self._answer = answer

    def generate_action(self, state):
        return FinalAnswer(content=self._answer, evidence_call_ids=())


class DummyContext:
    def build(self, state):
        return state


class DummyPolicy:
    def authorize(self, state, call):
        return PolicyDecision(allowed=True)


class DummyTools:
    def execute(self, call):
        return ToolResult(call_id=call.call_id, ok=True, output="ok")


class DummyVerifier:
    def verify_final(self, state, answer):
        return PolicyDecision(allowed=True)


class AgentSerializationTests(unittest.TestCase):
    """Tests for agent serialization functions."""

    def test_serialize_unknown_action(self):
        """Test serialization of unknown action types."""
        from tepid_h1.agent.defaults import _serialize_action

        class CustomAction:
            pass

        action = CustomAction()
        result = _serialize_action(action)
        self.assertEqual(result["kind"], "unknown")
        self.assertIn("type", result)

    def test_serialize_result_mapping(self):
        """Test serialization of mapping results."""
        from tepid_h1.agent.defaults import _serialize_result

        result = _serialize_result({"key": "value"})
        self.assertEqual(result["kind"], "mapping")
        self.assertEqual(result["data"], {"key": "value"})

    def test_serialize_result_other(self):
        """Test serialization of non-tool results."""
        from tepid_h1.agent.defaults import _serialize_result

        result = _serialize_result("string result")
        self.assertEqual(result["kind"], "other")
        self.assertEqual(result["type"], "str")


class AgentPolicyTests(unittest.TestCase):
    """Tests for agent policy engine."""

    def test_allowlist_policy_empty_init(self):
        """Test empty allowlist policy initialization."""
        policy = AllowlistPolicy()
        self.assertEqual(policy.allowed_tools, frozenset())

    def test_allowlist_policy_from_set(self):
        """Test allowlist policy from set."""
        policy = AllowlistPolicy({"tool1", "tool2"})
        self.assertEqual(policy.allowed_tools, frozenset({"tool1", "tool2"}))

    def test_allowlist_policy_authorize_empty(self):
        """Test authorization with empty allowlist."""
        policy = AllowlistPolicy()
        decision = policy.authorize(
            None,
            ToolCall(call_id="c1", tool_name="any_tool", arguments={})
        )
        self.assertFalse(decision.allowed)
        self.assertIn("not in the allowlist", decision.reason)


class AgentRegistryTests(unittest.TestCase):
    """Tests for tool registry."""

    def test_registry_empty(self):
        """Test empty tool registry."""
        registry = ToolRegistry()
        self.assertEqual(registry.registered_tools, frozenset())

    def test_registry_none_init(self):
        """Test registry with None tools."""
        registry = ToolRegistry(None)
        self.assertEqual(registry.registered_tools, frozenset())

    def test_registry_execute_not_found(self):
        """Test execution of unregistered tool."""
        registry = ToolRegistry()
        result = registry.execute(
            ToolCall(call_id="c1", tool_name="missing", arguments={})
        )
        self.assertFalse(result.ok)
        self.assertIn("not registered", result.error)

    def test_registry_execute_error(self):
        """Test execution that raises exception."""
        def failing_handler(args):
            raise ValueError("intentional error")

        registry = ToolRegistry({"fail": failing_handler})
        result = registry.execute(
            ToolCall(call_id="c1", tool_name="fail", arguments={})
        )
        self.assertFalse(result.ok)
        self.assertIn("ValueError", result.error)


class AgentTelemetryTests(unittest.TestCase):
    """Tests for agent telemetry."""

    def test_telemetry_record_tool_call(self):
        """Test telemetry recording for tool calls."""
        telemetry = ListTelemetry()
        state = RuntimeState(task="test", max_steps=5)
        action = ToolCall(call_id="c1", tool_name="search", arguments={"q": "test"})
        result = ToolResult(call_id="c1", ok=True, output="result")

        telemetry.record(state, action, result)
        self.assertEqual(len(telemetry.events), 1)
        event = telemetry.events[0]
        self.assertEqual(event["action"]["kind"], "tool_call")

    def test_telemetry_record_final_answer(self):
        """Test telemetry recording for final answers."""
        telemetry = ListTelemetry()
        state = RuntimeState(task="test", max_steps=5)
        action = FinalAnswer(content="done", evidence_call_ids=("c1",))
        result = PolicyDecision(allowed=True)

        telemetry.record(state, action, result)
        self.assertEqual(len(telemetry.events), 1)
        event = telemetry.events[0]
        self.assertEqual(event["action"]["kind"], "final_answer")


class AgentContextBuilderTests(unittest.TestCase):
    """Tests for context builder."""

    def test_state_context_builder_returns_state(self):
        """Test that StateContextBuilder returns the state."""
        builder = StateContextBuilder()
        state = RuntimeState(task="test", max_steps=10)
        result = builder.build(state)
        self.assertIs(result, state)


class AgentRuntimeEdgeCases(unittest.TestCase):
    """Tests for runtime edge cases."""

    def test_runtime_invalid_max_retries(self):
        """Test runtime with invalid max_retries."""
        with self.assertRaises(ValueError):
            AgentRuntime(
                RuntimeDependencies(
                    model=ScriptedModel(),
                    context_builder=DummyContext(),
                    policy=DummyPolicy(),
                    tools=DummyTools(),
                    verifier=DummyVerifier(),
                ),
                max_retries=-1
            )

    def test_runtime_invalid_retry_backoff(self):
        """Test runtime with invalid retry_backoff."""
        with self.assertRaises(ValueError):
            AgentRuntime(
                RuntimeDependencies(
                    model=ScriptedModel(),
                    context_builder=DummyContext(),
                    policy=DummyPolicy(),
                    tools=DummyTools(),
                    verifier=DummyVerifier(),
                ),
                retry_backoff=-0.1
            )

    def test_runtime_invalid_max_steps(self):
        """Test runtime with invalid max_steps."""
        runtime = AgentRuntime(
            RuntimeDependencies(
                model=ScriptedModel(),
                context_builder=DummyContext(),
                policy=DummyPolicy(),
                tools=DummyTools(),
                verifier=DummyVerifier(),
            )
        )
        with self.assertRaises(ValueError):
            runtime.run("test", max_steps=0)


if __name__ == "__main__":
    unittest.main()
