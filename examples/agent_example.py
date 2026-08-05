"""Agent runtime example for Tepid-H1."""
from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Any

from tepid_h1.agent import (
    AgentRuntime,
    AllowlistPolicy,
    EvidenceVerifier,
    FinalAnswer,
    ListTelemetry,
    RuntimeDependencies,
    StateContextBuilder,
    ToolCall,
    ToolRegistry,
)


@dataclass
class SimpleModel:
    """Mock model for demonstration."""

    def generate_action(self, context: Any) -> ToolCall | FinalAnswer:
        if not context.observations:
            return ToolCall(call_id="1", tool_name="search", arguments={"query": context.task})
        return FinalAnswer(content="The answer to your question is found.", evidence_call_ids=("1",))


def main() -> int:
    task = sys.argv[1] if len(sys.argv) > 1 else "What is 2+2?"

    tools = ToolRegistry()

    def search_tool(arguments: dict[str, Any]) -> str:
        query = arguments.get("query", "")
        return f"Results for: {query}"

    tools.register("search", search_tool)

    model = SimpleModel()
    context_builder = StateContextBuilder()
    policy = AllowlistPolicy(allowed_tools={"search"})
    verifier = EvidenceVerifier()
    telemetry = ListTelemetry()

    deps = RuntimeDependencies(
        model=model,
        context_builder=context_builder,
        policy=policy,
        tools=tools,
        verifier=verifier,
        telemetry=telemetry,
    )

    runtime = AgentRuntime(deps, max_retries=2)
    answer = runtime.run(task, max_steps=5)
    print(f"Task: {task}")
    print(f"Answer: {answer.content}")
    print(f"Events recorded: {len(telemetry.events)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())