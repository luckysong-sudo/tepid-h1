"""Additional coverage tests for agent conversation module."""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from tepid_h1.agent.conversation import Conversation, ConversationAgent, Message
from tepid_h1.agent.protocols import FinalAnswer, Role, ToolCall


class TestConversationExtended:
    def test_history_with_observations(self):
        conv = Conversation(task="task")
        conv.add_turn(
            Message(role=Role.USER, content="hi"),
            assistant_message=Message(role=Role.ASSISTANT, content="hello"),
            observations=[{"source": "tool", "content": "result"}],
        )
        history = conv.history
        assert len(history) >= 3
        # Check observation is included
        roles = [m.role for m in history]
        assert Role.OBSERVATION in roles

    def test_history_with_multiple_turns(self):
        conv = Conversation(task="multi")
        conv.add_turn(Message(role=Role.USER, content="q1"))
        conv.add_turn(
            Message(role=Role.USER, content="q2"),
            assistant_message=Message(role=Role.ASSISTANT, content="a2"),
        )
        conv.add_turn(Message(role=Role.USER, content="q3"))
        history = conv.history
        # q1, q2, a2, q3 = 4 messages
        assert len(history) == 4

    def test_get_context_empty(self):
        conv = Conversation(task="task")
        ctx = conv.get_context_for_model()
        assert "Task: task" in ctx

    def test_get_context_with_observations(self):
        conv = Conversation(task="task")
        conv.add_turn(
            Message(role=Role.USER, content="hi"),
            observations=[{"source": "api", "content": "data"}],
        )
        ctx = conv.get_context_for_model()
        assert "Observation: data" in ctx

    def test_current_turn_none_when_empty(self):
        conv = Conversation(task="task")
        assert conv.current_turn is None

    def test_turn_with_tool_calls(self):
        conv = Conversation(task="task")
        tc = ToolCall(call_id="c1", tool_name="search", arguments={"q": "test"})
        conv.add_turn(
            Message(role=Role.USER, content="search"),
            assistant_message=Message(role=Role.ASSISTANT, content="", tool_calls=[tc]),
        )
        ctx = conv.get_context_for_model()
        assert "Assistant called: {'q': 'test'}" in ctx


class TestConversationAgentExtended:
    def test_list_conversations_empty(self):
        runtime = MagicMock()
        agent = ConversationAgent(runtime)
        assert agent.list_conversations() == []

    def test_get_history_empty(self):
        runtime = MagicMock()
        agent = ConversationAgent(runtime)
        agent.create_conversation("task")
        history = agent.get_history("default")
        assert history == []

    def test_send_message_with_exception(self):
        runtime = MagicMock()
        runtime.run.side_effect = RuntimeError("model error")
        agent = ConversationAgent(runtime)
        agent.create_conversation("task")

        with pytest.raises(RuntimeError):
            agent.send_message("default", "hi")

    def test_multiple_conversations(self):
        runtime = MagicMock()
        runtime.run.return_value = FinalAnswer(content="done")
        agent = ConversationAgent(runtime)

        cid1 = agent.create_conversation("task1", conversation_id="c1")
        cid2 = agent.create_conversation("task2", conversation_id="c2")
        assert cid1 == "c1"
        assert cid2 == "c2"
        assert sorted(agent.list_conversations()) == ["c1", "c2"]

    def test_max_history_length_not_enforced_in_current_api(self):
        runtime = MagicMock()
        runtime.run.return_value = FinalAnswer(content="done")
        agent = ConversationAgent(runtime, max_history_length=2)
        agent.create_conversation("task")
        agent.send_message("default", "msg1")
        agent.send_message("default", "msg2")
        # Should not raise - max_history_length is stored but not enforced
        assert len(agent.list_conversations()) == 1
