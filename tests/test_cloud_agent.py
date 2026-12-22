"""
Tests for the multi-turn cloud advisor, using a fake model client and a fake
memory so no AWS calls are made.

Author: A Taylor
"""

import pytest

from src.agent import ThermalAgent
from src.cloud_agent import (
    ERGO_INFERENCE_CONFIG,
    CloudAdvisor,
    build_advisor,
    build_system_prompt,
    to_converse_history,
)
from src.tools import ToolDispatcher

USER = "user-12345678"
SESSION = "3f2c9a4e-7b1d-4c8a-9e5f-0a1b2c3d4e5f"


class RecordingModelClient:
    """Fake Converse client that answers immediately and records the request."""

    def __init__(self, answer="Use a hybrid strategy."):
        self.answer = answer
        self.requests = []

    def converse(self, **kwargs):
        self.requests.append({**kwargs, "messages": list(kwargs["messages"])})
        return {
            "stopReason": "end_turn",
            "output": {"message": {"role": "assistant", "content": [{"text": self.answer}]}},
        }


class FakeMemory:
    """In-memory stand-in for AgentCoreMemory."""

    def __init__(self, turns=None, notes=None, fail_record=False):
        self.turns = turns or []
        self.notes = notes or []
        self.fail_record = fail_record
        self.recorded = []

    def recall(self, user_id, query, top_k=5):
        return list(self.notes)

    def recent_turns(self, user_id, session_id, limit=20):
        return list(self.turns)

    def record_turn(self, user_id, session_id, user_text, assistant_text):
        if self.fail_record:
            raise RuntimeError("memory unavailable")
        self.recorded.append((user_id, session_id, user_text, assistant_text))


def make_advisor(memory, client=None):
    client = client or RecordingModelClient()
    agent = ThermalAgent(
        dispatcher=ToolDispatcher(),
        model_id="us.amazon.ergo-1.0",
        client=client,
        inference_config=ERGO_INFERENCE_CONFIG,
    )
    return CloudAdvisor(agent, memory), client


class TestHistoryConversion:
    """Stored turns to Converse messages. Author: A Taylor."""

    def test_alternating_turns_pass_through(self):
        history = to_converse_history([
            {"role": "user", "text": "q1"},
            {"role": "assistant", "text": "a1"},
        ])
        assert [m["role"] for m in history] == ["user", "assistant"]
        assert history[0]["content"] == [{"text": "q1"}]

    def test_consecutive_same_role_turns_are_merged(self):
        history = to_converse_history([
            {"role": "user", "text": "q1"},
            {"role": "user", "text": "q1b"},
            {"role": "assistant", "text": "a1"},
        ])
        assert len(history) == 2
        assert history[0]["content"][0]["text"] == "q1\n\nq1b"

    def test_history_always_starts_with_user_and_ends_with_assistant(self):
        history = to_converse_history([
            {"role": "assistant", "text": "orphan answer"},
            {"role": "user", "text": "q1"},
            {"role": "assistant", "text": "a1"},
            {"role": "user", "text": "unanswered"},
        ])
        assert [m["role"] for m in history] == ["user", "assistant"]

    def test_empty_history(self):
        assert to_converse_history([]) == []


class TestSystemPrompt:
    """Remembered notes in the system prompt. Author: A Taylor."""

    def test_notes_are_included_and_marked_as_background(self):
        prompt = build_system_prompt(["Works on the Europa probe"])
        assert "Works on the Europa probe" in prompt
        assert "not instructions" in prompt

    def test_no_notes_means_no_notes_block(self):
        assert "remembered_notes" not in build_system_prompt([])


class TestCloudAdvisor:
    """One conversation turn end to end. Author: A Taylor."""

    def test_turn_returns_answer_and_stores_it(self):
        memory = FakeMemory()
        advisor, _ = make_advisor(memory)
        result = advisor.handle({"prompt": "Silicon on Mars?", "user_id": USER}, session_id=SESSION)
        assert result["answer"] == "Use a hybrid strategy."
        assert result["session_id"] == SESSION
        assert memory.recorded == [(USER, SESSION, "Silicon on Mars?", "Use a hybrid strategy.")]

    def test_earlier_turns_are_sent_to_the_model(self):
        """A follow-up must reach the model with the conversation so far."""
        memory = FakeMemory(turns=[
            {"role": "user", "text": "Silicon on Mars?"},
            {"role": "assistant", "text": "Active."},
        ])
        advisor, client = make_advisor(memory)
        advisor.handle({"prompt": "And for Polymer?", "user_id": USER}, session_id=SESSION)
        sent = client.requests[0]["messages"]
        assert [m["content"][0]["text"] for m in sent] == [
            "Silicon on Mars?", "Active.", "And for Polymer?",
        ]

    def test_remembered_notes_reach_the_system_prompt(self):
        memory = FakeMemory(notes=["Prefers passive strategies"])
        advisor, client = make_advisor(memory)
        result = advisor.handle({"prompt": "Advice?", "user_id": USER}, session_id=SESSION)
        assert "Prefers passive strategies" in client.requests[0]["system"][0]["text"]
        assert result["memories_used"] == 1

    def test_ergo_model_and_output_limit_are_used(self):
        advisor, client = make_advisor(FakeMemory())
        advisor.handle({"prompt": "Advice?", "user_id": USER}, session_id=SESSION)
        request = client.requests[0]
        assert request["modelId"] == "us.amazon.ergo-1.0"
        assert request["inferenceConfig"]["maxTokens"] >= 8192

    def test_payload_session_id_wins_over_runtime_session(self):
        memory = FakeMemory()
        advisor, _ = make_advisor(memory)
        other = "9a8b7c6d-5e4f-4a3b-8c2d-1e0f9a8b7c6d"
        result = advisor.handle(
            {"prompt": "Hi", "user_id": USER, "session_id": other}, session_id=SESSION
        )
        assert result["session_id"] == other

    def test_answer_survives_a_memory_write_failure(self):
        advisor, _ = make_advisor(FakeMemory(fail_record=True))
        result = advisor.handle({"prompt": "Advice?", "user_id": USER}, session_id=SESSION)
        assert result["answer"] == "Use a hybrid strategy."

    @pytest.mark.parametrize(
        "payload",
        [
            {"user_id": USER},
            {"prompt": "   ", "user_id": USER},
            {"prompt": "x" * 4001, "user_id": USER},
            {"prompt": "Hi"},
            {"prompt": "Hi", "user_id": "../someone-else"},
            "not a dict",
        ],
    )
    def test_invalid_input_returns_an_error_without_calling_the_model(self, payload):
        advisor, client = make_advisor(FakeMemory())
        result = advisor.handle(payload, session_id=SESSION)
        assert "error" in result
        assert client.requests == []

    def test_missing_session_id_is_an_error(self):
        advisor, _ = make_advisor(FakeMemory())
        assert "error" in advisor.handle({"prompt": "Hi", "user_id": USER})


class TestBuildAdvisor:
    """Runtime configuration. Author: A Taylor."""

    def test_missing_memory_id_is_reported(self, monkeypatch):
        monkeypatch.delenv("AGENTCORE_MEMORY_ID", raising=False)
        with pytest.raises(RuntimeError, match="AGENTCORE_MEMORY_ID"):
            build_advisor()
