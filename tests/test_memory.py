"""
Tests for the AgentCore Memory wrapper, using a fake client.

Author: A Taylor
"""

from datetime import datetime, timedelta, timezone

from src.memory import (
    AgentCoreMemory,
    is_valid_session_id,
    is_valid_user_id,
    user_namespace,
)

USER = "user-12345678"
SESSION = "3f2c9a4e-7b1d-4c8a-9e5f-0a1b2c3d4e5f"
T0 = datetime(2026, 12, 1, tzinfo=timezone.utc)


def event(minutes, *items):
    """Build a stored event with conversational (role, text) items."""
    return {
        "eventTimestamp": T0 + timedelta(minutes=minutes),
        "payload": [
            {"conversational": {"role": role, "content": {"text": text}}}
            for role, text in items
        ],
    }


class FakeMemoryClient:
    """Stand-in for the bedrock-agentcore client's memory operations."""

    def __init__(self, pages=None, records=None, fail_recall=False):
        self.pages = pages or [[]]
        self.records = records or []
        self.fail_recall = fail_recall
        self.created = []
        self.list_requests = []
        self.recall_request = None

    def list_events(self, **kwargs):
        self.list_requests.append(kwargs)
        index = int(kwargs.get("nextToken", 0))
        page = {"events": self.pages[index]}
        if index + 1 < len(self.pages):
            page["nextToken"] = str(index + 1)
        return page

    def create_event(self, **kwargs):
        self.created.append(kwargs)

    def retrieve_memory_records(self, **kwargs):
        self.recall_request = kwargs
        if self.fail_recall:
            raise RuntimeError("search unavailable")
        return {
            "memoryRecordSummaries": [{"content": {"text": t}} for t in self.records]
        }


class TestIdValidation:
    """User and session id rules. Author: A Taylor."""

    def test_uuid_is_valid_for_both(self):
        assert is_valid_user_id(SESSION)
        assert is_valid_session_id(SESSION)

    def test_path_characters_are_rejected(self):
        """Ids must not be able to reach into another user's namespace."""
        for bad in ("abc/../other-user", "user:12345678", "/users/x12345", "a b c d e f g h"):
            assert not is_valid_user_id(bad)

    def test_short_or_missing_ids_are_rejected(self):
        assert not is_valid_user_id("short")
        assert not is_valid_user_id(None)
        assert not is_valid_session_id("too-short-for-the-runtime")

    def test_namespace_ends_with_a_slash(self):
        """A trailing slash stops 'user-1' matching 'user-10' as a prefix."""
        assert user_namespace(USER) == f"/users/{USER}/"


class TestRecentTurns:
    """Reading a conversation back. Author: A Taylor."""

    def test_turns_are_returned_oldest_first(self):
        """Events arrive in no guaranteed order and must be sorted by time."""
        client = FakeMemoryClient(pages=[[
            event(5, ("USER", "And for Polymer?"), ("ASSISTANT", "Passive.")),
            event(1, ("USER", "Silicon on Mars?"), ("ASSISTANT", "Active.")),
        ]])
        turns = AgentCoreMemory("mem-1", client=client).recent_turns(USER, SESSION)
        assert [t["text"] for t in turns] == [
            "Silicon on Mars?", "Active.", "And for Polymer?", "Passive.",
        ]
        assert [t["role"] for t in turns] == ["user", "assistant", "user", "assistant"]

    def test_request_is_scoped_to_user_and_session(self):
        client = FakeMemoryClient()
        AgentCoreMemory("mem-1", client=client).recent_turns(USER, SESSION)
        request = client.list_requests[0]
        assert request["memoryId"] == "mem-1"
        assert request["actorId"] == USER
        assert request["sessionId"] == SESSION
        assert request["includePayloads"] is True

    def test_pages_are_followed(self):
        client = FakeMemoryClient(pages=[
            [event(1, ("USER", "first"))],
            [event(2, ("ASSISTANT", "second"))],
        ])
        turns = AgentCoreMemory("mem-1", client=client).recent_turns(USER, SESSION)
        assert [t["text"] for t in turns] == ["first", "second"]
        assert len(client.list_requests) == 2

    def test_limit_keeps_the_latest_messages(self):
        client = FakeMemoryClient(pages=[[
            event(i, ("USER", f"q{i}"), ("ASSISTANT", f"a{i}")) for i in range(5)
        ]])
        turns = AgentCoreMemory("mem-1", client=client).recent_turns(USER, SESSION, limit=2)
        assert [t["text"] for t in turns] == ["q4", "a4"]

    def test_non_conversational_items_are_skipped(self):
        client = FakeMemoryClient(pages=[[
            {"eventTimestamp": T0, "payload": [{"blob": "state"}]},
            event(1, ("TOOL", "tool output"), ("USER", "hello")),
        ]])
        turns = AgentCoreMemory("mem-1", client=client).recent_turns(USER, SESSION)
        assert turns == [{"role": "user", "text": "hello"}]


class TestRecordAndRecall:
    """Writing turns and searching long-term memory. Author: A Taylor."""

    def test_record_turn_stores_one_event_with_both_messages(self):
        client = FakeMemoryClient()
        AgentCoreMemory("mem-1", client=client).record_turn(USER, SESSION, "Hi", "Hello")
        (created,) = client.created
        assert created["actorId"] == USER
        assert created["sessionId"] == SESSION
        roles = [item["conversational"]["role"] for item in created["payload"]]
        assert roles == ["USER", "ASSISTANT"]

    def test_record_turn_skips_an_empty_answer(self):
        """AgentCore rejects empty text, so an empty answer is left out."""
        client = FakeMemoryClient()
        AgentCoreMemory("mem-1", client=client).record_turn(USER, SESSION, "Hi", "")
        assert len(client.created[0]["payload"]) == 1

    def test_recall_searches_only_this_users_namespace(self):
        client = FakeMemoryClient(records=["Prefers passive strategies"])
        notes = AgentCoreMemory("mem-1", client=client).recall(USER, "what should I use?")
        assert notes == ["Prefers passive strategies"]
        assert client.recall_request["namespacePath"] == f"/users/{USER}/"
        assert client.recall_request["searchCriteria"]["searchQuery"] == "what should I use?"

    def test_recall_failure_returns_nothing(self):
        """A failed search must not break the conversation turn."""
        client = FakeMemoryClient(fail_recall=True)
        assert AgentCoreMemory("mem-1", client=client).recall(USER, "anything") == []
