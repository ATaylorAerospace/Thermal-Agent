"""
Per-user conversation memory on Amazon Bedrock AgentCore Memory.

Two kinds of memory back the cloud advisor:

- Short-term: every turn is stored as an event under ``actorId`` (the user)
  and ``sessionId`` (the conversation), so a conversation can be replayed.
- Long-term: AgentCore extracts durable facts and preferences from those
  events into records under ``/users/{actorId}/``, which are searched
  semantically at the start of each turn.

Author: A Taylor
"""

import logging
import re
from datetime import datetime, timezone

import boto3

logger = logging.getLogger(__name__)

# Stricter than AgentCore's own actorId/sessionId patterns on purpose: no "/"
# or ":" so an id can never reach outside its own namespace, and the session
# id also satisfies the runtime's 33-character minimum. A UUID fits both.
USER_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_-]{7,63}$"
SESSION_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_-]{32,99}$"

# AgentCore's limits for one conversational text block and one search query.
MAX_EVENT_TEXT = 100_000
MAX_QUERY_TEXT = 10_000

_PAGE_SIZE = 100
_MAX_PAGES = 10

_ROLES = {"USER": "user", "ASSISTANT": "assistant"}


def _event_time(event):
    """Sort key for an event: its timestamp in seconds, or 0 when absent."""
    stamp = event.get("eventTimestamp")
    return stamp.timestamp() if isinstance(stamp, datetime) else 0.0


def is_valid_user_id(value):
    """Return True if value is an acceptable user (actor) id."""
    return isinstance(value, str) and re.fullmatch(USER_ID_PATTERN, value) is not None


def is_valid_session_id(value):
    """Return True if value is an acceptable conversation (session) id."""
    return isinstance(value, str) and re.fullmatch(SESSION_ID_PATTERN, value) is not None


def user_namespace(user_id):
    """Return the long-term memory namespace prefix that belongs to one user."""
    return f"/users/{user_id}/"


class AgentCoreMemory:
    """Reads and writes one AgentCore Memory resource.

    Author: A Taylor
    """

    def __init__(self, memory_id, region=None, client=None):
        """Initialize the memory wrapper.

        Args:
            memory_id: Identifier of the AgentCore Memory resource.
            region: AWS region of the memory resource.
            client: Optional pre-built ``bedrock-agentcore`` client (for testing).
        """
        self.memory_id = memory_id
        self.client = client or boto3.client("bedrock-agentcore", region_name=region)

    def recent_turns(self, user_id, session_id, limit=20):
        """Return the latest messages of one conversation, oldest first.

        Args:
            user_id: The user (actor) the conversation belongs to.
            session_id: The conversation id.
            limit: Maximum number of messages to return.

        Returns:
            List of ``{"role": "user" | "assistant", "text": str}``.
        """
        events = []
        token = None
        for _ in range(_MAX_PAGES):
            request = {
                "memoryId": self.memory_id,
                "actorId": user_id,
                "sessionId": session_id,
                "includePayloads": True,
                "maxResults": _PAGE_SIZE,
            }
            if token:
                request["nextToken"] = token
            page = self.client.list_events(**request)
            events.extend(page.get("events", []))
            token = page.get("nextToken")
            if not token:
                break

        # The API does not document an order, so sort by time here. Python's
        # sort is stable, which keeps same-timestamp events in arrival order.
        events.sort(key=_event_time)

        messages = []
        for event in events:
            for item in event.get("payload", []):
                conversational = item.get("conversational") or {}
                role = _ROLES.get(conversational.get("role"))
                text = (conversational.get("content") or {}).get("text")
                if role and text:
                    messages.append({"role": role, "text": text})
        return messages[-limit:] if limit else messages

    def record_turn(self, user_id, session_id, user_text, assistant_text):
        """Store one exchange as a single event.

        Args:
            user_id: The user (actor) the conversation belongs to.
            session_id: The conversation id.
            user_text: What the user said.
            assistant_text: What the advisor answered.
        """
        payload = [
            {"conversational": {"role": role, "content": {"text": text[:MAX_EVENT_TEXT]}}}
            for role, text in (("USER", user_text), ("ASSISTANT", assistant_text))
            if text
        ]
        if not payload:
            return
        self.client.create_event(
            memoryId=self.memory_id,
            actorId=user_id,
            sessionId=session_id,
            eventTimestamp=datetime.now(timezone.utc),
            payload=payload,
        )

    def recall(self, user_id, query, top_k=5):
        """Search this user's long-term memory for notes relevant to a query.

        Long-term memory is an enhancement, so a failed search is logged and
        reported as "nothing remembered" instead of failing the turn.

        Args:
            user_id: The user (actor) whose memory to search.
            query: Text to match against, normally the user's new message.
            top_k: Maximum number of notes to return.

        Returns:
            List of remembered note strings, most relevant first.
        """
        try:
            response = self.client.retrieve_memory_records(
                memoryId=self.memory_id,
                namespacePath=user_namespace(user_id),
                searchCriteria={"searchQuery": query[:MAX_QUERY_TEXT], "topK": top_k},
            )
        except Exception as exc:  # noqa: BLE001 — recall must never break a turn
            logger.warning("Long-term memory recall failed: %s", exc)
            return []
        notes = []
        for record in response.get("memoryRecordSummaries", []):
            text = (record.get("content") or {}).get("text")
            if text:
                notes.append(text)
        return notes
