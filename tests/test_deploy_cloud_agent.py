"""
Tests for the cloud advisor's AWS calls.

botocore's Stubber checks every request against the real AWS service model,
so these tests fail if a parameter name, type or required field is wrong,
without making any network call.

Author: A Taylor
"""

import importlib.util
import io
import json
from datetime import datetime, timezone
from pathlib import Path

import boto3
import pytest
from botocore.response import StreamingBody
from botocore.stub import ANY, Stubber

from src import api
from src.memory import AgentCoreMemory

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "deploy_cloud_agent.py"
spec = importlib.util.spec_from_file_location("deploy_cloud_agent", SCRIPT)
deploy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(deploy)

REGION = "us-east-1"
USER = "user-12345678"
SESSION = "3f2c9a4e-7b1d-4c8a-9e5f-0a1b2c3d4e5f"
MEMORY_ID = "ThermalAdvisorMemory-a1b2c3d4e5"
RUNTIME_ID = "thermal_advisor-a1b2c3d4e5"
RUNTIME_ARN = f"arn:aws:bedrock-agentcore:{REGION}:111122223333:runtime/{RUNTIME_ID}"
IMAGE = "111122223333.dkr.ecr.us-east-1.amazonaws.com/thermal-advisor:latest"
ROLE = "arn:aws:iam::111122223333:role/ThermalAdvisorRuntimeRole"
NOW = datetime(2026, 12, 1, tzinfo=timezone.utc)


def client(service):
    """Build a real boto3 client with dummy credentials (never called)."""
    return boto3.client(
        service,
        region_name=REGION,
        aws_access_key_id="testing",
        aws_secret_access_key="testing",
    )


@pytest.fixture
def data_plane():
    """A stubbed bedrock-agentcore client."""
    real = client("bedrock-agentcore")
    with Stubber(real) as stub:
        yield real, stub
        stub.assert_no_pending_responses()


@pytest.fixture
def control_plane():
    """A stubbed bedrock-agentcore-control client."""
    real = client("bedrock-agentcore-control")
    with Stubber(real) as stub:
        yield real, stub
        stub.assert_no_pending_responses()


def memory_description(status):
    return {
        "memory": {
            "arn": f"arn:aws:bedrock-agentcore:{REGION}:111122223333:memory/{MEMORY_ID}",
            "id": MEMORY_ID,
            "name": "ThermalAdvisorMemory",
            "eventExpiryDuration": 90,
            "status": status,
            "createdAt": NOW,
            "updatedAt": NOW,
        }
    }


class TestMemoryRequestsMatchTheServiceModel:
    """src/memory.py against the real bedrock-agentcore API. Author: A Taylor."""

    def test_list_events(self, data_plane):
        real, stub = data_plane
        stub.add_response(
            "list_events",
            {"events": [{
                "memoryId": MEMORY_ID, "actorId": USER, "sessionId": SESSION,
                "eventId": "0000001700000000000#abcdef01", "eventTimestamp": NOW,
                "payload": [{"conversational": {"role": "USER", "content": {"text": "Hi"}}}],
            }]},
            {"memoryId": MEMORY_ID, "actorId": USER, "sessionId": SESSION,
             "includePayloads": True, "maxResults": 100},
        )
        turns = AgentCoreMemory(MEMORY_ID, client=real).recent_turns(USER, SESSION)
        assert turns == [{"role": "user", "text": "Hi"}]

    def test_create_event(self, data_plane):
        real, stub = data_plane
        stub.add_response(
            "create_event",
            {"event": {
                "memoryId": MEMORY_ID, "actorId": USER, "sessionId": SESSION,
                "eventId": "0000001700000000000#abcdef01", "eventTimestamp": NOW,
                "payload": [],
            }},
            {"memoryId": MEMORY_ID, "actorId": USER, "sessionId": SESSION,
             "eventTimestamp": ANY,
             "payload": [
                 {"conversational": {"role": "USER", "content": {"text": "Hi"}}},
                 {"conversational": {"role": "ASSISTANT", "content": {"text": "Hello"}}},
             ]},
        )
        AgentCoreMemory(MEMORY_ID, client=real).record_turn(USER, SESSION, "Hi", "Hello")

    def test_retrieve_memory_records(self, data_plane):
        real, stub = data_plane
        stub.add_response(
            "retrieve_memory_records",
            {"memoryRecordSummaries": [{
                "memoryRecordId": "mem-0123456789abcdef0123456789abcdef0123456789",
                "content": {"text": "Prefers passive strategies"},
                "memoryStrategyId": "UserPreferences-a1b2c3d4e5",
                "namespaces": [f"/users/{USER}/preferences/"],
                "createdAt": NOW,
            }]},
            {"memoryId": MEMORY_ID, "namespacePath": f"/users/{USER}/",
             "searchCriteria": {"searchQuery": "advice?", "topK": 5}},
        )
        notes = AgentCoreMemory(MEMORY_ID, client=real).recall(USER, "advice?")
        assert notes == ["Prefers passive strategies"]


class TestChatRequestMatchesTheServiceModel:
    """The API's InvokeAgentRuntime call. Author: A Taylor."""

    def test_invoke_agent_runtime(self, data_plane, monkeypatch):
        from fastapi.testclient import TestClient

        real, stub = data_plane
        body = json.dumps({"answer": "Active.", "tool_calls": [], "memories_used": 0}).encode()
        stub.add_response(
            "invoke_agent_runtime",
            {"response": StreamingBody(io.BytesIO(body), len(body)),
             "contentType": "application/json", "statusCode": 200},
            {"agentRuntimeArn": RUNTIME_ARN, "runtimeSessionId": SESSION,
             "contentType": "application/json", "accept": "application/json",
             "payload": ANY},
        )
        monkeypatch.setenv("AGENTCORE_RUNTIME_ARN", RUNTIME_ARN)
        monkeypatch.setenv("AGENTCORE_MEMORY_ID", MEMORY_ID)
        monkeypatch.setenv("AGENTCORE_REGION", REGION)
        monkeypatch.setattr(api, "get_agentcore_client", lambda region: real)

        response = TestClient(api.app).post(
            "/api/chat", json={"user_id": USER, "session_id": SESSION, "message": "Hi"}
        )
        assert response.status_code == 200
        assert response.json()["answer"] == "Active."


class TestEnsureMemory:
    """Memory creation and reuse. Author: A Taylor."""

    def test_creates_memory_with_per_user_namespaces(self, control_plane):
        real, stub = control_plane
        stub.add_response("list_memories", {"memories": []}, {})
        stub.add_response(
            "create_memory",
            memory_description("CREATING"),
            {"name": "ThermalAdvisorMemory", "description": ANY,
             "eventExpiryDuration": 90, "memoryStrategies": deploy.MEMORY_STRATEGIES},
        )
        stub.add_response("get_memory", memory_description("CREATING"), {"memoryId": MEMORY_ID})
        stub.add_response("get_memory", memory_description("ACTIVE"), {"memoryId": MEMORY_ID})

        assert deploy.ensure_memory(real, sleep=lambda _: None) == MEMORY_ID

    def test_every_strategy_is_scoped_to_one_user(self):
        """Each namespace must sit under the prefix src/memory.py searches."""
        for strategy in deploy.MEMORY_STRATEGIES:
            (settings,) = strategy.values()
            for template in settings["namespaceTemplates"]:
                assert template.startswith("/users/{actorId}/")

    def test_reuses_memory_from_an_earlier_deployment(self, control_plane):
        real, stub = control_plane
        stub.add_response(
            "list_memories",
            {"memories": [{
                "arn": f"arn:aws:bedrock-agentcore:{REGION}:111122223333:memory/{MEMORY_ID}",
                "id": MEMORY_ID, "status": "ACTIVE", "createdAt": NOW, "updatedAt": NOW,
            }]},
            {},
        )
        stub.add_response("get_memory", memory_description("ACTIVE"), {"memoryId": MEMORY_ID})

        assert deploy.ensure_memory(real, sleep=lambda _: None) == MEMORY_ID

    def test_failed_memory_is_reported(self, control_plane):
        real, stub = control_plane
        stub.add_response("get_memory", memory_description("FAILED"), {"memoryId": MEMORY_ID})

        with pytest.raises(RuntimeError, match="FAILED"):
            deploy.ensure_memory(real, memory_id=MEMORY_ID, sleep=lambda _: None)


class TestDeployRuntime:
    """Runtime create and update. Author: A Taylor."""

    ENV = {"AGENTCORE_MEMORY_ID": MEMORY_ID, "ERGO_MODEL_ID": "us.amazon.ergo-1.0"}
    SETTINGS = {
        "agentRuntimeArtifact": {"containerConfiguration": {"containerUri": IMAGE}},
        "roleArn": ROLE,
        "networkConfiguration": {"networkMode": "PUBLIC"},
        "protocolConfiguration": {"serverProtocol": "HTTP"},
        "environmentVariables": ENV,
    }

    def runtime(self, status):
        return {
            "agentRuntimeArn": RUNTIME_ARN, "agentRuntimeId": RUNTIME_ID,
            "agentRuntimeVersion": "1", "createdAt": NOW, "status": status,
        }

    def described(self, status):
        return {
            **self.runtime(status),
            "agentRuntimeName": "thermal_advisor", "lastUpdatedAt": NOW,
            "roleArn": ROLE, "networkConfiguration": {"networkMode": "PUBLIC"},
            "lifecycleConfiguration": {},
        }

    def test_creates_a_new_runtime(self, control_plane):
        real, stub = control_plane
        stub.add_response("list_agent_runtimes", {"agentRuntimes": []}, {})
        stub.add_response(
            "create_agent_runtime", self.runtime("CREATING"),
            {"agentRuntimeName": "thermal_advisor", **self.SETTINGS},
        )
        stub.add_response("get_agent_runtime", self.described("READY"), {"agentRuntimeId": RUNTIME_ID})

        arn = deploy.deploy_runtime(
            real, "thermal_advisor", IMAGE, ROLE, self.ENV, sleep=lambda _: None
        )
        assert arn == RUNTIME_ARN

    def test_updates_an_existing_runtime(self, control_plane):
        real, stub = control_plane
        stub.add_response(
            "list_agent_runtimes",
            {"agentRuntimes": [{
                "agentRuntimeArn": RUNTIME_ARN, "agentRuntimeId": RUNTIME_ID,
                "agentRuntimeVersion": "1", "agentRuntimeName": "thermal_advisor",
                "description": "Cloud advisor", "lastUpdatedAt": NOW, "status": "READY",
            }]},
            {},
        )
        updated = {**self.runtime("UPDATING"), "lastUpdatedAt": NOW}
        stub.add_response(
            "update_agent_runtime", updated, {"agentRuntimeId": RUNTIME_ID, **self.SETTINGS}
        )
        stub.add_response("get_agent_runtime", self.described("READY"), {"agentRuntimeId": RUNTIME_ID})

        arn = deploy.deploy_runtime(
            real, "thermal_advisor", IMAGE, ROLE, self.ENV, sleep=lambda _: None
        )
        assert arn == RUNTIME_ARN

    def test_failed_runtime_is_reported(self, control_plane):
        real, stub = control_plane
        stub.add_response("list_agent_runtimes", {"agentRuntimes": []}, {})
        stub.add_response(
            "create_agent_runtime", self.runtime("CREATING"),
            {"agentRuntimeName": "thermal_advisor", **self.SETTINGS},
        )
        stub.add_response(
            "get_agent_runtime", self.described("CREATE_FAILED"), {"agentRuntimeId": RUNTIME_ID}
        )

        with pytest.raises(RuntimeError, match="CREATE_FAILED"):
            deploy.deploy_runtime(
                real, "thermal_advisor", IMAGE, ROLE, self.ENV, sleep=lambda _: None
            )
