"""
Tests for the web app's HTTP API.

The agent is replaced with a fake, so the endpoints are exercised without any
AWS or model calls.

Author: A Taylor
"""

import io
import json

import pytest
from fastapi.testclient import TestClient

from src import api

AWS_VARS = (
    "AWS_ACCESS_KEY_ID",
    "AWS_PROFILE",
    "AWS_CONTAINER_CREDENTIALS_RELATIVE_URI",
    "AWS_WEB_IDENTITY_TOKEN_FILE",
)

SCENARIO = {
    "instrument": "Spectrometer",
    "material": "Indium Phosphide",
    "environment": "Jovian System",
    "thermal_effect": "Spectral Drift",
}


class FakeAgent:
    """Records the query and returns a canned agent result."""

    def __init__(self):
        self.last_query = None

    def run(self, query):
        self.last_query = query
        return {
            "answer": "Recommended strategy: Hybrid.",
            "tool_calls": [
                {
                    "name": "simulate_thermal_drift",
                    "input": {"material": "Indium Phosphide", "environment": "Jovian System"},
                    "result": {"risk": "Critical"},
                }
            ],
        }


class FailingAgent:
    """Raises on every run, like an unreachable model backend."""

    def run(self, query):
        raise RuntimeError("backend unreachable")


@pytest.fixture
def client():
    """Return a test client for the API."""
    return TestClient(api.app)


@pytest.fixture
def no_aws(monkeypatch):
    """Remove every AWS credential source from the environment."""
    for name in AWS_VARS:
        monkeypatch.delenv(name, raising=False)


class TestMeta:
    """Reference-data endpoint. Author: A Taylor."""

    def test_meta_lists_options(self, client):
        """meta should expose every option list the UI renders."""
        data = client.get("/api/meta").json()
        assert "Silicon" in data["materials"]
        assert "Jovian System" in data["environments"]
        assert len(data["instruments"]) == 4
        assert len(data["thermal_effects"]) == 4
        assert data["material_properties"]["Silicon"]["dn_dT"] == pytest.approx(1.87e-4)
        assert data["environment_delta_t"]["Jovian System"] == 180

    def test_meta_offers_the_dataset_category_values(self, client):
        """Form options should be values the classifier was trained on."""
        data = client.get("/api/meta").json()
        assert data["instruments"] == [
            "Laser Altimeter (LIDAR)",
            "Hyperspectral Spectrometer",
            "Infrared Spectrometer",
            "Interferometer",
        ]
        assert "Outer Solar System (beyond Saturn)" in data["environments"]
        assert (
            "temperature-induced refractive index changes causing spectral drift"
            in data["thermal_effects"]
        )
        assert data["material_properties"]["Polymer"]["dn_dT"] < 0

    def test_agent_not_ready_for_bedrock_without_credentials(
        self, client, no_aws, monkeypatch
    ):
        """The Bedrock provider without credentials should report not ready."""
        monkeypatch.setattr(api, "get_agent_provider", lambda: "bedrock")
        assert client.get("/api/meta").json()["agent_ready"] is False

    def test_agent_ready_for_local_provider(self, client, no_aws, monkeypatch):
        """The local provider needs no AWS credentials."""
        monkeypatch.setattr(api, "get_agent_provider", lambda: "local")
        data = client.get("/api/meta").json()
        assert data["provider"] == "local"
        assert data["agent_ready"] is True


class TestSimulate:
    """Physics simulator endpoint. Author: A Taylor."""

    def test_simulate_uses_environment_default(self, client):
        """Omitting delta_t should use the environment's default swing."""
        response = client.post(
            "/api/simulate",
            json={"material": "Indium Phosphide", "environment": "Jovian System"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["delta_T"] == 180
        assert data["risk"] == "Critical"
        assert data["recommended_strategy_hint"] == "Hybrid"

    def test_simulate_custom_delta_t(self, client):
        """An explicit delta_t should override the environment default."""
        response = client.post(
            "/api/simulate",
            json={"material": "Silicon", "environment": "Mars Transit", "delta_t": 10},
        )
        assert response.status_code == 200
        assert response.json()["delta_T"] == 10

    def test_unknown_material_is_a_client_error(self, client):
        """An unknown material should return 400 with the simulator's message."""
        response = client.post(
            "/api/simulate",
            json={"material": "Unobtanium", "environment": "Mars Transit"},
        )
        assert response.status_code == 400
        assert "Unknown material" in response.json()["detail"]

    def test_negative_delta_t_is_a_client_error(self, client):
        """A negative temperature swing should be rejected."""
        response = client.post(
            "/api/simulate",
            json={"material": "Silicon", "environment": "Mars Transit", "delta_t": -5},
        )
        assert response.status_code == 400


class TestAdvise:
    """Agent endpoint. Author: A Taylor."""

    def test_advise_returns_agent_result(self, client, monkeypatch):
        """A successful run should return the answer and the tool trace."""
        agent = FakeAgent()
        monkeypatch.setattr(api, "get_agent_provider", lambda: "local")
        monkeypatch.setattr(api, "get_agent", lambda: agent)

        response = client.post(
            "/api/advise", json={**SCENARIO, "additional_context": "Tight power budget"}
        )
        assert response.status_code == 200
        data = response.json()
        assert data["answer"] == "Recommended strategy: Hybrid."
        assert data["tool_calls"][0]["name"] == "simulate_thermal_drift"
        assert "Instrument: Spectrometer" in agent.last_query
        assert "Additional Context: Tight power budget" in agent.last_query

    def test_scenario_values_reach_the_agent(self, client, monkeypatch):
        """Given scenario values should be stated in the agent's query."""
        agent = FakeAgent()
        monkeypatch.setattr(api, "get_agent_provider", lambda: "local")
        monkeypatch.setattr(api, "get_agent", lambda: agent)

        response = client.post("/api/advise", json={
            **SCENARIO,
            "set_point_k": 138,
            "excursion_high_k": 284.5,
            "total_dose_krad": 200,
            "wavelength_stability_required": 5.7e-6,
        })
        assert response.status_code == 200
        assert "Chip set point: 138 K" in agent.last_query
        assert "Warmest uncontrolled temperature: 284.5 K" in agent.last_query
        assert "Total ionizing dose: 200 krad(Si)" in agent.last_query
        assert "Required fractional wavelength stability: 5.7e-06" in agent.last_query
        assert "Coldest uncontrolled temperature" not in agent.last_query

    def test_scenario_values_are_optional(self, client, monkeypatch):
        """Without scenario values the query should hold the four categories only."""
        agent = FakeAgent()
        monkeypatch.setattr(api, "get_agent_provider", lambda: "local")
        monkeypatch.setattr(api, "get_agent", lambda: agent)

        assert client.post("/api/advise", json=SCENARIO).status_code == 200
        assert "set point" not in agent.last_query.lower()
        assert "dose" not in agent.last_query.lower()

    @pytest.mark.parametrize("values", [
        {"set_point_k": -5},
        {"set_point_k": 0},
        {"total_dose_krad": -1},
        {"wavelength_stability_required": 0},
        {"wavelength_stability_required": 2},
        {"excursion_low_k": 300, "excursion_high_k": 100},
        {"set_point_k": 50, "excursion_low_k": 90},
        {"set_point_k": 350, "excursion_high_k": 300},
        {"set_point_k": "cold"},
    ])
    def test_impossible_scenario_values_are_rejected(self, client, monkeypatch, values):
        """Values that cannot describe a chip should fail validation."""
        monkeypatch.setattr(api, "get_agent_provider", lambda: "local")
        monkeypatch.setattr(api, "get_agent", lambda: FakeAgent())
        response = client.post("/api/advise", json={**SCENARIO, **values})
        assert response.status_code == 422

    def test_blank_context_is_omitted_from_query(self, client, monkeypatch):
        """Whitespace-only context should not add a context line."""
        agent = FakeAgent()
        monkeypatch.setattr(api, "get_agent_provider", lambda: "local")
        monkeypatch.setattr(api, "get_agent", lambda: agent)

        client.post("/api/advise", json={**SCENARIO, "additional_context": "   "})
        assert "Additional Context" not in agent.last_query

    def test_bedrock_without_credentials_is_unavailable(
        self, client, no_aws, monkeypatch
    ):
        """Bedrock with no credentials should return 503 without building an agent."""
        monkeypatch.setattr(api, "get_agent_provider", lambda: "bedrock")

        def fail():
            raise AssertionError("agent must not be built without credentials")

        monkeypatch.setattr(api, "get_agent", fail)
        response = client.post("/api/advise", json=SCENARIO)
        assert response.status_code == 503
        assert "AWS credentials not configured" in response.json()["detail"]

    def test_agent_failure_is_a_bad_gateway(self, client, monkeypatch):
        """A failing model backend should surface as 502 with the reason."""
        monkeypatch.setattr(api, "get_agent_provider", lambda: "local")
        monkeypatch.setattr(api, "get_agent", lambda: FailingAgent())

        response = client.post("/api/advise", json=SCENARIO)
        assert response.status_code == 502
        assert "backend unreachable" in response.json()["detail"]

    def test_missing_field_is_rejected(self, client):
        """A scenario missing a required field should fail validation."""
        response = client.post("/api/advise", json={"instrument": "Spectrometer"})
        assert response.status_code == 422


CLOUD_VARS = {
    "AGENTCORE_RUNTIME_ARN": "arn:aws:bedrock-agentcore:us-east-1:111122223333:runtime/thermal-abc",
    "AGENTCORE_MEMORY_ID": "ThermalAdvisorMemory-abc123",
    "AGENTCORE_REGION": "us-east-1",
}
CHAT = {
    "user_id": "user-12345678",
    "session_id": "3f2c9a4e-7b1d-4c8a-9e5f-0a1b2c3d4e5f",
    "message": "Silicon on Mars?",
}


class FakeAgentCoreClient:
    """Stand-in for the bedrock-agentcore data-plane client."""

    def __init__(self, result=None, events=None, fail=False):
        self.result = result or {"answer": "Active.", "tool_calls": [], "memories_used": 2}
        self.events = events or []
        self.fail = fail
        self.invocation = None

    def invoke_agent_runtime(self, **kwargs):
        if self.fail:
            raise RuntimeError("runtime not ready")
        self.invocation = kwargs
        return {"response": io.BytesIO(json.dumps(self.result).encode("utf-8"))}

    def list_events(self, **kwargs):
        return {"events": self.events}


@pytest.fixture
def cloud_off(monkeypatch):
    """Make sure the cloud advisor is switched off."""
    for name in CLOUD_VARS:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def cloud_on(monkeypatch):
    """Switch the cloud advisor on and return the fake AgentCore client."""
    for name, value in CLOUD_VARS.items():
        monkeypatch.setenv(name, value)
    fake = FakeAgentCoreClient()
    monkeypatch.setattr(api, "get_agentcore_client", lambda region: fake)
    return fake


class TestCloudAdvisorSwitch:
    """The cloud advisor is off until all three variables are set. Author: A Taylor."""

    def test_off_by_default(self, client, cloud_off):
        assert client.get("/api/meta").json()["cloud_advisor_enabled"] is False
        response = client.post("/api/chat", json=CHAT)
        assert response.status_code == 404
        assert "AGENTCORE_RUNTIME_ARN" in response.json()["detail"]

    def test_history_is_also_off(self, client, cloud_off):
        response = client.get("/api/chat/history", params={
            "user_id": CHAT["user_id"], "session_id": CHAT["session_id"],
        })
        assert response.status_code == 404

    @pytest.mark.parametrize("missing", list(CLOUD_VARS))
    def test_two_of_three_is_still_off(self, client, monkeypatch, missing):
        for name, value in CLOUD_VARS.items():
            monkeypatch.setenv(name, value)
        monkeypatch.delenv(missing)
        assert client.get("/api/meta").json()["cloud_advisor_enabled"] is False

    def test_on_when_all_three_are_set(self, client, cloud_on):
        assert client.get("/api/meta").json()["cloud_advisor_enabled"] is True


class TestChat:
    """Chat endpoint. Author: A Taylor."""

    def test_message_is_sent_to_the_runtime(self, client, cloud_on):
        response = client.post("/api/chat", json=CHAT)
        assert response.status_code == 200
        assert response.json() == {"answer": "Active.", "tool_calls": [], "memories_used": 2}

        sent = cloud_on.invocation
        assert sent["agentRuntimeArn"] == CLOUD_VARS["AGENTCORE_RUNTIME_ARN"]
        assert sent["runtimeSessionId"] == CHAT["session_id"]
        assert json.loads(sent["payload"]) == {
            "prompt": CHAT["message"],
            "user_id": CHAT["user_id"],
            "session_id": CHAT["session_id"],
        }

    def test_runtime_failure_is_a_bad_gateway(self, client, cloud_on):
        cloud_on.fail = True
        response = client.post("/api/chat", json=CHAT)
        assert response.status_code == 502
        assert "runtime not ready" in response.json()["detail"]

    def test_agent_reported_error_is_surfaced(self, client, cloud_on):
        cloud_on.result = {"error": "prompt is required."}
        response = client.post("/api/chat", json=CHAT)
        assert response.status_code == 502
        assert response.json()["detail"] == "prompt is required."

    @pytest.mark.parametrize(
        "change",
        [
            {"user_id": "../other-user"},
            {"user_id": "short"},
            {"session_id": "too-short"},
            {"message": ""},
            {"message": "x" * 4001},
        ],
    )
    def test_invalid_requests_never_reach_the_runtime(self, client, cloud_on, change):
        response = client.post("/api/chat", json={**CHAT, **change})
        assert response.status_code == 422
        assert cloud_on.invocation is None


class TestChatHistory:
    """Conversation restore endpoint. Author: A Taylor."""

    def test_history_returns_stored_messages(self, client, cloud_on):
        cloud_on.events = [{
            "payload": [
                {"conversational": {"role": "USER", "content": {"text": "Silicon on Mars?"}}},
                {"conversational": {"role": "ASSISTANT", "content": {"text": "Active."}}},
            ],
        }]
        response = client.get("/api/chat/history", params={
            "user_id": CHAT["user_id"], "session_id": CHAT["session_id"],
        })
        assert response.status_code == 200
        assert response.json()["messages"] == [
            {"role": "user", "text": "Silicon on Mars?"},
            {"role": "assistant", "text": "Active."},
        ]

    def test_history_rejects_ids_with_path_characters(self, client, cloud_on):
        response = client.get("/api/chat/history", params={
            "user_id": "users/someone-else", "session_id": CHAT["session_id"],
        })
        assert response.status_code == 422
