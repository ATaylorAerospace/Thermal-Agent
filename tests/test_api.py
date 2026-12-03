"""
Tests for the web app's HTTP API.

The agent is replaced with a fake, so the endpoints are exercised without any
AWS or model calls.

Author: A Taylor
"""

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
        assert data["material_properties"]["Silicon"]["dn_dT"] == pytest.approx(1.86e-4)
        assert data["environment_delta_t"]["Jovian System"] == 180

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
