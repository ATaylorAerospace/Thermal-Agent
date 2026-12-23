"""
HTTP API for the Thermal Advisor web app.

Exposes the physics simulator and the tool-using agent to the React + Vite
frontend in ``app/``. In development the Vite dev server proxies ``/api`` to
this server; in production this server also serves the built frontend from
``app/dist`` so a single process hosts the whole app.

Run::

    uvicorn src.api:app --port 8500

Author: A Taylor
"""

import json
import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import Annotated

import boto3
import yaml
from botocore.config import Config
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, model_validator

from src.dataset import describe_scenario
from src.memory import SESSION_ID_PATTERN, USER_ID_PATTERN, AgentCoreMemory
from src.simulator import (
    ENVIRONMENT_DELTA_T,
    MATERIAL_PROPERTIES,
    ThermalDriftSimulator,
)

load_dotenv()

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIST = PROJECT_ROOT / "app" / "dist"

# The dataset's own category values, so the classifier and the knowledge store
# see inputs they were built from.
INSTRUMENTS = [
    "Laser Altimeter (LIDAR)",
    "Hyperspectral Spectrometer",
    "Infrared Spectrometer",
    "Interferometer",
]
THERMAL_EFFECTS = [
    "temperature-induced refractive index changes causing spectral drift",
    "thermal expansion and contraction leading to waveguide misalignment",
    "thermal gradients leading to mechanical stress and potential device cracking",
    "deep-space radiation causing localized heating spots and instability",
]

# Any one of these means boto3 can resolve credentials for Bedrock.
_AWS_CREDENTIAL_VARS = (
    "AWS_ACCESS_KEY_ID",
    "AWS_PROFILE",
    "AWS_CONTAINER_CREDENTIALS_RELATIVE_URI",
    "AWS_WEB_IDENTITY_TOKEN_FILE",
)

# The cloud advisor (multi-turn chat with per-user memory) stays off until it
# has been deployed to Amazon Bedrock AgentCore and all three are set.
CLOUD_ADVISOR_ENV = (
    "AGENTCORE_RUNTIME_ARN",
    "AGENTCORE_MEMORY_ID",
    "AGENTCORE_REGION",
)
MAX_CHAT_MESSAGE_CHARS = 4000
CHAT_HISTORY_MESSAGES = 50

_SIMULATOR = ThermalDriftSimulator()

app = FastAPI(
    title="Deep-Space Photonics Thermal Advisor API",
    description="Physics simulator and tool-using agent endpoints.",
    version="1.0.0",
)


class SimulateRequest(BaseModel):
    """Inputs for a physics simulation run."""

    material: str = Field(max_length=100)
    environment: str = Field(max_length=100)
    delta_t: float | None = Field(
        default=None,
        description="Optional temperature swing override in Kelvin.",
    )


class AdviseRequest(BaseModel):
    """Scenario description sent to the agent."""

    instrument: str = Field(min_length=1, max_length=100)
    material: str = Field(min_length=1, max_length=100)
    environment: str = Field(min_length=1, max_length=100)
    thermal_effect: str = Field(min_length=1, max_length=100)
    additional_context: str = Field(default="", max_length=2000)
    # Optional scenario values. The classifier uses whichever are given.
    set_point_k: float | None = Field(
        default=None, gt=0, le=2000, description="Chip operating temperature in Kelvin."
    )
    excursion_low_k: float | None = Field(
        default=None, gt=0, le=2000,
        description="Coldest uncontrolled chip temperature in Kelvin.",
    )
    excursion_high_k: float | None = Field(
        default=None, gt=0, le=2000,
        description="Warmest uncontrolled chip temperature in Kelvin.",
    )
    total_dose_krad: float | None = Field(
        default=None, ge=0, le=1e6, description="Total ionizing dose in krad(Si)."
    )
    wavelength_stability_required: float | None = Field(
        default=None, gt=0, le=1,
        description="Fractional wavelength stability the instrument needs.",
    )

    @model_validator(mode="after")
    def _excursion_brackets_set_point(self):
        """Reject temperature limits that contradict each other."""
        low, high, set_point = self.excursion_low_k, self.excursion_high_k, self.set_point_k
        if low is not None and high is not None and low > high:
            raise ValueError(
                "The coldest uncontrolled temperature must not be above the warmest."
            )
        if set_point is not None and low is not None and set_point < low:
            raise ValueError(
                "The chip set point must not be below the coldest uncontrolled temperature."
            )
        if set_point is not None and high is not None and set_point > high:
            raise ValueError(
                "The chip set point must not be above the warmest uncontrolled temperature."
            )
        return self


class ChatRequest(BaseModel):
    """One message in a cloud advisor conversation."""

    user_id: str = Field(pattern=USER_ID_PATTERN)
    session_id: str = Field(pattern=SESSION_ID_PATTERN)
    message: str = Field(min_length=1, max_length=MAX_CHAT_MESSAGE_CHARS)


def _config_path():
    """Return the agent config path (overridable via AGENT_CONFIG_PATH)."""
    return os.getenv("AGENT_CONFIG_PATH") or str(
        PROJECT_ROOT / "config" / "agent_config.yaml"
    )


def get_agent_provider():
    """Return the configured agent provider ('bedrock' or 'local')."""
    try:
        with open(_config_path(), "r", encoding="utf-8") as f:
            config = yaml.safe_load(f) or {}
    except OSError:
        return "bedrock"
    return config.get("agent", {}).get("provider", "bedrock")


def has_aws_credentials():
    """Return True if an AWS credential source is configured in the environment."""
    return any(os.getenv(name) for name in _AWS_CREDENTIAL_VARS)


@lru_cache(maxsize=1)
def get_agent():
    """Build and cache the ThermalAgent from the project config.

    Loads the data store index and classifier from disk if present; tools
    backed by a missing artifact degrade gracefully.
    """
    from src.agent import ThermalAgent  # lazy — keeps simulator-only use light

    return ThermalAgent.from_config(_config_path())


def build_query(request):
    """Render an AdviseRequest as the agent's scenario prompt.

    Args:
        request: The validated AdviseRequest.

    Returns:
        The user query string sent to the agent.
    """
    query = (
        f"Instrument: {request.instrument}\n"
        f"Material: {request.material}\n"
        f"Environment: {request.environment}\n"
        f"Thermal Effect: {request.thermal_effect}\n"
    )
    for line in describe_scenario(request.model_dump()):
        query += line + "\n"
    context = request.additional_context.strip()
    if context:
        query += f"Additional Context: {context}\n"
    return query + "What thermal mitigation strategy should be used and why?"


def cloud_advisor_config():
    """Return the cloud advisor settings, or None while it is switched off.

    Returns:
        Dict with ``runtime_arn``, ``memory_id`` and ``region`` when all three
        environment variables are set; otherwise None.
    """
    values = [(os.getenv(name) or "").strip() for name in CLOUD_ADVISOR_ENV]
    if not all(values):
        return None
    return dict(zip(("runtime_arn", "memory_id", "region"), values))


def _require_cloud_advisor():
    """Return the cloud advisor settings or answer 404 while it is off."""
    config = cloud_advisor_config()
    if config is None:
        raise HTTPException(
            status_code=404,
            detail=(
                "The cloud advisor is not enabled. Deploy it to Amazon Bedrock "
                "AgentCore, then set " + ", ".join(CLOUD_ADVISOR_ENV) + "."
            ),
        )
    return config


@lru_cache(maxsize=4)
def get_agentcore_client(region):
    """Return a cached AgentCore data-plane client for a region."""
    # No automatic retries: an invocation stores a turn in memory, so a
    # retried request could record the same message twice.
    return boto3.client(
        "bedrock-agentcore",
        region_name=region,
        config=Config(read_timeout=300, retries={"max_attempts": 1}),
    )


def _read_runtime_response(response):
    """Decode the JSON body of an InvokeAgentRuntime response.

    Args:
        response: The boto3 response dict; ``response["response"]`` is a
            streaming body or an iterable of byte chunks.

    Returns:
        The decoded result as a dict.
    """
    body = response["response"]
    raw = body.read() if hasattr(body, "read") else b"".join(body)
    result = json.loads(raw.decode("utf-8"))
    if isinstance(result, str):  # a JSON string that itself holds JSON
        try:
            result = json.loads(result)
        except json.JSONDecodeError:
            result = {"answer": result}
    if not isinstance(result, dict):
        raise ValueError("The cloud advisor returned an unexpected response.")
    return result


@app.get("/api/meta")
def meta():
    """Return the option lists and reference data the frontend renders."""
    provider = get_agent_provider()
    return {
        "materials": _SIMULATOR.get_all_materials(),
        "environments": _SIMULATOR.get_all_environments(),
        "instruments": INSTRUMENTS,
        "thermal_effects": THERMAL_EFFECTS,
        "material_properties": MATERIAL_PROPERTIES,
        "environment_delta_t": ENVIRONMENT_DELTA_T,
        "provider": provider,
        "agent_ready": provider != "bedrock" or has_aws_credentials(),
        "cloud_advisor_enabled": cloud_advisor_config() is not None,
    }


@app.post("/api/simulate")
def simulate(request: SimulateRequest):
    """Run the deterministic physics simulator."""
    try:
        return _SIMULATOR.evaluate(
            request.material, request.environment, delta_T=request.delta_t
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/advise")
def advise(request: AdviseRequest):
    """Run the tool-using agent on a scenario and return its recommendation."""
    # AWS credentials are only required for the managed Bedrock backend;
    # the local (self-hosted fine-tuned model) provider needs none.
    if get_agent_provider() == "bedrock" and not has_aws_credentials():
        raise HTTPException(
            status_code=503,
            detail=(
                "AWS credentials not configured. Set AWS_ACCESS_KEY_ID, "
                "AWS_SECRET_ACCESS_KEY, and AWS_REGION in your .env file "
                "(see .env.example), or switch to `provider: local` in "
                "config/agent_config.yaml to use a self-hosted model."
            ),
        )

    try:
        return get_agent().run(build_query(request))
    except Exception as exc:  # noqa: BLE001 — surface backend failures to the UI
        logger.exception("Agent run failed")
        raise HTTPException(status_code=502, detail=f"Agent run failed: {exc}") from exc


@app.post("/api/chat")
def chat(request: ChatRequest):
    """Send one message to the cloud advisor running on AgentCore Runtime."""
    config = _require_cloud_advisor()
    payload = {
        "prompt": request.message,
        "user_id": request.user_id,
        "session_id": request.session_id,
    }
    try:
        response = get_agentcore_client(config["region"]).invoke_agent_runtime(
            agentRuntimeArn=config["runtime_arn"],
            runtimeSessionId=request.session_id,
            contentType="application/json",
            accept="application/json",
            payload=json.dumps(payload).encode("utf-8"),
        )
        result = _read_runtime_response(response)
    except Exception as exc:  # noqa: BLE001 — surface backend failures to the UI
        logger.exception("Cloud advisor invocation failed")
        raise HTTPException(
            status_code=502, detail=f"The cloud advisor could not be reached: {exc}"
        ) from exc

    if "error" in result:
        raise HTTPException(status_code=502, detail=str(result["error"]))
    return {
        "answer": result.get("answer", ""),
        "tool_calls": result.get("tool_calls", []),
        "memories_used": result.get("memories_used", 0),
    }


@app.get("/api/chat/history")
def chat_history(
    user_id: Annotated[str, Query(pattern=USER_ID_PATTERN)],
    session_id: Annotated[str, Query(pattern=SESSION_ID_PATTERN)],
):
    """Return the stored messages of one conversation, oldest first."""
    config = _require_cloud_advisor()
    memory = AgentCoreMemory(
        config["memory_id"], client=get_agentcore_client(config["region"])
    )
    try:
        messages = memory.recent_turns(user_id, session_id, limit=CHAT_HISTORY_MESSAGES)
    except Exception as exc:  # noqa: BLE001 — surface backend failures to the UI
        logger.exception("Could not load conversation history")
        raise HTTPException(
            status_code=502, detail=f"Could not load the conversation: {exc}"
        ) from exc
    return {"messages": messages}


# Serve the built frontend when present (production single-process mode).
# Mounted last so the /api routes above take precedence.
if FRONTEND_DIST.is_dir():
    app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="frontend")
