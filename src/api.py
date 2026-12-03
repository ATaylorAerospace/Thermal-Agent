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

import logging
import os
from functools import lru_cache
from pathlib import Path

import yaml
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.simulator import (
    ENVIRONMENT_DELTA_T,
    MATERIAL_PROPERTIES,
    ThermalDriftSimulator,
)

load_dotenv()

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIST = PROJECT_ROOT / "app" / "dist"

INSTRUMENTS = [
    "Spectrometer",
    "Laser Communication Terminal",
    "Waveguide Sensor Array",
    "Photonic Signal Processor",
]
THERMAL_EFFECTS = [
    "Spectral Drift",
    "Waveguide Misalignment",
    "Mechanical Cracking",
    "Coupling Loss",
]

# Any one of these means boto3 can resolve credentials for Bedrock.
_AWS_CREDENTIAL_VARS = (
    "AWS_ACCESS_KEY_ID",
    "AWS_PROFILE",
    "AWS_CONTAINER_CREDENTIALS_RELATIVE_URI",
    "AWS_WEB_IDENTITY_TOKEN_FILE",
)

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
    context = request.additional_context.strip()
    if context:
        query += f"Additional Context: {context}\n"
    return query + "What thermal mitigation strategy should be used and why?"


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


# Serve the built frontend when present (production single-process mode).
# Mounted last so the /api routes above take precedence.
if FRONTEND_DIST.is_dir():
    app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="frontend")
