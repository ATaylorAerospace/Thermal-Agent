"""
Amazon Bedrock AgentCore Runtime entry point for the cloud advisor.

AgentCore starts this file inside the container built from
``Dockerfile.agentcore``. It serves the runtime contract on port 8080
(``POST /invocations`` and ``GET /ping``) and hands each invocation to the
CloudAdvisor.

Run locally (needs AWS credentials and AGENTCORE_MEMORY_ID)::

    python agentcore_app.py

Author: A Taylor
"""

from functools import lru_cache

from bedrock_agentcore import BedrockAgentCoreApp

from src.cloud_agent import build_advisor

app = BedrockAgentCoreApp()


@lru_cache(maxsize=1)
def get_advisor():
    """Build the advisor on first use, so the health check needs no AWS calls."""
    return build_advisor()


@app.entrypoint
def invoke(payload, context):
    """Answer one message of a user's conversation."""
    return get_advisor().handle(payload, session_id=context.session_id)


if __name__ == "__main__":
    app.run()
