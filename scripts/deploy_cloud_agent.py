"""
Deploy the cloud advisor to Amazon Bedrock AgentCore.

Creates (or reuses) the AgentCore Memory that holds per-user memory, then
creates (or updates) the AgentCore Runtime from a container image you have
already pushed to Amazon ECR. When both are ready it prints the three
environment variables that switch the Advisor Chat on in the web app.

Usage::

    python scripts/deploy_cloud_agent.py \\
        --image-uri 111122223333.dkr.ecr.us-east-1.amazonaws.com/thermal-advisor:latest \\
        --role-arn arn:aws:iam::111122223333:role/ThermalAdvisorRuntimeRole \\
        --region us-east-1

Author: A Taylor
"""

import argparse
import sys
import time

DEFAULT_RUNTIME_NAME = "thermal_advisor"
DEFAULT_MEMORY_NAME = "ThermalAdvisorMemory"
DEFAULT_MODEL_ID = "us.amazon.ergo-1.0"

# Raw conversation events are kept this many days. Notes extracted into
# long-term memory are kept until deleted.
EVENT_EXPIRY_DAYS = 90

# One namespace per user, so a search can only ever see that user's notes.
# src/memory.py reads from the same "/users/{actorId}/" prefix.
MEMORY_STRATEGIES = [
    {
        "userPreferenceMemoryStrategy": {
            "name": "UserPreferences",
            "description": "How each user likes thermal trade-offs handled.",
            "namespaceTemplates": ["/users/{actorId}/preferences/"],
        }
    },
    {
        "semanticMemoryStrategy": {
            "name": "MissionFacts",
            "description": "Facts about each user's instruments and missions.",
            "namespaceTemplates": ["/users/{actorId}/facts/"],
        }
    },
]

POLL_SECONDS = 10
TIMEOUT_SECONDS = 900


def _wait_for(describe, ready, failed, label, sleep=time.sleep):
    """Poll ``describe`` until it reports a ready status.

    Args:
        describe: Callable returning the resource's current status string.
        ready: Status that means the resource is usable.
        failed: Statuses that mean it will never become usable.
        label: Resource description for messages.
        sleep: Sleep function (replaced in tests).

    Raises:
        RuntimeError: If the resource fails or does not become ready in time.
    """
    waited = 0
    while True:
        status = describe()
        if status == ready:
            return
        if status in failed:
            raise RuntimeError(f"{label} entered status {status}.")
        if waited >= TIMEOUT_SECONDS:
            raise RuntimeError(f"{label} was still {status} after {TIMEOUT_SECONDS}s.")
        print(f"  {label}: {status}…")
        sleep(POLL_SECONDS)
        waited += POLL_SECONDS


def ensure_memory(control, name=DEFAULT_MEMORY_NAME, memory_id=None, sleep=time.sleep):
    """Return the id of the advisor's memory, creating it when needed.

    Args:
        control: A ``bedrock-agentcore-control`` client.
        name: Name for a new memory. AgentCore ids start with the name, which
            is how an earlier deployment's memory is found again.
        memory_id: Use this existing memory instead of looking one up.
        sleep: Sleep function (replaced in tests).

    Returns:
        The memory id.
    """
    if not memory_id:
        token = None
        while True:
            page = control.list_memories(**({"nextToken": token} if token else {}))
            for memory in page.get("memories", []):
                if memory["id"].startswith(f"{name}-"):
                    memory_id = memory["id"]
            token = page.get("nextToken")
            if memory_id or not token:
                break

    if memory_id:
        print(f"Using memory {memory_id}")
    else:
        print(f"Creating memory {name}")
        created = control.create_memory(
            name=name,
            description="Per-user memory for the Deep-Space Photonics Thermal Advisor.",
            eventExpiryDuration=EVENT_EXPIRY_DAYS,
            memoryStrategies=MEMORY_STRATEGIES,
        )
        memory_id = created["memory"]["id"]

    _wait_for(
        lambda: control.get_memory(memoryId=memory_id)["memory"]["status"],
        ready="ACTIVE",
        failed={"FAILED", "DELETING"},
        label=f"Memory {memory_id}",
        sleep=sleep,
    )
    return memory_id


def deploy_runtime(control, name, image_uri, role_arn, environment, sleep=time.sleep):
    """Create the runtime, or update it in place if it already exists.

    Args:
        control: A ``bedrock-agentcore-control`` client.
        name: Runtime name.
        image_uri: ECR URI of the image built from ``Dockerfile.agentcore``.
        role_arn: Execution role the runtime assumes.
        environment: Environment variables for the container.
        sleep: Sleep function (replaced in tests).

    Returns:
        The runtime ARN.
    """
    settings = {
        "agentRuntimeArtifact": {"containerConfiguration": {"containerUri": image_uri}},
        "roleArn": role_arn,
        "networkConfiguration": {"networkMode": "PUBLIC"},
        "protocolConfiguration": {"serverProtocol": "HTTP"},
        "environmentVariables": environment,
    }

    existing = None
    token = None
    while existing is None:
        page = control.list_agent_runtimes(**({"nextToken": token} if token else {}))
        for runtime in page.get("agentRuntimes", []):
            if runtime["agentRuntimeName"] == name:
                existing = runtime
        token = page.get("nextToken")
        if not token:
            break

    if existing:
        print(f"Updating runtime {name}")
        result = control.update_agent_runtime(
            agentRuntimeId=existing["agentRuntimeId"], **settings
        )
    else:
        print(f"Creating runtime {name}")
        result = control.create_agent_runtime(agentRuntimeName=name, **settings)

    runtime_id = result["agentRuntimeId"]
    _wait_for(
        lambda: control.get_agent_runtime(agentRuntimeId=runtime_id)["status"],
        ready="READY",
        failed={"CREATE_FAILED", "UPDATE_FAILED", "DELETING", "DELETE_FAILED"},
        label=f"Runtime {name}",
        sleep=sleep,
    )
    return result["agentRuntimeArn"]


def main(argv=None):
    """Parse arguments, deploy, and print the settings for the web app."""
    parser = argparse.ArgumentParser(
        description="Deploy the cloud advisor to Amazon Bedrock AgentCore. Author: A Taylor"
    )
    parser.add_argument("--image-uri", required=True, help="ECR image URI (linux/arm64)")
    parser.add_argument("--role-arn", required=True, help="Runtime execution role ARN")
    parser.add_argument("--region", required=True, help="AWS region to deploy in")
    parser.add_argument("--name", default=DEFAULT_RUNTIME_NAME, help="Runtime name")
    parser.add_argument("--memory-id", default=None, help="Reuse this AgentCore Memory")
    parser.add_argument(
        "--model-id",
        default=DEFAULT_MODEL_ID,
        help="Ergo inference profile id (use global.amazon.ergo-1.0 outside the US)",
    )
    args = parser.parse_args(argv)

    import boto3  # imported here so --help works without AWS libraries configured

    control = boto3.client("bedrock-agentcore-control", region_name=args.region)
    memory_id = ensure_memory(control, memory_id=args.memory_id)
    runtime_arn = deploy_runtime(
        control,
        name=args.name,
        image_uri=args.image_uri,
        role_arn=args.role_arn,
        environment={"AGENTCORE_MEMORY_ID": memory_id, "ERGO_MODEL_ID": args.model_id},
    )

    print("\nDeployed. Add these three lines to the web API's .env to switch the")
    print("Advisor Chat on, then restart the API:\n")
    print(f"AGENTCORE_RUNTIME_ARN={runtime_arn}")
    print(f"AGENTCORE_MEMORY_ID={memory_id}")
    print(f"AGENTCORE_REGION={args.region}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
