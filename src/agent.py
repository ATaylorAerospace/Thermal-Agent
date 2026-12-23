"""
Thermal Advisor agent — Amazon Bedrock Converse API with tool use.

Replaces the previous fine-tuned-model approach. A base foundation model
reasons over the user's scenario and calls tools (physics simulator, XGBoost
classifier, and scenario data store) to ground its recommendation in
deterministic computation and retrieved prior cases — no fine-tuning required.

Author: A Taylor
"""

import logging
import os

import boto3
import yaml
from dotenv import load_dotenv

from src.datastore import ThermalDataStore
from src.strategy_classifier import StrategyClassifier
from src.tools import ToolDispatcher

load_dotenv()

logger = logging.getLogger(__name__)

DEFAULT_MODEL_ID = "anthropic.claude-3-5-sonnet-20241022-v2:0"

SYSTEM_PROMPT = (
    "You are a deep-space photonics thermal-mitigation advisor. For each query, "
    "use the available tools to ground your answer: run the physics simulator to "
    "quantify thermal risk, consult the XGBoost classifier for a strategy "
    "prediction, and search the scenario knowledge store for similar prior cases. "
    "When the user states the chip's set point, the coldest or warmest temperature "
    "it reaches uncontrolled, the total radiation dose, or the wavelength stability "
    "the instrument needs, pass those values to the classifier and to the knowledge "
    "search. "
    "Then synthesize a concise recommendation (Passive, Active, or Hybrid) with a "
    "short justification that cites the tool outputs. Do not fabricate material or "
    "environment data; rely on the tools."
)

MAX_AGENT_TURNS = 6


class ThermalAgent:
    """Tool-using Amazon Bedrock agent for thermal mitigation advice.

    Author: A Taylor
    """

    def __init__(
        self,
        dispatcher=None,
        model_id=DEFAULT_MODEL_ID,
        region="us-east-1",
        system_prompt=SYSTEM_PROMPT,
        client=None,
        max_turns=MAX_AGENT_TURNS,
        inference_config=None,
    ):
        """Initialize the agent.

        Args:
            dispatcher: A ToolDispatcher (created with defaults if None).
            model_id: Bedrock foundation model id used for reasoning.
            region: AWS region.
            system_prompt: System instructions for the agent.
            client: Optional pre-built bedrock-runtime client (for testing).
            max_turns: Default safety cap on tool-use iterations per run.
            inference_config: Optional Converse ``inferenceConfig`` (for
                example ``{"maxTokens": 8192}``), sent only when set.
        """
        self.dispatcher = dispatcher or ToolDispatcher()
        self.model_id = model_id
        self.system_prompt = system_prompt
        self.client = client or boto3.client("bedrock-runtime", region_name=region)
        self.max_turns = max_turns
        self.inference_config = inference_config

    @classmethod
    def from_config(cls, config_path="config/agent_config.yaml"):
        """Build an agent from a YAML config, loading any available artifacts.

        Loads the data store index and trained classifier from disk when they
        exist; tools backed by a missing artifact degrade gracefully.

        Args:
            config_path: Path to the agent config YAML.

        Returns:
            A configured ThermalAgent.
        """
        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f) or {}

        agent_cfg = config.get("agent", {})
        ds_cfg = config.get("datastore", {})
        clf_cfg = config.get("classifier", {})

        datastore = None
        index_path = ds_cfg.get("index_path")
        if index_path and os.path.exists(index_path):
            datastore = ThermalDataStore().load(index_path)
        else:
            logger.warning("Data store index not found — search tool will be unavailable")

        classifier = None
        clf_path = clf_cfg.get("model_path")
        if clf_path and os.path.exists(clf_path):
            classifier = StrategyClassifier()
            classifier.load(clf_path)
        else:
            logger.warning("Classifier model not found — classify tool will be unavailable")

        dispatcher = ToolDispatcher(classifier=classifier, datastore=datastore)
        max_turns = agent_cfg.get("max_turns", MAX_AGENT_TURNS)

        provider = agent_cfg.get("provider", "bedrock")
        if provider == "local":
            from src.backends import LocalToolBackend

            # Environment variables (see .env.example) override the YAML values
            # so a deployment can retarget the endpoint without editing config.
            local_cfg = config.get("local", {})
            model = os.getenv("LOCAL_MODEL_NAME") or local_cfg.get("model")
            backend = LocalToolBackend(
                model=model,
                base_url=os.getenv("LOCAL_MODEL_BASE_URL") or local_cfg.get("base_url"),
                api_key=os.getenv("LOCAL_MODEL_API_KEY")
                or local_cfg.get("api_key", "not-needed"),
            )
            return cls(
                dispatcher=dispatcher,
                model_id=model,
                client=backend,
                max_turns=max_turns,
            )

        region = (
            os.getenv("AWS_REGION")
            or os.getenv("AWS_DEFAULT_REGION")
            or agent_cfg.get("region", "us-east-1")
        )
        return cls(
            dispatcher=dispatcher,
            model_id=os.getenv("BEDROCK_AGENT_MODEL_ID")
            or agent_cfg.get("model_id", DEFAULT_MODEL_ID),
            region=region,
            max_turns=max_turns,
        )

    def run(self, query, max_turns=None, history=None, system_prompt=None):
        """Run the agent loop until a final answer is produced.

        Args:
            query: The user's thermal scenario question.
            max_turns: Safety cap on tool-use iterations. Defaults to the
                agent's configured ``max_turns``.
            history: Optional earlier turns of the same conversation, as
                Converse messages (alternating user/assistant, starting with
                user). They are sent ahead of ``query`` so the model can
                answer follow-up questions.
            system_prompt: Optional replacement for the agent's system prompt
                for this run only.

        Returns:
            Dict with 'answer' (final text) and 'tool_calls' (list of
            {name, input, result} executed during the run).
        """
        messages = [*(history or []), {"role": "user", "content": [{"text": query}]}]
        tool_calls = []
        turn_budget = self.max_turns if max_turns is None else max_turns
        request = {
            "modelId": self.model_id,
            "system": [{"text": system_prompt or self.system_prompt}],
            "toolConfig": {"tools": self.dispatcher.tool_specs},
        }
        if self.inference_config:
            request["inferenceConfig"] = self.inference_config

        for _ in range(turn_budget):
            response = self.client.converse(messages=messages, **request)
            output_message = response["output"]["message"]
            messages.append(output_message)

            if response.get("stopReason") != "tool_use":
                return {
                    "answer": self._extract_text(output_message),
                    "tool_calls": tool_calls,
                }

            tool_results = []
            for block in output_message.get("content", []):
                if "toolUse" not in block:
                    continue
                tool_use = block["toolUse"]
                result = self._run_tool(tool_use)
                tool_calls.append({
                    "name": tool_use["name"],
                    "input": tool_use["input"],
                    "result": result,
                })
                tool_results.append({
                    "toolResult": {
                        "toolUseId": tool_use["toolUseId"],
                        "content": [{"json": result}],
                    }
                })
            if not tool_results:
                return {
                    "answer": self._extract_text(output_message),
                    "tool_calls": tool_calls,
                }
            messages.append({"role": "user", "content": tool_results})

        # Turn budget exhausted — the last message is always a tool-results
        # user turn here, so walk back to the most recent assistant text.
        for message in reversed(messages):
            if message.get("role") == "assistant":
                return {"answer": self._extract_text(message), "tool_calls": tool_calls}
        return {"answer": "", "tool_calls": tool_calls}

    def _run_tool(self, tool_use):
        """Dispatch a single tool call, capturing errors as JSON.

        Args:
            tool_use: The model's toolUse block.

        Returns:
            JSON-serializable result dict.
        """
        try:
            return self.dispatcher.dispatch(tool_use["name"], tool_use["input"])
        except Exception as exc:  # noqa: BLE001 — surface tool errors back to the model
            logger.warning("Tool %s failed: %s", tool_use.get("name"), exc)
            return {"error": str(exc)}

    @staticmethod
    def _extract_text(message):
        """Concatenate text blocks from a Converse message.

        Args:
            message: A Converse API message dict.

        Returns:
            The combined, stripped text content.
        """
        if not message:
            return ""
        return "".join(
            block["text"] for block in message.get("content", []) if "text" in block
        ).strip()
