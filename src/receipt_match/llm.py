"""Language-model interface.

* `BedrockClient`  - real calls to Amazon Bedrock Converse through boto3, text or text plus one image.
* `ScriptedClient` - deterministic stand-in for unit tests and offline CI. It answers from a
  caller-supplied function and never calls a model. Nothing it produces is reported as a result.

Both return token counts and latency so callers can compute cost the same way.
"""

from __future__ import annotations

import os
import random
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

DEFAULT_MODEL_ID = "us.anthropic.claude-haiku-5-5"

# USD per million tokens, Bedrock on-demand, us-west-2, "Standard" (non-global) tier.
# Source: AWS Price List API, service AmazonBedrockFoundationModels, read 2026-12-11.
PRICES_PER_MTOK: dict[str, tuple[float, float]] = {
    "us.anthropic.claude-haiku-5-5": (0.11, 0.55),
    "us.anthropic.claude-sonnet-5-5": (2.20, 11.00),
}
PRICE_SOURCE = "AWS Price List API (AmazonBedrockFoundationModels, us-west-2, Standard tier), read 2026-12-11"


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    pin, pout = PRICES_PER_MTOK.get(model, (0.0, 0.0))
    return input_tokens / 1e6 * pin + output_tokens / 1e6 * pout


@dataclass
class LLMResponse:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    model: str = ""
    simulated: bool = False

    @property
    def cost_usd(self) -> float:
        return cost_usd(self.model, self.input_tokens, self.output_tokens)


class LLMError(RuntimeError):
    pass


class LLMClient(Protocol):
    name: str
    simulated: bool

    def complete(
        self, system: str, prompt: str, image_jpeg: bytes | None = None, max_tokens: int = 400
    ) -> LLMResponse: ...


class BedrockClient:
    """Bedrock Converse wrapper. Credentials come from the standard AWS environment
    (AWS_PROFILE, AWS_REGION); nothing is hard-coded. Retries throttling with backoff."""

    simulated = False
    _RETRYABLE = {
        "ThrottlingException",
        "TooManyRequestsException",
        "ServiceUnavailableException",
        "ModelTimeoutException",
        "InternalServerException",
        "ModelNotReadyException",
    }

    def __init__(self, model_id: str | None = None, region: str | None = None, max_attempts: int = 8) -> None:
        import boto3
        from botocore.config import Config

        self.model_id = model_id or os.getenv("BEDROCK_MODEL_ID", DEFAULT_MODEL_ID)
        self.name = self.model_id
        self.max_attempts = max_attempts
        self._lock = threading.Lock()
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.throttles = 0
        self._client = boto3.client(
            "bedrock-runtime",
            region_name=region or os.getenv("AWS_REGION", "us-west-2"),
            config=Config(
                retries={"max_attempts": 1, "mode": "standard"},
                read_timeout=90,
                connect_timeout=15,
                max_pool_connections=16,
            ),
        )

    def _inference_config(self, max_tokens: int) -> dict:
        # Claude 5.5 models on Bedrock reject `temperature` ("deprecated for this model"), so they
        # run at the service default and repeated calls can differ. Older models get temperature 0.
        if "-5-5" in self.model_id:
            return {"maxTokens": max_tokens}
        return {"maxTokens": max_tokens, "temperature": 0.0}

    def complete(
        self, system: str, prompt: str, image_jpeg: bytes | None = None, max_tokens: int = 400
    ) -> LLMResponse:
        from botocore.exceptions import BotoCoreError, ClientError

        content: list[dict] = []
        if image_jpeg is not None:
            content.append({"image": {"format": "jpeg", "source": {"bytes": image_jpeg}}})
        content.append({"text": prompt})
        last: Exception | None = None
        for attempt in range(self.max_attempts):
            t0 = time.perf_counter()
            try:
                resp = self._client.converse(
                    modelId=self.model_id,
                    system=[{"text": system}],
                    messages=[{"role": "user", "content": content}],
                    inferenceConfig=self._inference_config(max_tokens),
                )
            except ClientError as exc:
                last = exc
                code = exc.response.get("Error", {}).get("Code", "")
                if code not in self._RETRYABLE:
                    raise LLMError(f"{code}: {exc}") from exc
                with self._lock:
                    self.throttles += 1
                time.sleep(min(20.0, 0.8 * 2**attempt) + random.random() * 0.5)
                continue
            except BotoCoreError as exc:
                last = exc
                time.sleep(min(20.0, 0.8 * 2**attempt))
                continue
            latency = (time.perf_counter() - t0) * 1000.0
            usage = resp.get("usage", {})
            text = "\n".join(b["text"] for b in resp["output"]["message"]["content"] if "text" in b).strip()
            r = LLMResponse(
                text=text,
                input_tokens=int(usage.get("inputTokens", 0)),
                output_tokens=int(usage.get("outputTokens", 0)),
                latency_ms=latency,
                model=self.model_id,
            )
            with self._lock:
                self.calls += 1
                self.input_tokens += r.input_tokens
                self.output_tokens += r.output_tokens
            return r
        raise LLMError(f"Bedrock call failed after {self.max_attempts} attempts: {last}")


class ScriptedClient:
    """Test double. `responder(system, prompt, has_image)` returns the reply text."""

    simulated = True

    def __init__(self, responder: Callable[[str, str, bool], str], name: str = "scripted") -> None:
        self.responder = responder
        self.name = name
        self.calls = 0

    def complete(
        self, system: str, prompt: str, image_jpeg: bytes | None = None, max_tokens: int = 400
    ) -> LLMResponse:
        self.calls += 1
        text = self.responder(system, prompt, image_jpeg is not None)
        return LLMResponse(
            text=text,
            input_tokens=len(prompt) // 4,
            output_tokens=len(text) // 4,
            latency_ms=0.0,
            model=self.name,
            simulated=True,
        )
