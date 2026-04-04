"""OpenAI SDK-based runtime for chat completions with tool support."""

from __future__ import annotations

import json
import time
from typing import Any

import openai

from ..types import (
    ChatMessage,
    GenerationParams,
    GenerationResult,
    ToolCall,
    ToolDefinition,
)


class OpenAIRuntime:
    """Runtime using OpenAI SDK — works with any OpenAI-compatible endpoint (vLLM, etc.)."""

    def __init__(
        self,
        base_url: str = "http://localhost:8000/v1",
        model_id: str | None = None,
        name: str | None = None,
        api_key: str = "not-needed",
        timeout: float = 120.0,
    ) -> None:
        self._base_url = base_url
        self._explicit_model_id = model_id
        self._explicit_name = name
        self._detected_model_id: str | None = None
        self._client = openai.AsyncOpenAI(
            base_url=base_url,
            api_key=api_key,
            timeout=timeout,
        )

    def detect_model(self) -> str:
        """Query /v1/models to discover the served model ID."""
        sync_client = openai.OpenAI(
            base_url=self._base_url,
            api_key=str(self._client.api_key),
            timeout=10.0,
        )
        models = sync_client.models.list()
        if not models.data:
            raise RuntimeError(f"No models found at {self._base_url}")
        self._detected_model_id = models.data[0].id
        return self._detected_model_id

    @property
    def name(self) -> str:
        return self._explicit_name or self.model_id

    @property
    def model_id(self) -> str:
        if self._explicit_model_id:
            return self._explicit_model_id
        if self._detected_model_id:
            return self._detected_model_id
        return self.detect_model()

    async def generate(
        self,
        messages: list[ChatMessage],
        params: GenerationParams,
        tools: list[ToolDefinition] | None = None,
    ) -> GenerationResult:
        """Run chat completion via OpenAI SDK."""
        request = self._build_request(messages, params, tools)

        t0 = time.perf_counter()
        response = await self._client.chat.completions.create(**request)
        latency_ms = (time.perf_counter() - t0) * 1000

        return self._parse_response(response, latency_ms)

    def is_available(self) -> bool:
        """Check endpoint by listing models (sync, best-effort)."""
        try:
            self.detect_model()
            return True
        except Exception:
            return False

    def _build_request(
        self,
        messages: list[ChatMessage],
        params: GenerationParams,
        tools: list[ToolDefinition] | None,
    ) -> dict[str, Any]:
        """Build the chat completion request payload."""
        request: dict[str, Any] = {
            "model": self.model_id,
            "messages": [_message_to_dict(m) for m in messages],
            "max_tokens": params.max_tokens,
            "temperature": params.temperature,
            "top_p": params.top_p,
        }
        if params.seed is not None:
            request["seed"] = params.seed
        if params.stop:
            request["stop"] = params.stop
        if tools:
            request["tools"] = [_tool_to_dict(t) for t in tools]
        return request

    def _parse_response(
        self,
        response: Any,
        latency_ms: float,
    ) -> GenerationResult:
        """Parse the SDK response into a GenerationResult."""
        choice = response.choices[0]
        msg = choice.message
        usage = response.usage

        tool_calls = _parse_tool_calls(msg.tool_calls) if msg.tool_calls else None
        completion_tokens = usage.completion_tokens if usage else 0
        tokens_per_sec = completion_tokens / (latency_ms / 1000) if latency_ms > 0 else None

        return GenerationResult(
            message=ChatMessage(
                role="assistant",
                content=msg.content,
                tool_calls=tool_calls,
            ),
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=completion_tokens,
            latency_ms=latency_ms,
            tokens_per_sec=tokens_per_sec,
        )


# ---------------------------------------------------------------------------
# Conversion helpers
# ---------------------------------------------------------------------------


def _message_to_dict(msg: ChatMessage) -> dict[str, Any]:
    """Convert ChatMessage to OpenAI API dict format."""
    d: dict[str, Any] = {"role": msg.role}
    if msg.content is not None:
        d["content"] = msg.content
    if msg.tool_calls:
        d["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {
                    "name": tc.function_name,
                    "arguments": json.dumps(tc.arguments),
                },
            }
            for tc in msg.tool_calls
        ]
    if msg.tool_call_id is not None:
        d["tool_call_id"] = msg.tool_call_id
    if msg.name is not None:
        d["name"] = msg.name
    return d


def _tool_to_dict(tool: ToolDefinition) -> dict[str, Any]:
    """Convert ToolDefinition to OpenAI API dict format."""
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.parameters,
        },
    }


def _parse_tool_calls(
    raw_calls: list[Any],
) -> list[ToolCall]:
    """Parse OpenAI SDK tool call objects into ToolCall dataclasses."""
    result = []
    for tc in raw_calls:
        try:
            parsed = json.loads(tc.function.arguments)
            args = parsed if isinstance(parsed, dict) else {"_raw": parsed}
        except (json.JSONDecodeError, TypeError):
            args = {"_raw": tc.function.arguments}
        result.append(
            ToolCall(
                id=tc.id,
                function_name=tc.function.name,
                arguments=args,
            )
        )
    return result
