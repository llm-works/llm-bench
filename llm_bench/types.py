"""Core data types for llm-bench."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal

# ---------------------------------------------------------------------------
# Messages
# ---------------------------------------------------------------------------


@dataclass
class ToolDefinition:
    """OpenAI-compatible function/tool definition."""

    name: str
    description: str
    parameters: dict[str, Any]


@dataclass
class ToolCall:
    """A tool/function call produced by the model."""

    id: str
    function_name: str
    arguments: dict[str, Any]


@dataclass
class ChatMessage:
    """A single message in a conversation."""

    role: Literal["system", "user", "assistant", "tool"]
    content: str | None = None
    tool_calls: list[ToolCall] | None = None
    tool_call_id: str | None = None
    name: str | None = None


# ---------------------------------------------------------------------------
# Generation parameters and results
# ---------------------------------------------------------------------------


@dataclass
class GenerationParams:
    """Parameters for chat completion generation."""

    max_tokens: int = 1024
    temperature: float = 0.0
    top_p: float = 1.0
    seed: int | None = 42
    stop: list[str] | None = None


@dataclass
class GenerationResult:
    """Result from a single chat completion call."""

    message: ChatMessage
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    ttft_ms: float | None = None
    tokens_per_sec: float | None = None
    cost_usd: float | None = None
    raw_response: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


@dataclass
class ScoreResult:
    """Result from scoring a single test case."""

    score: float  # 0.0 to 1.0
    passed: bool
    details: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


# ---------------------------------------------------------------------------
# Test case results
# ---------------------------------------------------------------------------


@dataclass
class SampleResult:
    """Complete result for a single test case execution."""

    case_id: str
    passed: bool
    scores: list[ScoreResult] = field(default_factory=list)
    turns: list[GenerationResult] = field(default_factory=list)
    total_latency_ms: float = 0.0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    error: str | None = None


# ---------------------------------------------------------------------------
# Benchmark categories
# ---------------------------------------------------------------------------


class BenchmarkCategory(Enum):
    """Benchmark categories matching directory names."""

    TOOL_CALLING = "tool_calling"
    STRUCTURED_OUTPUT = "structured_output"
    MULTI_STEP = "multi_step"
    RANKING = "ranking"
    ADVERSARIAL = "adversarial"
