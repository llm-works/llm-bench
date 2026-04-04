"""Tests for core data types."""

from __future__ import annotations

import pytest

from llm_bench.types import (
    BenchmarkCategory,
    ChatMessage,
    GenerationParams,
    GenerationResult,
    SampleResult,
    ToolCall,
    ToolDefinition,
)


@pytest.mark.unit
class TestChatMessage:
    def test_basic_user_message(self) -> None:
        msg = ChatMessage(role="user", content="Hello")
        assert msg.role == "user"
        assert msg.content == "Hello"
        assert msg.tool_calls is None

    def test_assistant_with_tool_calls(self) -> None:
        tc = ToolCall(id="call_1", function_name="get_weather", arguments={"location": "NYC"})
        msg = ChatMessage(role="assistant", tool_calls=[tc])
        assert msg.role == "assistant"
        assert len(msg.tool_calls) == 1
        assert msg.tool_calls[0].function_name == "get_weather"

    def test_tool_response(self) -> None:
        msg = ChatMessage(role="tool", content='{"temp": 72}', tool_call_id="call_1")
        assert msg.role == "tool"
        assert msg.tool_call_id == "call_1"


@pytest.mark.unit
class TestToolDefinition:
    def test_construction(self) -> None:
        td = ToolDefinition(
            name="search",
            description="Search the web",
            parameters={"type": "object", "properties": {"q": {"type": "string"}}},
        )
        assert td.name == "search"
        assert "properties" in td.parameters


@pytest.mark.unit
class TestGenerationParams:
    def test_defaults(self) -> None:
        params = GenerationParams()
        assert params.temperature == 0.0
        assert params.max_tokens == 1024
        assert params.seed == 42

    def test_custom(self) -> None:
        params = GenerationParams(temperature=0.7, max_tokens=256, seed=None)
        assert params.temperature == 0.7
        assert params.seed is None


@pytest.mark.unit
class TestGenerationResult:
    def test_basic(self) -> None:
        msg = ChatMessage(role="assistant", content="Hello")
        result = GenerationResult(
            message=msg, prompt_tokens=10, completion_tokens=5, latency_ms=100.0
        )
        assert result.latency_ms == 100.0
        assert result.ttft_ms is None


@pytest.mark.unit
class TestSampleResult:
    def test_failed(self) -> None:
        sr = SampleResult(case_id="tc_001", passed=False, error="timeout")
        assert not sr.passed
        assert sr.error == "timeout"
        assert sr.turns == []

    def test_passed(self) -> None:
        sr = SampleResult(case_id="tc_001", passed=True, total_latency_ms=50.0)
        assert sr.passed


@pytest.mark.unit
class TestBenchmarkCategory:
    def test_values(self) -> None:
        assert BenchmarkCategory.TOOL_CALLING.value == "tool_calling"
        assert BenchmarkCategory.MULTI_STEP.value == "multi_step"

    def test_from_string(self) -> None:
        cat = BenchmarkCategory("structured_output")
        assert cat == BenchmarkCategory.STRUCTURED_OUTPUT
