"""Tests for scorer implementations."""

from __future__ import annotations

import pytest

from llm_bench.benchmarks.protocol import TestCase
from llm_bench.scorers.registry import get_scorer, list_scorers
from llm_bench.scorers.tool_call import ToolCallScorer
from llm_bench.types import (
    BenchmarkCategory,
    ChatMessage,
    GenerationResult,
    SampleResult,
    ToolCall,
)


def _make_case(expected_calls: list[dict]) -> TestCase:
    """Helper: build a TestCase with expected tool_calls."""
    return TestCase(
        id="test",
        category=BenchmarkCategory.TOOL_CALLING,
        description="test case",
        messages=[{"role": "user", "content": "test"}],
        expected={"tool_calls": expected_calls},
        scorer="tool_call",
    )


def _make_result(
    tool_calls: list[ToolCall] | None = None,
    content: str | None = None,
    error: str | None = None,
) -> SampleResult:
    """Helper: build a SampleResult with the given tool calls."""
    msg = ChatMessage(role="assistant", content=content, tool_calls=tool_calls)
    gen = GenerationResult(message=msg, prompt_tokens=10, completion_tokens=5, latency_ms=50.0)
    return SampleResult(
        case_id="test",
        passed=False,
        turns=[gen],
        error=error,
    )


@pytest.mark.unit
class TestToolCallScorer:
    def test_correct_function_and_args(self) -> None:
        case = _make_case([{"function_name": "get_weather", "arguments": {"location": "NYC"}}])
        result = _make_result(
            [ToolCall(id="1", function_name="get_weather", arguments={"location": "NYC"})]
        )

        scorer = ToolCallScorer()
        score = scorer.score(case, result)

        assert score.score == 1.0
        assert score.passed is True

    def test_correct_function_wrong_args(self) -> None:
        case = _make_case([{"function_name": "get_weather", "arguments": {"location": "NYC"}}])
        result = _make_result(
            [ToolCall(id="1", function_name="get_weather", arguments={"location": "LA"})]
        )

        scorer = ToolCallScorer()
        score = scorer.score(case, result)

        assert score.score == 0.5
        assert score.passed is False

    def test_wrong_function(self) -> None:
        case = _make_case([{"function_name": "get_weather", "arguments": {"location": "NYC"}}])
        result = _make_result(
            [ToolCall(id="1", function_name="search_web", arguments={"q": "weather NYC"})]
        )

        scorer = ToolCallScorer()
        score = scorer.score(case, result)

        assert score.score == 0.0
        assert score.passed is False

    def test_no_tool_calls_when_expected(self) -> None:
        case = _make_case([{"function_name": "get_weather", "arguments": {}}])
        result = _make_result(tool_calls=None, content="The weather is nice")

        scorer = ToolCallScorer()
        score = scorer.score(case, result)

        assert score.score == 0.0
        assert score.passed is False

    def test_no_tool_calls_expected_none(self) -> None:
        """When expected is empty list, model should NOT call any tool."""
        case = _make_case([])
        # Model correctly doesn't call a tool
        result = _make_result(tool_calls=None, content="4")

        scorer = ToolCallScorer()
        score = scorer.score(case, result)

        # Empty expected + empty actual = match (both have count 0)
        assert score.passed is True

    def test_unexpected_tool_call(self) -> None:
        """Model calls a tool when none expected."""
        case = _make_case([])
        result = _make_result(
            [ToolCall(id="1", function_name="calculator", arguments={"expr": "2+2"})]
        )

        scorer = ToolCallScorer()
        score = scorer.score(case, result)

        assert score.score == 0.0
        assert score.passed is False

    def test_case_insensitive_string_args(self) -> None:
        case = _make_case(
            [{"function_name": "get_weather", "arguments": {"location": "san francisco"}}]
        )
        result = _make_result(
            [ToolCall(id="1", function_name="get_weather", arguments={"location": "San Francisco"})]
        )

        scorer = ToolCallScorer()
        score = scorer.score(case, result)

        assert score.score == 1.0
        assert score.passed is True

    def test_extra_actual_args_ignored(self) -> None:
        """Extra arguments in actual (not in expected) should be ignored."""
        case = _make_case([{"function_name": "get_weather", "arguments": {"location": "NYC"}}])
        result = _make_result(
            [
                ToolCall(
                    id="1",
                    function_name="get_weather",
                    arguments={"location": "NYC", "unit": "celsius"},
                )
            ]
        )

        scorer = ToolCallScorer()
        score = scorer.score(case, result)

        assert score.score == 1.0
        assert score.passed is True

    def test_error_result(self) -> None:
        case = _make_case([{"function_name": "get_weather", "arguments": {}}])
        result = SampleResult(case_id="test", passed=False, error="timeout")

        scorer = ToolCallScorer()
        score = scorer.score(case, result)

        assert score.score == 0.0
        assert score.passed is False


@pytest.mark.unit
class TestScorerRegistry:
    def test_get_tool_call_scorer(self) -> None:
        scorer = get_scorer("tool_call")
        assert scorer.name == "tool_call"

    def test_list_scorers(self) -> None:
        names = list_scorers()
        assert "tool_call" in names

    def test_unknown_scorer_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown scorer"):
            get_scorer("nonexistent")
