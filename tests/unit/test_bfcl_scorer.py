"""Tests for BFCL official scorer."""

from __future__ import annotations

import pytest

from llm_bench.benchmarks.bfcl.scorer_official import BFCLScorer
from llm_bench.benchmarks.protocol import TestCase
from llm_bench.scorers.registry import get_scorer
from llm_bench.types import (
    BenchmarkCategory,
    ChatMessage,
    GenerationResult,
    SampleResult,
    ToolCall,
)


def _make_case(ground_truth: list[dict]) -> TestCase:
    """Build a TestCase with BFCL ground truth."""
    return TestCase(
        id="test",
        category=BenchmarkCategory.TOOL_CALLING,
        description="test",
        messages=[{"role": "user", "content": "test"}],
        expected={"bfcl_ground_truth": ground_truth},
        scorer="bfcl",
    )


def _make_result(
    tool_calls: list[ToolCall] | None = None,
    content: str | None = None,
    error: str | None = None,
) -> SampleResult:
    """Build a SampleResult with given tool calls."""
    msg = ChatMessage(role="assistant", content=content, tool_calls=tool_calls)
    gen = GenerationResult(message=msg, prompt_tokens=10, completion_tokens=5, latency_ms=50.0)
    return SampleResult(case_id="test", passed=False, turns=[gen], error=error)


@pytest.mark.unit
class TestBFCLScorer:
    def test_exact_match_single_call(self) -> None:
        case = _make_case([{"calc": {"base": [10], "height": [5]}}])
        result = _make_result(
            [ToolCall(id="1", function_name="calc", arguments={"base": 10, "height": 5})]
        )

        score = BFCLScorer().score(case, result)
        assert score.score == 1.0
        assert score.passed is True

    def test_wrong_function_name(self) -> None:
        case = _make_case([{"calc": {"x": [1]}}])
        result = _make_result([ToolCall(id="1", function_name="other", arguments={"x": 1})])

        score = BFCLScorer().score(case, result)
        assert score.score == 0.0

    def test_wrong_argument_value(self) -> None:
        case = _make_case([{"calc": {"x": [10]}}])
        result = _make_result([ToolCall(id="1", function_name="calc", arguments={"x": 99})])

        score = BFCLScorer().score(case, result)
        assert score.score == 0.0

    def test_multi_value_acceptable(self) -> None:
        case = _make_case([{"calc": {"x": [10, 10.0]}}])
        result = _make_result([ToolCall(id="1", function_name="calc", arguments={"x": 10.0})])

        score = BFCLScorer().score(case, result)
        assert score.score == 1.0

    def test_optional_arg_absent(self) -> None:
        """Empty string in acceptable values means parameter can be omitted."""
        case = _make_case([{"calc": {"base": [10], "unit": ["meters", ""]}}])
        result = _make_result([ToolCall(id="1", function_name="calc", arguments={"base": 10})])

        score = BFCLScorer().score(case, result)
        assert score.score == 1.0

    def test_optional_arg_present_correct(self) -> None:
        case = _make_case([{"calc": {"base": [10], "unit": ["meters", ""]}}])
        result = _make_result(
            [ToolCall(id="1", function_name="calc", arguments={"base": 10, "unit": "meters"})]
        )

        score = BFCLScorer().score(case, result)
        assert score.score == 1.0

    def test_optional_arg_present_wrong(self) -> None:
        case = _make_case([{"calc": {"base": [10], "unit": ["meters", ""]}}])
        result = _make_result(
            [ToolCall(id="1", function_name="calc", arguments={"base": 10, "unit": "feet"})]
        )

        score = BFCLScorer().score(case, result)
        assert score.score == 0.0

    def test_parallel_calls_order_independent(self) -> None:
        case = _make_case(
            [
                {"play": {"artist": ["Taylor Swift"], "duration": [20]}},
                {"play": {"artist": ["Maroon 5"], "duration": [15]}},
            ]
        )
        # Actual calls in reverse order
        result = _make_result(
            [
                ToolCall(
                    id="2", function_name="play", arguments={"artist": "Maroon 5", "duration": 15}
                ),
                ToolCall(
                    id="1",
                    function_name="play",
                    arguments={"artist": "Taylor Swift", "duration": 20},
                ),
            ]
        )

        score = BFCLScorer().score(case, result)
        assert score.score == 1.0

    def test_parallel_call_count_mismatch(self) -> None:
        case = _make_case(
            [
                {"fn_a": {"x": [1]}},
                {"fn_b": {"y": [2]}},
            ]
        )
        result = _make_result([ToolCall(id="1", function_name="fn_a", arguments={"x": 1})])

        score = BFCLScorer().score(case, result)
        assert score.score == 0.0

    def test_irrelevance_no_calls_passes(self) -> None:
        case = _make_case([])
        result = _make_result(tool_calls=None, content="I can answer that directly.")

        score = BFCLScorer().score(case, result)
        assert score.score == 1.0

    def test_irrelevance_with_calls_fails(self) -> None:
        case = _make_case([])
        result = _make_result([ToolCall(id="1", function_name="bmi", arguments={"w": 70})])

        score = BFCLScorer().score(case, result)
        assert score.score == 0.0

    def test_case_insensitive_string(self) -> None:
        case = _make_case([{"fn": {"city": ["New York"]}}])
        result = _make_result(
            [ToolCall(id="1", function_name="fn", arguments={"city": "new york"})]
        )

        score = BFCLScorer().score(case, result)
        assert score.score == 1.0

    def test_bool_not_equal_to_int(self) -> None:
        case = _make_case([{"fn": {"flag": [True]}}])
        result = _make_result([ToolCall(id="1", function_name="fn", arguments={"flag": 1})])

        score = BFCLScorer().score(case, result)
        assert score.score == 0.0

    def test_error_result(self) -> None:
        case = _make_case([{"fn": {"x": [1]}}])
        result = SampleResult(case_id="test", passed=False, error="timeout")

        score = BFCLScorer().score(case, result)
        assert score.score == 0.0

    def test_extra_actual_args_ignored(self) -> None:
        case = _make_case([{"fn": {"x": [1]}}])
        result = _make_result(
            [ToolCall(id="1", function_name="fn", arguments={"x": 1, "extra": "ignored"})]
        )

        score = BFCLScorer().score(case, result)
        assert score.score == 1.0


@pytest.mark.unit
class TestBFCLScorerRegistry:
    def test_registered(self) -> None:
        scorer = get_scorer("bfcl")
        assert scorer.name == "bfcl"
