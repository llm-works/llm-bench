"""Tests for BFCL custom (partial credit) scorer."""

from __future__ import annotations

import pytest

from llm_bench.benchmarks.bfcl.scorer_custom import BFCLCustomScorer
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
        scorer="bfcl_custom",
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
class TestBFCLCustomScorer:
    def test_exact_match_scores_1(self) -> None:
        case = _make_case([{"calc": {"base": [10], "height": [5]}}])
        result = _make_result(
            [ToolCall(id="1", function_name="calc", arguments={"base": 10, "height": 5})]
        )
        score = BFCLCustomScorer().score(case, result)
        assert score.score == 1.0

    def test_wrong_function_scores_0(self) -> None:
        case = _make_case([{"calc": {"x": [1]}}])
        result = _make_result([ToolCall(id="1", function_name="other", arguments={"x": 1})])
        score = BFCLCustomScorer().score(case, result)
        assert score.score == 0.0

    def test_right_function_wrong_args_partial_credit(self) -> None:
        case = _make_case([{"calc": {"x": [10], "y": [20]}}])
        result = _make_result(
            [ToolCall(id="1", function_name="calc", arguments={"x": 10, "y": 99})]
        )
        score = BFCLCustomScorer().score(case, result)
        # Right function (0.5 base) + 1/2 args correct (0.25) = 0.75
        assert score.score == 0.75

    def test_right_function_missing_optional_high_score(self) -> None:
        case = _make_case([{"calc": {"base": [10], "unit": ["meters", ""]}}])
        result = _make_result([ToolCall(id="1", function_name="calc", arguments={"base": 10})])
        score = BFCLCustomScorer().score(case, result)
        # Both args satisfied (base correct, unit optional+missing) = 1.0
        assert score.score == 1.0

    def test_irrelevance_no_calls_passes(self) -> None:
        case = _make_case([])
        result = _make_result(tool_calls=None, content="I can answer directly.")
        score = BFCLCustomScorer().score(case, result)
        assert score.score == 1.0

    def test_irrelevance_with_calls_fails(self) -> None:
        case = _make_case([])
        result = _make_result([ToolCall(id="1", function_name="bmi", arguments={"w": 70})])
        score = BFCLCustomScorer().score(case, result)
        assert score.score == 0.0

    def test_parallel_calls_averaged(self) -> None:
        case = _make_case(
            [
                {"fn_a": {"x": [1]}},
                {"fn_b": {"y": [2]}},
            ]
        )
        # fn_a correct, fn_b wrong function
        result = _make_result(
            [
                ToolCall(id="1", function_name="fn_a", arguments={"x": 1}),
                ToolCall(id="2", function_name="fn_c", arguments={"y": 2}),
            ]
        )
        score = BFCLCustomScorer().score(case, result)
        # fn_a = 1.0, fn_b = 0.0 (wrong func), average = 0.5
        assert score.score == 0.5

    def test_error_result_scores_0(self) -> None:
        case = _make_case([{"fn": {"x": [1]}}])
        result = SampleResult(case_id="test", passed=False, error="timeout")
        score = BFCLCustomScorer().score(case, result)
        assert score.score == 0.0

    def test_extra_calls_penalized(self) -> None:
        case = _make_case([{"fn": {"x": [1]}}])
        result = _make_result(
            [
                ToolCall(id="1", function_name="fn", arguments={"x": 1}),
                ToolCall(id="2", function_name="extra", arguments={}),
            ]
        )
        score = BFCLCustomScorer().score(case, result)
        # fn = 1.0, extra = 0.0 penalty, average = 0.5
        assert score.score == 0.5


@pytest.mark.unit
class TestBFCLCustomScorerRegistry:
    def test_registered(self) -> None:
        scorer = get_scorer("bfcl_custom")
        assert scorer.name == "bfcl_custom"

    def test_official_alias(self) -> None:
        scorer = get_scorer("bfcl_official")
        assert scorer.name == "bfcl"
