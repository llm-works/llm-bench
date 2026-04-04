"""Tool call scorer — validates function name and arguments."""

from __future__ import annotations

from typing import Any

from ..benchmarks.protocol import TestCase
from ..types import SampleResult, ScoreResult, ToolCall


class ToolCallScorer:
    """Score model output by matching tool calls against expected calls."""

    @property
    def name(self) -> str:
        return "tool_call"

    def score(self, case: TestCase, result: SampleResult) -> ScoreResult:
        """
        Score tool call accuracy.

        Expects case.expected to contain:
            tool_calls: list of {function_name: str, arguments: dict}

        Scoring:
            1.0 — correct function + matching arguments
            0.5 — correct function, wrong/missing arguments
            0.0 — wrong function, no tool call, or error
        """
        if result.error or not result.turns:
            return ScoreResult(score=0.0, passed=False, error=result.error)

        expected_calls: list[dict[str, Any]] = case.expected.get("tool_calls", [])
        last_message = result.turns[-1].message
        actual_calls = last_message.tool_calls or []

        # Both empty = model correctly avoided tool use
        if not expected_calls and not actual_calls:
            return ScoreResult(score=1.0, passed=True, details={"reason": "no_calls_expected"})
        if not expected_calls and actual_calls:
            return ScoreResult(
                score=0.0,
                passed=False,
                details={"reason": "unexpected_tool_call", "actual_count": len(actual_calls)},
            )

        return _score_call_lists(expected_calls, actual_calls)


def _score_call_lists(
    expected: list[dict[str, Any]],
    actual: list[ToolCall],
) -> ScoreResult:
    """Compare expected and actual tool call lists."""
    if len(actual) != len(expected):
        return ScoreResult(
            score=0.0,
            passed=False,
            details={
                "reason": "call_count_mismatch",
                "expected_count": len(expected),
                "actual_count": len(actual),
            },
        )

    total_score = 0.0
    pair_details = []

    for exp, act in zip(expected, actual, strict=True):
        pair_score, detail = _score_single_call(exp, act)
        total_score += pair_score
        pair_details.append(detail)

    avg_score = total_score / len(expected)
    return ScoreResult(
        score=round(avg_score, 4),
        passed=avg_score >= 1.0,
        details={"pairs": pair_details},
    )


def _score_single_call(
    expected: dict[str, Any],
    actual: ToolCall,
) -> tuple[float, dict[str, Any]]:
    """Score a single expected vs actual tool call pair."""
    exp_name = expected.get("function_name", "")
    exp_args = expected.get("arguments", {})

    detail: dict[str, Any] = {
        "expected_function": exp_name,
        "actual_function": actual.function_name,
    }

    if actual.function_name != exp_name:
        detail["reason"] = "wrong_function"
        return 0.0, detail

    if not exp_args:
        # No argument expectations — function name match is enough
        return 1.0, detail

    args_match = _match_arguments(exp_args, actual.arguments)
    if args_match:
        return 1.0, detail

    detail["reason"] = "wrong_arguments"
    detail["expected_args"] = exp_args
    detail["actual_args"] = actual.arguments
    return 0.5, detail


def _match_arguments(expected: dict[str, Any], actual: dict[str, Any]) -> bool:
    """
    Check if actual arguments match expected.

    Performs case-insensitive string comparison for string values.
    Expected keys must be present in actual; extra actual keys are ignored.
    """
    for key, exp_val in expected.items():
        if key not in actual:
            return False
        act_val = actual[key]
        if not _values_match(exp_val, act_val):
            return False
    return True


def _values_match(expected: Any, actual: Any) -> bool:
    """Compare values with case-insensitive string matching."""
    if isinstance(expected, bool) or isinstance(actual, bool):
        return type(expected) is type(actual) and expected == actual
    if isinstance(expected, str) and isinstance(actual, str):
        return expected.lower() == actual.lower()
    if isinstance(expected, dict) and isinstance(actual, dict):
        return _match_arguments(expected, actual)
    if isinstance(expected, list) and isinstance(actual, list):
        if len(expected) != len(actual):
            return False
        return all(_values_match(e, a) for e, a in zip(expected, actual, strict=True))
    return bool(expected == actual)
