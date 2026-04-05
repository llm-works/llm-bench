"""BFCL scorer — multi-value acceptable answer matching.

Implements the BFCL evaluation standard: binary scoring (1.0 or 0.0),
order-independent parallel call matching, and optional parameter handling.
"""

from __future__ import annotations

from typing import Any

from ...types import SampleResult, ScoreResult, ToolCall
from ..protocol import TestCase


class BFCLScorer:
    """Score model output against BFCL ground truth with multi-value matching."""

    @property
    def name(self) -> str:
        return "bfcl"

    def score(self, case: TestCase, result: SampleResult) -> ScoreResult:
        """Score using BFCL's binary evaluation: 1.0 (all correct) or 0.0."""
        if result.error or not result.turns:
            return ScoreResult(score=0.0, passed=False, error=result.error)

        ground_truth: list[dict[str, Any]] = case.expected.get("bfcl_ground_truth", [])
        actual_calls = result.turns[-1].message.tool_calls or []

        if not ground_truth:
            return _score_irrelevance(actual_calls)

        return _score_calls(ground_truth, actual_calls)


# ---------------------------------------------------------------------------
# Irrelevance
# ---------------------------------------------------------------------------


def _score_irrelevance(actual_calls: list[ToolCall]) -> ScoreResult:
    """Pass if model made no tool calls (correctly avoided irrelevant tools)."""
    if not actual_calls:
        return ScoreResult(score=1.0, passed=True, details={"reason": "no_calls_expected"})
    return ScoreResult(
        score=0.0,
        passed=False,
        details={"reason": "unexpected_tool_call", "actual_count": len(actual_calls)},
    )


# ---------------------------------------------------------------------------
# Call matching
# ---------------------------------------------------------------------------


def _score_calls(
    ground_truth: list[dict[str, Any]],
    actual_calls: list[ToolCall],
) -> ScoreResult:
    """Match expected ground truth entries against actual calls (order-independent)."""
    if len(actual_calls) != len(ground_truth):
        return ScoreResult(
            score=0.0,
            passed=False,
            details={
                "reason": "call_count_mismatch",
                "expected": len(ground_truth),
                "actual": len(actual_calls),
            },
        )

    used: list[bool] = [False] * len(actual_calls)
    for expected_entry in ground_truth:
        if not expected_entry or not isinstance(expected_entry, dict):
            return ScoreResult(
                score=0.0,
                passed=False,
                details={"reason": "malformed_ground_truth", "entry": expected_entry},
            )
        matched = _find_match(expected_entry, actual_calls, used)
        if not matched:
            return ScoreResult(
                score=0.0,
                passed=False,
                details={"reason": "no_match", "expected_entry": expected_entry},
            )

    return ScoreResult(score=1.0, passed=True, details={"reason": "all_matched"})


def _find_match(
    expected_entry: dict[str, Any],
    actual_calls: list[ToolCall],
    used: list[bool],
) -> bool:
    """Find an unused actual call matching this expected entry."""
    func_name = next(iter(expected_entry))
    expected_args = expected_entry[func_name]

    for i, call in enumerate(actual_calls):
        if used[i]:
            continue
        if call.function_name == func_name and _args_match(expected_args, call.arguments):
            used[i] = True
            return True
    return False


# ---------------------------------------------------------------------------
# Argument matching
# ---------------------------------------------------------------------------


def _args_match(
    expected_args: dict[str, list[Any]],
    actual_args: dict[str, Any],
) -> bool:
    """Check if actual arguments satisfy the expected multi-value constraints."""
    for arg_name, acceptable_values in expected_args.items():
        if arg_name not in actual_args:
            # Missing arg is OK only if "" is in the acceptable values (optional)
            if "" not in acceptable_values:
                return False
        else:
            if not _value_in_acceptable(actual_args[arg_name], acceptable_values):
                return False
    return True


def _value_in_acceptable(actual: Any, acceptable: list[Any]) -> bool:
    """Check if the actual value matches any of the acceptable values."""
    for expected in acceptable:
        if expected == "":
            continue  # "" means "can be absent", not a value to match against
        if _values_equal(expected, actual):
            return True
    return False


def _values_equal(expected: Any, actual: Any) -> bool:
    """Compare values with type coercion and case-insensitive strings."""
    if isinstance(expected, bool) or isinstance(actual, bool):
        return type(expected) is type(actual) and expected == actual
    if isinstance(expected, str) and isinstance(actual, str):
        return expected.strip().lower() == actual.strip().lower()
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        return float(expected) == float(actual)
    if isinstance(expected, list) and isinstance(actual, list):
        if len(expected) != len(actual):
            return False
        return all(_values_equal(e, a) for e, a in zip(expected, actual, strict=True))
    if isinstance(expected, dict) and isinstance(actual, dict):
        return all(k in actual and _values_equal(v, actual[k]) for k, v in expected.items())
    return bool(expected == actual)
