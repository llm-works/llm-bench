"""BFCL custom scorer — partial credit weighted by production recoverability.

Scores tool calls with partial credit based on what saia's LoopController
can recover from: wrong function name is unrecoverable (0.0), wrong arguments
are recoverable via nudge (0.5), missing optional args are full credit (1.0).
"""

from __future__ import annotations

from typing import Any

from ...types import SampleResult, ScoreResult, ToolCall
from ..protocol import TestCase
from .scorer_official import _args_match, _values_equal


class BFCLCustomScorer:
    """Score with partial credit weighted by production recoverability."""

    @property
    def name(self) -> str:
        return "bfcl_custom"

    def score(self, case: TestCase, result: SampleResult) -> ScoreResult:
        """Score with partial credit: 1.0 (perfect) to 0.0 (wrong function)."""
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
# Call matching with partial credit
# ---------------------------------------------------------------------------


def _score_calls(
    ground_truth: list[dict[str, Any]],
    actual_calls: list[ToolCall],
) -> ScoreResult:
    """Score each expected call with partial credit, then average."""
    if not actual_calls:
        return ScoreResult(score=0.0, passed=False, details={"reason": "no_calls"})

    call_scores = _match_and_score(ground_truth, actual_calls)
    avg = sum(call_scores) / len(call_scores)

    return ScoreResult(
        score=round(avg, 4),
        passed=avg >= 0.5,
        details={"reason": "partial_credit", "per_call_scores": call_scores},
    )


def _match_and_score(
    ground_truth: list[dict[str, Any]],
    actual_calls: list[ToolCall],
) -> list[float]:
    """Match expected entries to actual calls greedily, score each."""
    used: list[bool] = [False] * len(actual_calls)
    scores: list[float] = []

    for expected_entry in ground_truth:
        if not expected_entry or not isinstance(expected_entry, dict):
            scores.append(0.0)
            continue
        best_score, best_idx = _find_best_match(expected_entry, actual_calls, used)
        if best_idx >= 0:
            used[best_idx] = True
        scores.append(best_score)

    # Penalize extra calls only when model made more calls than expected
    extra = len(actual_calls) - len(ground_truth)
    for _ in range(max(0, extra)):
        scores.append(0.0)

    return scores


def _find_best_match(
    expected_entry: dict[str, Any],
    actual_calls: list[ToolCall],
    used: list[bool],
) -> tuple[float, int]:
    """Find the unused actual call with the highest score for this expected entry."""
    func_name = next(iter(expected_entry))
    expected_args = expected_entry[func_name]
    best_score = 0.0
    best_idx = -1

    for i, call in enumerate(actual_calls):
        if used[i]:
            continue
        if call.function_name != func_name:
            continue
        # Right function — score the arguments
        arg_score = _score_args(expected_args, call.arguments)
        if arg_score > best_score:
            best_score = arg_score
            best_idx = i

    return best_score, best_idx


# ---------------------------------------------------------------------------
# Argument scoring
# ---------------------------------------------------------------------------


def _score_args(
    expected_args: dict[str, list[Any]],
    actual_args: dict[str, Any],
) -> float:
    """Score arguments with partial credit. Returns 0.5-1.0 for right function."""
    if _args_match(expected_args, actual_args):
        return 1.0

    if not expected_args:
        return 1.0

    # Count how many args are correct vs wrong
    correct = 0
    optional_missing = 0
    total = len(expected_args)

    for arg_name, acceptable_values in expected_args.items():
        is_optional = "" in acceptable_values
        if arg_name not in actual_args:
            if is_optional:
                optional_missing += 1
                correct += 1  # Missing optional is fine
            # else: missing required — not counted as correct
        elif _value_matches_any(actual_args[arg_name], acceptable_values):
            correct += 1

    if total == 0:
        return 1.0

    ratio = correct / total
    # Scale: all correct = 1.0, all wrong = 0.5 (still got function right)
    return 0.5 + 0.5 * ratio


def _value_matches_any(actual: Any, acceptable: list[Any]) -> bool:
    """Check if actual matches any non-empty acceptable value."""
    for expected in acceptable:
        if expected == "":
            continue
        if _values_equal(expected, actual):
            return True
    return False
