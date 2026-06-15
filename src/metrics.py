"""Metrics for physical and surrogate model comparisons."""

from __future__ import annotations

from collections.abc import Iterable


def prediction_errors(actual: float, predicted: float) -> dict[str, float]:
    absolute = abs(actual - predicted)
    return {
        "absolute_error": absolute,
        "relative_error": absolute / max(abs(actual), 1e-12),
    }


def summarize_front(front: Iterable[dict]) -> dict[str, float | int]:
    solutions = list(front)
    if not solutions:
        return {"solution_count": 0, "max_absolute_error": 0.0, "min_makespan": 0.0}
    return {
        "solution_count": len(solutions),
        "max_absolute_error": max(item["absolute_error"] for item in solutions),
        "min_makespan": min(item["physical"]["makespan"] for item in solutions),
    }
