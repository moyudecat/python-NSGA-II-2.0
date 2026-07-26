"""Supplementary front diagnostic metrics.

These metrics are diagnostic only. They do not replace feasible exact 2D HV or
feasible 2D IGD in any gate.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class DiagnosticContext:
    low: np.ndarray
    high: np.ndarray

    def normalize(self, points: np.ndarray) -> np.ndarray:
        if points.size == 0:
            return np.empty((0, len(self.low)))
        return (points - self.low) / np.maximum(self.high - self.low, 1e-12)


def build_context(*fronts: np.ndarray) -> DiagnosticContext:
    arrays = [np.asarray(front, dtype=float).reshape((-1, 2)) for front in fronts if np.asarray(front).size]
    if not arrays:
        return DiagnosticContext(np.zeros(2), np.ones(2))
    merged = np.vstack(arrays)
    low = merged.min(axis=0)
    high = merged.max(axis=0)
    high = np.where(np.abs(high - low) < 1e-12, low + 1.0, high)
    return DiagnosticContext(low=low, high=high)


def coverage(a: np.ndarray, b: np.ndarray) -> float:
    """Return C(A,B), the fraction of B weakly dominated by at least one A point."""
    a = np.asarray(a, dtype=float).reshape((-1, 2)) if np.asarray(a).size else np.empty((0, 2))
    b = np.asarray(b, dtype=float).reshape((-1, 2)) if np.asarray(b).size else np.empty((0, 2))
    if len(b) == 0:
        return math.nan
    if len(a) == 0:
        return 0.0
    dominated = []
    for point in b:
        dominated.append(bool(np.any(np.all(a <= point + 1e-12, axis=1))))
    return float(np.mean(dominated))


def additive_epsilon(a: np.ndarray, b: np.ndarray, context: DiagnosticContext | None = None) -> float:
    """Additive epsilon indicator I_epsilon+(A,B) for minimization."""
    a = np.asarray(a, dtype=float).reshape((-1, 2)) if np.asarray(a).size else np.empty((0, 2))
    b = np.asarray(b, dtype=float).reshape((-1, 2)) if np.asarray(b).size else np.empty((0, 2))
    if len(a) == 0 and len(b) == 0:
        return 0.0
    if len(a) == 0:
        return math.inf
    if len(b) == 0:
        return 0.0
    if context is not None:
        a = context.normalize(a)
        b = context.normalize(b)
    eps_values = []
    for b_point in b:
        eps_values.append(float(np.min(np.max(a - b_point, axis=1))))
    return float(np.max(eps_values))


def spacing(points: np.ndarray, context: DiagnosticContext | None = None) -> float:
    points = np.asarray(points, dtype=float).reshape((-1, 2)) if np.asarray(points).size else np.empty((0, 2))
    if len(points) < 2:
        return 0.0
    norm = context.normalize(points) if context is not None else points
    distances = []
    for index, point in enumerate(norm):
        other = np.delete(norm, index, axis=0)
        distances.append(float(np.min(np.linalg.norm(other - point, axis=1))))
    return float(np.std(distances, ddof=1)) if len(distances) > 1 else 0.0


def decision_diversity(decisions: list[list[int]]) -> float:
    if len(decisions) < 2:
        return 0.0
    arr = np.asarray(decisions, dtype=int)
    distances = []
    for i in range(len(arr)):
        for j in range(i + 1, len(arr)):
            distances.append(float(np.mean(arr[i] != arr[j])))
    return float(np.mean(distances)) if distances else 0.0


def summarize_pair(a: np.ndarray, b: np.ndarray, a_decisions: list[list[int]] | None = None, b_decisions: list[list[int]] | None = None) -> dict[str, Any]:
    context = build_context(a, b)
    return {
        "coverage_a_b": coverage(a, b),
        "coverage_b_a": coverage(b, a),
        "additive_epsilon_a_b": additive_epsilon(a, b, context),
        "additive_epsilon_b_a": additive_epsilon(b, a, context),
        "front_size_a": int(len(a)),
        "front_size_b": int(len(b)),
        "spacing_a": spacing(a, context),
        "spacing_b": spacing(b, context),
        "decision_diversity_a": decision_diversity(a_decisions or []),
        "decision_diversity_b": decision_diversity(b_decisions or []),
    }
