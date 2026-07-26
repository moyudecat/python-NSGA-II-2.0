"""Shared feasible 2D HV/IGD metrics for SA-BLEA experiments.

The formal metric semantics are intentionally constrained:

* delay and energy are the only objectives used by HV/IGD;
* constraint violation is only used for feasibility filtering;
* all HV/IGD values are computed on feasible 2D non-dominated fronts.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


EPSILON = 1e-12


@dataclass(frozen=True)
class Feasible2DContext:
    low: tuple[float, float]
    high: tuple[float, float]
    reference_point: tuple[float, float]
    reference_front: tuple[tuple[float, float], ...]
    reference_front_hash: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "low": list(self.low),
            "high": list(self.high),
            "reference_point": list(self.reference_point),
            "reference_front": [list(point) for point in self.reference_front],
            "reference_front_hash": self.reference_front_hash,
        }


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y"}
    return False


def _finite_points(points: Any) -> np.ndarray:
    array = np.asarray(points, dtype=float)
    if array.size == 0:
        return np.empty((0, 2), dtype=float)
    if array.ndim != 2 or array.shape[1] != 2:
        raise ValueError("points must be a two-dimensional array with exactly two columns")
    finite_mask = np.isfinite(array).all(axis=1)
    return array[finite_mask]


def _stable_front_hash(points: np.ndarray) -> str:
    clean = np.round(_finite_points(points), 12)
    if clean.size:
        clean = clean[np.lexsort((clean[:, 1], clean[:, 0]))]
    payload = json.dumps(clean.tolist(), separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def extract_feasible_points(
    rows_or_points: Iterable[Mapping[str, Any]] | Sequence[Sequence[float]] | np.ndarray,
    *,
    delay_key: str = "objective_1",
    energy_key: str = "objective_2",
    feasible_key: str = "feasible",
    constraint_key: str = "constraint_violation",
    feasibility_tolerance: float = EPSILON,
) -> np.ndarray:
    """Return feasible delay-energy points only.

    This function deliberately never returns constraint violation as an objective.
    Rows with NaN/Inf delay or energy are discarded.
    """

    if isinstance(rows_or_points, np.ndarray):
        return _finite_points(rows_or_points)

    rows = list(rows_or_points)
    if not rows:
        return np.empty((0, 2), dtype=float)
    first = rows[0]
    if not isinstance(first, Mapping):
        return _finite_points(rows)

    points: list[tuple[float, float]] = []
    for row in rows:
        feasible = True
        if feasible_key in row and str(row.get(feasible_key, "")).strip() != "":
            feasible = _as_bool(row[feasible_key])
        if constraint_key in row and str(row.get(constraint_key, "")).strip() != "":
            try:
                feasible = feasible and float(row[constraint_key]) <= feasibility_tolerance
            except (TypeError, ValueError):
                feasible = False
        if not feasible:
            continue
        try:
            delay = float(row[delay_key])
            energy = float(row[energy_key])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"missing or invalid 2D objective field: {exc}") from exc
        if math.isfinite(delay) and math.isfinite(energy):
            points.append((delay, energy))
    return np.asarray(points, dtype=float).reshape((-1, 2)) if points else np.empty((0, 2), dtype=float)


def nondominated_2d_min(points: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
    """Return unique non-dominated points for a two-objective minimization front."""

    clean = _finite_points(points)
    if clean.size == 0:
        return clean
    clean = np.unique(np.round(clean, 12), axis=0)
    order = np.lexsort((clean[:, 1], clean[:, 0]))
    clean = clean[order]

    front: list[np.ndarray] = []
    best_energy = math.inf
    for point in clean:
        energy = float(point[1])
        if energy < best_energy - EPSILON:
            front.append(point)
            best_energy = energy
    return np.asarray(front, dtype=float).reshape((-1, 2)) if front else np.empty((0, 2), dtype=float)


def _normalize_points(points: np.ndarray, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    # Degenerate fronts can occur in smoke/protocol checks with a single
    # feasible decision.  Give the shared reference rectangle a tiny positive
    # width so exact HV remains well-defined without moving any observed point.
    min_span = np.maximum(np.abs(high) * 1e-9, 1e-9)
    span = np.maximum(high - low, min_span)
    return (points - low) / span


def _validate_reference(points: np.ndarray, reference_point: Sequence[float], low: Sequence[float] | None) -> tuple[np.ndarray, np.ndarray]:
    ref = np.asarray(reference_point, dtype=float)
    if ref.shape != (2,) or not np.isfinite(ref).all():
        raise ValueError("reference_point must contain two finite values")
    base = np.zeros(2, dtype=float) if low is None else np.asarray(low, dtype=float)
    if base.shape != (2,) or not np.isfinite(base).all():
        raise ValueError("low must contain two finite values")
    if np.any(ref <= base + EPSILON):
        raise ValueError("reference_point must be strictly greater than low on both axes")
    if points.size and np.any(points > ref + EPSILON):
        raise ValueError("all points must be no worse than the reference point")
    return ref, base


def exact_hv_2d_min(
    points: Sequence[Sequence[float]] | np.ndarray,
    reference_point: Sequence[float],
    *,
    low: Sequence[float] | None = None,
) -> float:
    """Exact 2D dominated hypervolume for minimization.

    The returned value is normalized by the rectangle from ``low`` to
    ``reference_point``. Empty fronts return 0.
    """

    clean = nondominated_2d_min(points)
    ref, base = _validate_reference(clean, reference_point, low)
    if clean.size == 0:
        return 0.0
    normalized = _normalize_points(clean, base, ref)
    normalized_ref = np.ones(2, dtype=float)
    if np.any(normalized < -EPSILON) or np.any(normalized > 1.0 + EPSILON):
        raise ValueError("normalized points must lie inside the reference rectangle")
    normalized = np.clip(nondominated_2d_min(normalized), 0.0, 1.0)

    hv = 0.0
    for idx, point in enumerate(normalized):
        next_x = normalized[idx + 1, 0] if idx + 1 < len(normalized) else normalized_ref[0]
        hv += max(0.0, float(next_x - point[0])) * max(0.0, float(normalized_ref[1] - point[1]))
    return float(max(0.0, min(1.0, hv)))


def exact_hv_2d_min_crosscheck(
    points: Sequence[Sequence[float]] | np.ndarray,
    reference_point: Sequence[float],
    *,
    low: Sequence[float] | None = None,
) -> float:
    """Independent exact 2D HV implementation using x-slab union."""

    clean = nondominated_2d_min(points)
    ref, base = _validate_reference(clean, reference_point, low)
    if clean.size == 0:
        return 0.0
    normalized = np.clip(_normalize_points(clean, base, ref), 0.0, 1.0)
    normalized = nondominated_2d_min(normalized)
    x_edges = sorted(set([float(x) for x in normalized[:, 0]] + [1.0]))
    hv = 0.0
    for left, right in zip(x_edges[:-1], x_edges[1:]):
        covering = normalized[normalized[:, 0] <= left + EPSILON]
        if covering.size == 0:
            continue
        min_y = float(np.min(covering[:, 1]))
        hv += max(0.0, right - left) * max(0.0, 1.0 - min_y)
    return float(max(0.0, min(1.0, hv)))


def build_shared_feasible_2d_context(
    fronts: Iterable[Sequence[Sequence[float]] | np.ndarray],
    *,
    reference_margin: float = 0.15,
) -> Feasible2DContext:
    """Build a shared normalization/HV/IGD context from feasible 2D fronts."""

    clean_fronts = [nondominated_2d_min(front) for front in fronts]
    non_empty = [front for front in clean_fronts if front.size]
    if not non_empty:
        raise ValueError("cannot build a shared context without feasible points")
    all_points = np.vstack(non_empty)
    low = np.min(all_points, axis=0)
    high = np.max(all_points, axis=0)
    # Single-point or axis-degenerate fronts still need a strictly positive
    # shared rectangle for normalized HV/IGD audits.
    min_span = np.maximum(np.abs(high) * 1e-9, 1e-9)
    span = np.maximum(high - low, min_span)
    reference_point = high + reference_margin * span
    reference_front = nondominated_2d_min(all_points)
    return Feasible2DContext(
        low=(float(low[0]), float(low[1])),
        high=(float(high[0]), float(high[1])),
        reference_point=(float(reference_point[0]), float(reference_point[1])),
        reference_front=tuple((float(x), float(y)) for x, y in reference_front),
        reference_front_hash=_stable_front_hash(reference_front),
    )


def normalized_igd_2d(
    points: Sequence[Sequence[float]] | np.ndarray,
    reference_front: Sequence[Sequence[float]] | np.ndarray,
    low: Sequence[float],
    high: Sequence[float],
) -> float:
    """Normalized IGD from a candidate feasible front to a shared reference front."""

    front = nondominated_2d_min(points)
    reference = nondominated_2d_min(reference_front)
    if reference.size == 0:
        raise ValueError("reference_front must not be empty")
    if front.size == 0:
        return float("nan")
    low_arr = np.asarray(low, dtype=float)
    high_arr = np.asarray(high, dtype=float)
    span = np.maximum(high_arr - low_arr, EPSILON)
    front_norm = (front - low_arr) / span
    reference_norm = (reference - low_arr) / span
    distances = []
    for ref_point in reference_norm:
        distances.append(float(np.min(np.linalg.norm(front_norm - ref_point, axis=1))))
    return float(np.mean(distances))


def validate_metric_context(context: Feasible2DContext) -> None:
    low = np.asarray(context.low, dtype=float)
    high = np.asarray(context.high, dtype=float)
    ref = np.asarray(context.reference_point, dtype=float)
    front = np.asarray(context.reference_front, dtype=float)
    if low.shape != (2,) or high.shape != (2,) or ref.shape != (2,):
        raise ValueError("context low/high/reference_point must be 2D")
    if not np.isfinite(low).all() or not np.isfinite(high).all() or not np.isfinite(ref).all():
        raise ValueError("context bounds must be finite")
    if np.any(high < low):
        raise ValueError("context high must be greater than or equal to low")
    if np.any(ref <= high):
        raise ValueError("context reference_point must dominate high with margin")
    if front.ndim != 2 or front.shape[1] != 2 or front.size == 0:
        raise ValueError("context reference_front must contain 2D points")
    if _stable_front_hash(front) != context.reference_front_hash:
        raise ValueError("context reference_front_hash does not match reference_front")


def evaluate_feasible_2d_front(
    points: Sequence[Sequence[float]] | np.ndarray,
    context: Feasible2DContext,
) -> dict[str, Any]:
    """Evaluate one feasible 2D front using a shared metric context."""

    validate_metric_context(context)
    front = nondominated_2d_min(points)
    if front.size == 0:
        return {
            "feasible_exact_2d_HV": 0.0,
            "feasible_2d_IGD": float("nan"),
            "feasible_front_size": 0,
            "no_feasible_front": True,
            "metric_status": "NO_FEASIBLE_FRONT",
        }
    hv = exact_hv_2d_min(front, context.reference_point, low=context.low)
    hv_check = exact_hv_2d_min_crosscheck(front, context.reference_point, low=context.low)
    if abs(hv - hv_check) > 1e-10:
        raise AssertionError(f"exact 2D HV crosscheck failed: {hv} vs {hv_check}")
    # Use the same reference rectangle for HV and IGD normalization so archived
    # audit results can be reproduced exactly.
    igd = normalized_igd_2d(front, context.reference_front, context.low, context.reference_point)
    return {
        "feasible_exact_2d_HV": hv,
        "feasible_2d_IGD": igd,
        "feasible_front_size": int(len(front)),
        "no_feasible_front": False,
        "metric_status": "OK",
    }
