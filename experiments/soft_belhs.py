"""Soft BELHS sampling utilities.

The mechanism starts from one ordinary LHS unit sample pool ``u`` and applies
the deterministic interpolation

    z_s = (1 - s) * u + s * (0.5 - 0.5 * cos(pi * u)).

The transformed sample preserves the source LHS sample order and source
stratum identifiers, but its physical-space distribution is intentionally
non-uniform when ``s > 0``.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from experiments.belhs_sampling import (
    map_unit_to_bounds,
    ordinary_lhs_unit,
    paper_aligned_belhs_unit_from_lhs,
    sample_hash,
    soft_belhs_unit_from_lhs,
)


def validate_strength(belhs_strength: float) -> float:
    if not np.isfinite(belhs_strength):
        raise ValueError("belhs_strength must be finite")
    strength = float(belhs_strength)
    if strength < 0.0 or strength > 1.0:
        raise ValueError("belhs_strength must be in [0, 1]")
    return strength


def paired_lhs_unit_samples(sample_count: int, dimension: int, seed: int) -> np.ndarray:
    return ordinary_lhs_unit(sample_count, dimension, np.random.default_rng(seed))


def soft_belhs_unit_samples(
    sample_count: int,
    dimension: int,
    seed: int,
    belhs_strength: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    strength = validate_strength(belhs_strength)
    base = paired_lhs_unit_samples(sample_count, dimension, seed)
    cosine = paper_aligned_belhs_unit_from_lhs(base)
    soft = soft_belhs_unit_from_lhs(base, strength)
    return base, cosine, soft


def soft_belhs_samples(
    sample_count: int,
    dimension: int,
    lower_bound: float | Sequence[float],
    upper_bound: float | Sequence[float],
    seed: int,
    belhs_strength: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    base, cosine, soft = soft_belhs_unit_samples(sample_count, dimension, seed, belhs_strength)
    physical = map_unit_to_bounds(soft, lower_bound, upper_bound)
    return base, cosine, soft, physical


def lhs_strata(unit_samples: np.ndarray) -> np.ndarray:
    unit = np.asarray(unit_samples, dtype=float)
    if unit.ndim != 2:
        raise ValueError("unit_samples must be 2D")
    sample_count = unit.shape[0]
    return np.floor(np.clip(unit, 0.0, 1.0 - 1e-12) * sample_count).astype(int)


def sample_distribution_statistics(
    transformed_unit_samples: np.ndarray,
    physical_samples: np.ndarray,
    base_unit_samples: np.ndarray,
) -> dict[str, Any]:
    unit = np.asarray(transformed_unit_samples, dtype=float)
    physical = np.asarray(physical_samples, dtype=float)
    base = np.asarray(base_unit_samples, dtype=float)
    if unit.shape != physical.shape or unit.shape != base.shape:
        raise ValueError("base, transformed, and physical samples must have the same shape")
    if not np.isfinite(unit).all() or not np.isfinite(physical).all():
        raise ValueError("samples must be finite")
    nearest = np.minimum(unit, 1.0 - unit)
    strata = lhs_strata(base)
    expected = set(range(base.shape[0]))
    stratum_complete = all(set(strata[:, dim].tolist()) == expected for dim in range(base.shape[1]))
    duplicate_count = int(physical.shape[0] - np.unique(np.round(physical, 12), axis=0).shape[0])
    return {
        "sample_count": int(unit.shape[0]),
        "dimension": int(unit.shape[1]),
        "boundary_neighborhood_ratio": float(np.mean((unit <= 0.1) | (unit >= 0.9))),
        "central_region_ratio": float(np.mean((unit >= 0.4) & (unit <= 0.6))),
        "mean_distance_to_boundary": float(np.mean(nearest)),
        "median_distance_to_boundary": float(np.median(nearest)),
        "minimum_distance_to_boundary": float(np.min(nearest)),
        "per_dimension_mean": [float(v) for v in np.mean(physical, axis=0)],
        "per_dimension_std": [float(v) for v in np.std(physical, axis=0, ddof=1)] if physical.shape[0] > 1 else [0.0] * physical.shape[1],
        "duplicate_count": duplicate_count,
        "out_of_bound_count": int(np.sum((unit < -1e-12) | (unit > 1.0 + 1e-12))),
        "lhs_stratum_source_valid": bool(stratum_complete),
        "sample_pool_hash": sample_hash(physical),
    }


def base_lhs_rows(
    seed: int,
    base_unit_samples: np.ndarray,
    lower_bound: float | Sequence[float],
    upper_bound: float | Sequence[float],
) -> list[dict[str, Any]]:
    base = np.asarray(base_unit_samples, dtype=float)
    lower = np.full(base.shape[1], float(lower_bound), dtype=float) if np.isscalar(lower_bound) else np.asarray(lower_bound, dtype=float)
    upper = np.full(base.shape[1], float(upper_bound), dtype=float) if np.isscalar(upper_bound) else np.asarray(upper_bound, dtype=float)
    strata = lhs_strata(base)
    rows: list[dict[str, Any]] = []
    for sample_id in range(base.shape[0]):
        for dimension_id in range(base.shape[1]):
            rows.append(
                {
                    "seed": seed,
                    "sample_id": sample_id,
                    "dimension_id": dimension_id,
                    "stratum_id": int(strata[sample_id, dimension_id]),
                    "base_u": float(base[sample_id, dimension_id]),
                    "lower_bound": float(lower[dimension_id]),
                    "upper_bound": float(upper[dimension_id]),
                }
            )
    return rows


def transformed_sample_rows(
    seed: int,
    belhs_strength: float,
    base_unit_samples: np.ndarray,
    cosine_unit_samples: np.ndarray,
    soft_unit_samples: np.ndarray,
    physical_samples: np.ndarray,
) -> list[dict[str, Any]]:
    strength = validate_strength(belhs_strength)
    pool_hash = sample_hash(physical_samples)
    rows: list[dict[str, Any]] = []
    for sample_id in range(soft_unit_samples.shape[0]):
        for dimension_id in range(soft_unit_samples.shape[1]):
            z = float(soft_unit_samples[sample_id, dimension_id])
            rows.append(
                {
                    "seed": seed,
                    "belhs_strength": strength,
                    "sample_id": sample_id,
                    "dimension_id": dimension_id,
                    "base_u": float(base_unit_samples[sample_id, dimension_id]),
                    "cosine_mapped_u": float(cosine_unit_samples[sample_id, dimension_id]),
                    "soft_mapped_u": z,
                    "physical_perturbation": float(physical_samples[sample_id, dimension_id]),
                    "distance_to_nearest_boundary": float(min(z, 1.0 - z)),
                    "sample_pool_hash": pool_hash,
                }
            )
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = []
        for row in rows:
            for key in row:
                if key not in fields:
                    fields.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
