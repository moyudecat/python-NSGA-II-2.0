"""Sampling mechanisms used to align SA-BLEA BELHS semantics.

The module separates three mechanisms:

* ``ordinary_lhs``: strict Latin Hypercube Sampling.
* ``legacy_boundary_enhanced``: the historical one-dimension-to-boundary
  perturbation mechanism kept only for compatibility.
* ``paper_aligned_belhs``: ordinary LHS followed by the monotone cosine
  boundary-enhancement map described in Chapter 4.
* ``soft_belhs``: ordinary LHS followed by a convex combination between the
  original coordinate and the cosine boundary-enhanced coordinate.
* ``iid_uniform_random``: independent uniform random sampling without LHS
  stratification, used only for the w/o LHS Stratification ablation.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Literal, Sequence

import numpy as np

SamplingMethod = Literal["ordinary_lhs", "legacy_boundary_enhanced", "paper_aligned_belhs", "soft_belhs", "iid_uniform_random"]
FORMAL_SAMPLING_METHOD = "ordinary_lhs"
FORMAL_BELHS_STRENGTH = 0.0
FORMAL_BOUNDARY_ENHANCEMENT_ENABLED = False
EXPERIMENTAL_OR_LEGACY_METHODS = {"legacy_boundary_enhanced", "paper_aligned_belhs", "soft_belhs"}


def _bounds(lower_bound: float | Sequence[float], upper_bound: float | Sequence[float], dimension: int) -> tuple[np.ndarray, np.ndarray]:
    lower = np.full(dimension, float(lower_bound), dtype=float) if np.isscalar(lower_bound) else np.asarray(lower_bound, dtype=float)
    upper = np.full(dimension, float(upper_bound), dtype=float) if np.isscalar(upper_bound) else np.asarray(upper_bound, dtype=float)
    if lower.shape != (dimension,) or upper.shape != (dimension,):
        raise ValueError("lower_bound and upper_bound must be scalars or arrays with length equal to dimension")
    if not np.isfinite(lower).all() or not np.isfinite(upper).all():
        raise ValueError("bounds must be finite")
    if np.any(upper <= lower):
        raise ValueError("upper_bound must be greater than lower_bound for every dimension")
    return lower, upper


def _validate(sample_count: int, dimension: int) -> None:
    if sample_count < 1:
        raise ValueError("sample_count must be at least 1")
    if dimension < 1:
        raise ValueError("dimension must be at least 1")


def ordinary_lhs_unit(sample_count: int, dimension: int, rng: np.random.Generator) -> np.ndarray:
    """Strict LHS in [0, 1]^dimension with one sample in each stratum per axis."""

    _validate(sample_count, dimension)
    samples = np.zeros((sample_count, dimension), dtype=float)
    for dim in range(dimension):
        strata = (np.arange(sample_count, dtype=float) + rng.random(sample_count)) / sample_count
        samples[:, dim] = strata[rng.permutation(sample_count)]
    return samples


def map_unit_to_bounds(unit_samples: np.ndarray, lower_bound: float | Sequence[float], upper_bound: float | Sequence[float]) -> np.ndarray:
    unit = np.asarray(unit_samples, dtype=float)
    if unit.ndim != 2:
        raise ValueError("unit_samples must be a 2D array")
    if np.any(unit < -1e-12) or np.any(unit > 1.0 + 1e-12):
        raise ValueError("unit_samples must lie in [0, 1]")
    lower, upper = _bounds(lower_bound, upper_bound, unit.shape[1])
    return lower + np.clip(unit, 0.0, 1.0) * (upper - lower)


def paper_aligned_belhs_unit_from_lhs(lhs_unit_samples: np.ndarray) -> np.ndarray:
    """Apply the Chapter-4 monotone cosine boundary enhancement.

    Formula: z = 0.5 - 0.5 * cos(pi * u), where u is the ordinary LHS sample.
    It is monotone on [0, 1], preserves ordering, and creates Chebyshev-type
    density near the two boundaries.
    """

    unit = np.asarray(lhs_unit_samples, dtype=float)
    if unit.ndim != 2:
        raise ValueError("lhs_unit_samples must be a 2D array")
    if np.any(unit < -1e-12) or np.any(unit > 1.0 + 1e-12):
        raise ValueError("lhs_unit_samples must lie in [0, 1]")
    return np.clip(0.5 - 0.5 * np.cos(np.pi * unit), 0.0, 1.0)


def soft_belhs_unit_from_lhs(lhs_unit_samples: np.ndarray, belhs_strength: float = 1.0) -> np.ndarray:
    """Apply soft BELHS interpolation in unit space.

    Formula: z_s = (1 - s) * u + s * (0.5 - 0.5 * cos(pi * u)).
    ``belhs_strength=0`` is exactly ordinary LHS in unit space, while
    ``belhs_strength=1`` is exactly the paper-aligned BELHS mapping.
    """

    if not np.isfinite(belhs_strength):
        raise ValueError("belhs_strength must be finite")
    if belhs_strength < 0.0 or belhs_strength > 1.0:
        raise ValueError("belhs_strength must be in [0, 1]")
    unit = np.asarray(lhs_unit_samples, dtype=float)
    if unit.ndim != 2:
        raise ValueError("lhs_unit_samples must be a 2D array")
    if np.any(unit < -1e-12) or np.any(unit > 1.0 + 1e-12):
        raise ValueError("lhs_unit_samples must lie in [0, 1]")
    cosine = paper_aligned_belhs_unit_from_lhs(unit)
    return np.clip((1.0 - belhs_strength) * unit + belhs_strength * cosine, 0.0, 1.0)


def legacy_boundary_enhanced_samples(
    sample_count: int,
    dimension: int,
    lower_bound: float | Sequence[float],
    upper_bound: float | Sequence[float],
    rng: np.random.Generator,
) -> np.ndarray:
    """Historical mechanism: uniform sample with one random dimension forced to a bound."""

    _validate(sample_count, dimension)
    lower, upper = _bounds(lower_bound, upper_bound, dimension)
    samples = rng.uniform(lower, upper, size=(sample_count, dimension))
    for sample_id in range(sample_count):
        dim = int(rng.integers(0, dimension))
        samples[sample_id, dim] = upper[dim] if rng.random() < 0.5 else lower[dim]
    return samples


def iid_uniform_random_samples(
    sample_count: int,
    dimension: int,
    lower_bound: float | Sequence[float],
    upper_bound: float | Sequence[float],
    rng: np.random.Generator,
) -> np.ndarray:
    """Independent uniform random perturbations without LHS stratification."""

    _validate(sample_count, dimension)
    lower, upper = _bounds(lower_bound, upper_bound, dimension)
    return rng.uniform(lower, upper, size=(sample_count, dimension))


def generate_perturbation_samples(
    method: SamplingMethod | str,
    sample_count: int,
    dimension: int,
    lower_bound: float | Sequence[float],
    upper_bound: float | Sequence[float],
    seed: int,
    belhs_strength: float = 1.0,
) -> np.ndarray:
    """Generate perturbation samples with a unified fair interface."""

    _validate(sample_count, dimension)
    rng = np.random.default_rng(seed)
    if method == "ordinary_lhs":
        return map_unit_to_bounds(ordinary_lhs_unit(sample_count, dimension, rng), lower_bound, upper_bound)
    if method == "paper_aligned_belhs":
        lhs_unit = ordinary_lhs_unit(sample_count, dimension, rng)
        return map_unit_to_bounds(paper_aligned_belhs_unit_from_lhs(lhs_unit), lower_bound, upper_bound)
    if method == "soft_belhs":
        lhs_unit = ordinary_lhs_unit(sample_count, dimension, rng)
        return map_unit_to_bounds(soft_belhs_unit_from_lhs(lhs_unit, belhs_strength), lower_bound, upper_bound)
    if method == "legacy_boundary_enhanced":
        return legacy_boundary_enhanced_samples(sample_count, dimension, lower_bound, upper_bound, rng)
    if method == "iid_uniform_random":
        return iid_uniform_random_samples(sample_count, dimension, lower_bound, upper_bound, rng)
    raise ValueError(f"unknown sampling method: {method}")


def generate_formal_ordinary_lhs_samples(
    sample_count: int,
    dimension: int,
    lower_bound: float | Sequence[float],
    upper_bound: float | Sequence[float],
    seed: int,
) -> np.ndarray:
    """Formal SA-BLEA perturbation sampling entry point.

    This intentionally calls ordinary LHS directly; it does not apply cosine
    mapping, legacy boundary forcing, or any soft BELHS interpolation.
    """

    return generate_perturbation_samples(
        FORMAL_SAMPLING_METHOD,
        sample_count,
        dimension,
        lower_bound,
        upper_bound,
        seed,
        belhs_strength=FORMAL_BELHS_STRENGTH,
    )


def sample_hash(samples: np.ndarray) -> str:
    rounded = np.round(np.asarray(samples, dtype=float), 12)
    payload = json.dumps(rounded.tolist(), separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def sample_statistics(samples: np.ndarray, lower_bound: float | Sequence[float], upper_bound: float | Sequence[float]) -> dict[str, Any]:
    arr = np.asarray(samples, dtype=float)
    if arr.ndim != 2:
        raise ValueError("samples must be a 2D array")
    lower, upper = _bounds(lower_bound, upper_bound, arr.shape[1])
    distance_to_lower = arr - lower
    distance_to_upper = upper - arr
    nearest = np.minimum(distance_to_lower, distance_to_upper)
    span = upper - lower
    near_boundary = nearest <= 0.1 * span
    duplicate_count = int(arr.shape[0] - np.unique(np.round(arr, 12), axis=0).shape[0])
    return {
        "sample_count": int(arr.shape[0]),
        "dimension": int(arr.shape[1]),
        "per_dimension_min": [float(value) for value in np.min(arr, axis=0)],
        "per_dimension_max": [float(value) for value in np.max(arr, axis=0)],
        "per_dimension_mean": [float(value) for value in np.mean(arr, axis=0)],
        "per_dimension_std": [float(value) for value in np.std(arr, axis=0, ddof=1)] if arr.shape[0] > 1 else [0.0] * arr.shape[1],
        "boundary_point_ratio": float(np.mean(near_boundary)),
        "mean_nearest_boundary_distance": float(np.mean(nearest)),
        "space_coverage_diagnostic": float(np.mean((np.max(arr, axis=0) - np.min(arr, axis=0)) / span)),
        "duplicate_count": duplicate_count,
        "sample_pool_hash": sample_hash(arr),
    }
