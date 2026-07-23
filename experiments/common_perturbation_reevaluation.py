"""Common independent diagnostic perturbation re-evaluation utilities."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import numpy as np

from experiments.belhs_sampling import map_unit_to_bounds, ordinary_lhs_unit, sample_hash
from experiments.feasible_2d_metrics import nondominated_2d_min
from src.problem import SchedulingProblem


@dataclass(frozen=True)
class DiagnosticSet:
    samples: np.ndarray
    rows: list[dict[str, Any]]
    context: dict[str, Any]


def _json_hash(payload: Any) -> str:
    text = json.dumps(payload, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_common_diagnostic_perturbations(
    dimension: int,
    lower_bound: float,
    upper_bound: float,
    *,
    diagnostic_lhs_count: int = 256,
    seed: int = 314159,
    boundary_stress_dimensions: int | None = None,
) -> DiagnosticSet:
    """Build a common independent diagnostic perturbation set.

    The set is only for post-search physical re-evaluation. It contains an
    independent ordinary LHS block, one-at-a-time boundary stress samples, and a
    nominal center point.
    """

    if dimension < 1:
        raise ValueError("dimension must be at least 1")
    if diagnostic_lhs_count < 1:
        raise ValueError("diagnostic_lhs_count must be positive")
    if upper_bound <= lower_bound:
        raise ValueError("upper_bound must be greater than lower_bound")
    stress_dims = dimension if boundary_stress_dimensions is None else int(boundary_stress_dimensions)
    stress_dims = max(0, min(stress_dims, dimension))

    lhs_unit = ordinary_lhs_unit(diagnostic_lhs_count, dimension, np.random.default_rng(seed))
    lhs_samples = map_unit_to_bounds(lhs_unit, lower_bound, upper_bound)
    center = np.full(dimension, (lower_bound + upper_bound) / 2.0, dtype=float)

    rows: list[dict[str, Any]] = []
    samples: list[np.ndarray] = []
    sample_id = 0
    for vector in lhs_samples:
        samples.append(np.asarray(vector, dtype=float))
        rows.append(
            {
                "diagnostic_set_type": "diagnostic_lhs",
                "diagnostic_sample_id": sample_id,
                "seed": seed,
                "perturbation_vector": json.dumps([float(v) for v in vector], ensure_ascii=False),
                "source_rule": "ordinary_lhs_independent",
            }
        )
        sample_id += 1

    for dim in range(stress_dims):
        for value, label in ((lower_bound, "lower_boundary"), (upper_bound, "upper_boundary")):
            vector = center.copy()
            vector[dim] = value
            samples.append(vector.copy())
            rows.append(
                {
                    "diagnostic_set_type": "boundary_stress",
                    "diagnostic_sample_id": sample_id,
                    "seed": seed,
                    "perturbation_vector": json.dumps([float(v) for v in vector], ensure_ascii=False),
                    "source_rule": f"one_at_a_time_{label}_dim_{dim}",
                }
            )
            sample_id += 1

    samples.append(center.copy())
    rows.append(
        {
            "diagnostic_set_type": "nominal_center",
            "diagnostic_sample_id": sample_id,
            "seed": seed,
            "perturbation_vector": json.dumps([float(v) for v in center], ensure_ascii=False),
            "source_rule": "all_zero_center",
        }
    )
    array = np.asarray(samples, dtype=float)
    set_hash = sample_hash(array)
    for row in rows:
        row["set_hash"] = set_hash
    context = {
        "diagnostic_set_name": "common independent diagnostic perturbation set",
        "dimension": dimension,
        "lower_bound": lower_bound,
        "upper_bound": upper_bound,
        "diagnostic_lhs_count": diagnostic_lhs_count,
        "boundary_stress_dimensions": stress_dims,
        "seed": seed,
        "sample_count": int(array.shape[0]),
        "set_hash": set_hash,
        "usage": "post-search physical re-evaluation only",
        "not_used_for": [
            "search",
            "surrogate_training",
            "candidate_selection",
            "shared_hv_igd_reference_front",
        ],
    }
    return DiagnosticSet(samples=array, rows=rows, context=context)


def serialize_assignment(assignment: Sequence[int]) -> str:
    return json.dumps([int(v) for v in assignment], ensure_ascii=False)


def restore_assignment(serialized: str) -> list[int]:
    values = json.loads(serialized)
    return [int(v) for v in values]


def representative_solution_rows(
    front_rows: Iterable[dict[str, Any]],
    *,
    source_strength: float,
    source_seed: int,
) -> list[dict[str, Any]]:
    """Select minimum-delay, minimum-energy, and normalized knee solutions."""

    rows = [dict(row) for row in front_rows if str(row.get("feasible", True)).lower() in {"true", "1", "yes"}]
    if not rows:
        return []
    points = np.asarray([[float(row["objective_1"]), float(row["objective_2"])] for row in rows], dtype=float)
    front = nondominated_2d_min(points)
    selected: dict[str, dict[str, Any]] = {}

    def find_by_point(point: np.ndarray) -> dict[str, Any]:
        distances = np.linalg.norm(points - point, axis=1)
        return rows[int(np.argmin(distances))]

    selected["minimum-delay"] = min(rows, key=lambda row: (float(row["objective_1"]), float(row["objective_2"])))
    selected["minimum-energy"] = min(rows, key=lambda row: (float(row["objective_2"]), float(row["objective_1"])))
    low = np.min(points, axis=0)
    high = np.max(points, axis=0)
    span = np.maximum(high - low, 1e-12)
    norm = (points - low) / span
    selected["balanced"] = rows[int(np.argmin(np.linalg.norm(norm, axis=1)))]

    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for solution_type, row in selected.items():
        assignment = row.get("assignment") or row.get("decision_vector") or row.get("deployment_vector")
        if isinstance(assignment, str):
            assignment_list = restore_assignment(assignment)
        else:
            assignment_list = [int(v) for v in assignment]
        key = serialize_assignment(assignment_list)
        seen.add(key)
        out.append(
            {
                "solution_type": solution_type,
                "solution_id": row.get("solution_id", solution_type),
                "decision_vector": key,
                "deployment_vector": key,
                "assignment_or_schedule_vector": key,
                "cache_or_resource_vector": "",
                "nominal_delay": float(row.get("nominal_delay", row["objective_1"])),
                "nominal_energy": float(row.get("nominal_energy", row["objective_2"])),
                "constraint_violation": float(row.get("constraint_violation", 0.0)),
                "feasible": True,
                "source_strength": source_strength,
                "source_seed": source_seed,
            }
        )
    return out


def reevaluate_solution(
    problem: SchedulingProblem,
    assignment: Sequence[int],
    diagnostic: DiagnosticSet,
) -> dict[str, Any]:
    delays: list[float] = []
    energies: list[float] = []
    violations: list[float] = []
    by_type: dict[str, list[int]] = {}
    type_totals: dict[str, int] = {}
    type_by_sample = {int(row["diagnostic_sample_id"]): row["diagnostic_set_type"] for row in diagnostic.rows}
    nominal_feasible = False
    for sample_id, xi in enumerate(diagnostic.samples):
        _task_rows, summary = problem.evaluate_mec_solution([int(v) for v in assignment], xi)
        delay = float(summary["total_delay_s"])
        energy = float(summary["total_energy_j"])
        violation = float(summary["total_qos_violation_s"])
        sample_type = type_by_sample[sample_id]
        delays.append(delay)
        energies.append(energy)
        violations.append(violation)
        by_type.setdefault(sample_type, []).append(1 if violation > 1e-12 else 0)
        type_totals[sample_type] = type_totals.get(sample_type, 0) + 1
        if sample_type == "nominal_center":
            nominal_feasible = violation <= 1e-12
    violation_flags = [1 if v > 1e-12 else 0 for v in violations]
    return {
        "mean_delay": float(np.mean(delays)),
        "median_delay": float(np.median(delays)),
        "p90_delay": float(np.percentile(delays, 90)),
        "p95_delay": float(np.percentile(delays, 95)),
        "worst_delay": float(np.max(delays)),
        "mean_energy": float(np.mean(energies)),
        "median_energy": float(np.median(energies)),
        "p90_energy": float(np.percentile(energies, 90)),
        "p95_energy": float(np.percentile(energies, 95)),
        "worst_energy": float(np.max(energies)),
        "empirical_violation_rate": float(np.mean(violation_flags)),
        "diagnostic_lhs_violation_rate": float(np.mean(by_type.get("diagnostic_lhs", [0]))),
        "boundary_stress_violation_rate": float(np.mean(by_type.get("boundary_stress", [0]))),
        "nominal_feasible": bool(nominal_feasible),
        "diagnostic_feasible_ratio": float(1.0 - np.mean(violation_flags)),
    }


def reevaluate_representative_solutions(
    problem: SchedulingProblem,
    solution_rows: Iterable[dict[str, Any]],
    diagnostic: DiagnosticSet,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in solution_rows:
        assignment = restore_assignment(str(row["decision_vector"]))
        metrics = reevaluate_solution(problem, assignment, diagnostic)
        out.append({**row, **metrics, "diagnostic_set_hash": diagnostic.context["set_hash"]})
    return out
