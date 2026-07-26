"""Native 5.4 robust pressure protocol for binary local/edge assignments."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from experiments.belhs_sampling import map_unit_to_bounds, ordinary_lhs_unit, sample_hash
from experiments.common_perturbation_reevaluation import restore_assignment, serialize_assignment
from experiments.feasible_2d_metrics import build_shared_feasible_2d_context, evaluate_feasible_2d_front, extract_feasible_points
from src.problem import SchedulingProblem


NEAR_VIOLATION_TOLERANCE_S = 0.05


@dataclass(frozen=True)
class Native54DiagnosticSet:
    samples: np.ndarray
    rows: list[dict[str, Any]]
    context: dict[str, Any]


def _hash(payload: Any) -> str:
    text = json.dumps(payload, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_native_54_diagnostic_set(
    dimension: int = 20,
    lower_bound: float = -0.2,
    upper_bound: float = 0.2,
    *,
    lhs_count: int = 256,
    seed: int = 314159,
) -> Native54DiagnosticSet:
    if dimension != 20:
        raise ValueError("native 5.4 protocol is frozen for 20-dimensional binary local/edge decisions")
    if lower_bound >= upper_bound:
        raise ValueError("lower_bound must be smaller than upper_bound")

    center = np.full(dimension, (lower_bound + upper_bound) / 2.0, dtype=float)
    rows: list[dict[str, Any]] = []
    samples: list[np.ndarray] = []
    sample_id = 0

    lhs_unit = ordinary_lhs_unit(lhs_count, dimension, np.random.default_rng(seed))
    lhs_samples = map_unit_to_bounds(lhs_unit, lower_bound, upper_bound)
    for vector in lhs_samples:
        samples.append(np.asarray(vector, dtype=float))
        rows.append(
            {
                "diagnostic_set_type": "independent_lhs",
                "diagnostic_sample_id": sample_id,
                "seed": seed,
                "active_dimensions": "",
                "boundary_pattern": "",
                "perturbation_vector": json.dumps([float(v) for v in vector], ensure_ascii=False),
                "source_rule": "ordinary_lhs_independent",
            }
        )
        sample_id += 1

    for dim in range(dimension):
        for value, label in ((lower_bound, "lower"), (upper_bound, "upper")):
            vector = center.copy()
            vector[dim] = value
            samples.append(vector.copy())
            rows.append(
                {
                    "diagnostic_set_type": "one_at_a_time_boundary",
                    "diagnostic_sample_id": sample_id,
                    "seed": seed,
                    "active_dimensions": str(dim),
                    "boundary_pattern": label,
                    "perturbation_vector": json.dumps([float(v) for v in vector], ensure_ascii=False),
                    "source_rule": f"one_at_a_time_{label}_dim_{dim}",
                }
            )
            sample_id += 1

    for first in range(dimension):
        for second in range(first + 1, dimension):
            for first_value, first_label in ((lower_bound, "lower"), (upper_bound, "upper")):
                for second_value, second_label in ((lower_bound, "lower"), (upper_bound, "upper")):
                    vector = center.copy()
                    vector[first] = first_value
                    vector[second] = second_value
                    samples.append(vector.copy())
                    rows.append(
                        {
                            "diagnostic_set_type": "two_at_a_time_boundary",
                            "diagnostic_sample_id": sample_id,
                            "seed": seed,
                            "active_dimensions": f"{first},{second}",
                            "boundary_pattern": f"{first_label}/{second_label}",
                            "perturbation_vector": json.dumps([float(v) for v in vector], ensure_ascii=False),
                            "source_rule": f"two_at_a_time_{first}_{second}_{first_label}_{second_label}",
                        }
                    )
                    sample_id += 1

    samples.append(center.copy())
    rows.append(
        {
            "diagnostic_set_type": "nominal_center",
            "diagnostic_sample_id": sample_id,
            "seed": seed,
            "active_dimensions": "",
            "boundary_pattern": "center",
            "perturbation_vector": json.dumps([float(v) for v in center], ensure_ascii=False),
            "source_rule": "all_zero_center",
        }
    )

    array = np.asarray(samples, dtype=float)
    set_hash = sample_hash(array)
    for row in rows:
        row["set_hash"] = set_hash
    context = {
        "protocol_name": "native_54_robust_pressure_protocol",
        "dimension": dimension,
        "decision_space": "binary local/edge",
        "lower_bound": lower_bound,
        "upper_bound": upper_bound,
        "lhs_count": lhs_count,
        "one_at_a_time_count": 2 * dimension,
        "two_at_a_time_count": 4 * (dimension * (dimension - 1) // 2),
        "center_count": 1,
        "sample_count": int(array.shape[0]),
        "seed": seed,
        "set_hash": set_hash,
        "near_violation_tolerance_s": NEAR_VIOLATION_TOLERANCE_S,
        "usage": "post-search physical re-evaluation only",
        "not_used_for": ["search", "surrogate_training", "candidate_selection", "HV/IGD reference front construction"],
    }
    return Native54DiagnosticSet(samples=array, rows=rows, context=context)


def write_diagnostic_set(output_dir: Path, diagnostic: Native54DiagnosticSet) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "native_54_robust_diagnostic_set.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        fields = list(diagnostic.rows[0])
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(diagnostic.rows)
    (output_dir / "native_54_robust_diagnostic_context.json").write_text(
        json.dumps(diagnostic.context, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def validate_binary_assignment(assignment: Sequence[int], dimension: int = 20) -> list[int]:
    values = [int(v) for v in assignment]
    if len(values) != dimension:
        raise ValueError(f"assignment length must be {dimension}, got {len(values)}")
    if any(value not in (0, 1) for value in values):
        raise ValueError("native 5.4 assignment must be binary local/edge")
    return values


def reevaluate_assignment_by_sample(
    problem: SchedulingProblem,
    assignment: Sequence[int],
    diagnostic: Native54DiagnosticSet,
    *,
    method: str = "unknown",
    seed: int = 0,
    solution_id: str = "0",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    values = validate_binary_assignment(assignment, problem.dimension)
    sample_rows: list[dict[str, Any]] = []
    margins: list[float] = []
    severities: list[float] = []
    delays: list[float] = []
    energies: list[float] = []
    violation_flags: list[int] = []
    by_type: dict[str, list[int]] = {}
    for idx, xi in enumerate(diagnostic.samples):
        task_rows, summary = problem.evaluate_mec_solution(values, xi)
        delay = float(summary["total_delay_s"])
        energy = float(summary["total_energy_j"])
        violation = float(summary["total_qos_violation_s"])
        sample_type = diagnostic.rows[idx]["diagnostic_set_type"]
        task_margins = [float(task["qos_deadline_s"]) - float(task["total_delay_s"]) for task in task_rows]
        min_margin = min(task_margins)
        severity = max(0.0, -min_margin)
        flag = 1 if violation > 1e-12 else 0
        margins.extend(task_margins)
        severities.append(severity)
        delays.append(delay)
        energies.append(energy)
        violation_flags.append(flag)
        by_type.setdefault(sample_type, []).append(flag)
        sample_rows.append(
            {
                "method": method,
                "seed": seed,
                "solution_id": solution_id,
                "diagnostic_sample_id": idx,
                "diagnostic_set_type": sample_type,
                "total_delay_s": delay,
                "total_energy_j": energy,
                "total_qos_violation_s": violation,
                "sample_violation": flag,
                "minimum_qos_margin": min_margin,
                "violation_severity": severity,
                "assignment_hash": _hash(values),
                "diagnostic_set_hash": diagnostic.context["set_hash"],
            }
        )
    margin_arr = np.asarray(margins, dtype=float)
    severity_arr = np.asarray(severities, dtype=float)
    summary = {
        "method": method,
        "seed": seed,
        "solution_id": solution_id,
        "assignment": serialize_assignment(values),
        "assignment_hash": _hash(values),
        "diagnostic_qos_violation_rate": float(np.mean(violation_flags)),
        "lhs_violation_rate": float(np.mean(by_type.get("independent_lhs", [0]))),
        "one_at_a_time_violation_rate": float(np.mean(by_type.get("one_at_a_time_boundary", [0]))),
        "two_at_a_time_violation_rate": float(np.mean(by_type.get("two_at_a_time_boundary", [0]))),
        "minimum_qos_margin": float(np.min(margin_arr)),
        "p05_qos_margin": float(np.percentile(margin_arr, 5)),
        "mean_qos_margin": float(np.mean(margin_arr)),
        "worst_user_qos_margin": float(np.min(margin_arr)),
        "near_violation_ratio": float(np.mean((margin_arr >= 0.0) & (margin_arr <= NEAR_VIOLATION_TOLERANCE_S))),
        "violation_severity_mean": float(np.mean(severity_arr)),
        "violation_severity_max": float(np.max(severity_arr)),
        "common_robust_delay": float(np.max(delays)),
        "common_robust_energy": float(np.max(energies)),
        "common_robust_feasible": bool(np.max(violation_flags) == 0),
        "diagnostic_set_hash": diagnostic.context["set_hash"],
    }
    return sample_rows, summary


def add_common_front_metrics(summary_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for row in summary_rows:
        groups.setdefault((str(row["method"]), int(row["seed"])), []).append(row)
    fronts = {
        key: extract_feasible_points(
            [
                {
                    "delay": row["common_robust_delay"],
                    "energy": row["common_robust_energy"],
                    "constraint_violation": 0.0 if row["common_robust_feasible"] else 1.0,
                    "feasible": row["common_robust_feasible"],
                }
                for row in rows
            ],
            delay_key="delay",
            energy_key="energy",
            constraint_key="constraint_violation",
        )
        for key, rows in groups.items()
    }
    context = build_shared_feasible_2d_context(fronts.values())
    out = []
    for row in summary_rows:
        front = fronts[(str(row["method"]), int(row["seed"]))]
        metrics = evaluate_feasible_2d_front(front, context)
        out.append(
            {
                **row,
                "common_robust_exact_2d_hv": metrics["feasible_exact_2d_HV"],
                "common_robust_2d_igd": metrics["feasible_2d_IGD"],
                "common_metric_reference_front_hash": context.reference_front_hash,
            }
        )
    return out


def load_assignment_from_row(row: dict[str, str]) -> list[int]:
    for key in ("decision_vector", "assignment", "offloading", "deployment"):
        if row.get(key):
            return restore_assignment(row[key])
    raise ValueError("row does not contain an assignment field")
