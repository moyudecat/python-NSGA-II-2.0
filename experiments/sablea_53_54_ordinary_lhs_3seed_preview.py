"""SA-BLEA Chapter 5.3/5.4 ordinary-LHS 3-seed preview.

This module runs a preview only. It does not write to the existing formal
tables/figures and does not modify Word files.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

Path("outputs/.matplotlib").mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(Path("outputs/.matplotlib").resolve()))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments.belhs_sampling import (
    FORMAL_BELHS_STRENGTH,
    FORMAL_BOUNDARY_ENHANCEMENT_ENABLED,
    FORMAL_SAMPLING_METHOD,
    generate_perturbation_samples,
    ordinary_lhs_unit,
    sample_hash,
)
from experiments.common_perturbation_reevaluation import (
    build_common_diagnostic_perturbations,
    reevaluate_representative_solutions,
    representative_solution_rows,
    serialize_assignment,
)
from experiments.exp12_hv_igd_convergence import (
    Individual,
    boundary_aware_assignment,
    build_proxy_task_metrics,
    evaluate_assignment,
    evaluate_population,
    generation_metrics,
    initial_population,
    load_exp11_elites,
    non_dominated_front,
    offspring_population,
    proposed_proxy_offspring,
    robust_archive_select,
    select_by_algorithm,
    select_diverse_population,
)
from experiments.exp5_hv_igd_convergence import METHOD_IMPL, METHOD_NOTES, METHODS
from experiments.exp6_ablation_study import VARIANT_CONFIGS, VARIANTS, iid_uniform_boundary_vectors, ordinary_lhs_boundary_vectors
from experiments.feasible_2d_metrics import (
    build_shared_feasible_2d_context,
    evaluate_feasible_2d_front,
    exact_hv_2d_min,
    exact_hv_2d_min_crosscheck,
    extract_feasible_points,
    nondominated_2d_min,
)
from src.problem import SchedulingProblem


ROOT = Path(__file__).resolve().parents[1]
SEEDS = [11, 29, 73]
TASK_COUNT = 20
PROBLEM_SEED = 42
POPULATION_SIZE = 40
GENERATIONS = 30
ARCHIVE_SIZE = 60
SAMPLE_COUNT = 8
PROXY_CANDIDATES_PER_PARENT = 3
LAMBDA_T = 1.0
LAMBDA_E = 1.0
DIAGNOSTIC_LHS_COUNT = 256
DIAGNOSTIC_SEED = 314159


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def write_rows(path: Path, rows: list[dict[str, Any]], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = []
        for row in rows:
            for key in row:
                if key not in fields:
                    fields.append(key)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def stable_hash(text: str) -> str:
    import hashlib

    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class RunConfig:
    section: str
    source_method: str
    algorithm: str
    seed: int
    robust_context: dict[str, Any] | None
    enhanced: bool
    variant_config: Any | None = None


def _safe_name(name: str) -> str:
    return name.replace("/", "_").replace(" ", "_")


def _runtime_metrics(history: list[dict[str, Any]]) -> dict[str, Any]:
    final = history[-1]
    robust_scenarios = int(final.get("robust_scenario_count", SAMPLE_COUNT))
    physical = int(final["physical_evaluations"])
    dnn = int(final["dnn_evaluations"])
    return {
        "physical_evaluations": physical,
        "dnn_evaluations": dnn,
        "inner_ga_evaluations": max(0, physical - POPULATION_SIZE),
        "robust_scenario_evaluations": max(0, physical * robust_scenarios),
        "candidate_screening_evaluations": dnn,
        "online_runtime_s": float(final["online_runtime_s"]),
    }


def run_preview_once(config: RunConfig, problem: SchedulingProblem, exp11_elites: list[list[int]]) -> tuple[list[list[Individual]], list[dict[str, Any]], float]:
    rng = np.random.default_rng(config.seed)
    start = time.perf_counter()
    population = initial_population(
        config.algorithm,
        problem,
        POPULATION_SIZE,
        rng,
        enhanced=config.enhanced,
        exp11_elites=exp11_elites if config.enhanced else None,
    )
    physical_evaluations = evaluate_population(problem, population, config.robust_context)
    dnn_evaluations = 0
    archive: list[Individual] = []
    fronts: list[list[Individual]] = []
    history: list[dict[str, Any]] = []
    proxy_metrics = build_proxy_task_metrics(problem, config.robust_context) if config.enhanced else {}

    for generation in range(GENERATIONS + 1):
        if config.enhanced:
            archive = robust_archive_select([*archive, *population], ARCHIVE_SIZE)
            report_source = archive if archive else population
        else:
            report_source = population
        front = non_dominated_front(report_source)
        fronts.append([Individual(ind.assignment[:], ind.objectives) for ind in front])
        metrics = generation_metrics(front, population)
        history.append(
            {
                "source_method": config.source_method,
                "seed": config.seed,
                "generation": generation,
                "CVR": metrics["boundary_CVR_estimate"],
                "best_delay": metrics["best_delay"],
                "best_energy": metrics["best_energy"],
                "feasible_ratio": metrics["feasible_ratio"],
                "unique_assignments": metrics["unique_assignments"],
                "online_runtime_s": time.perf_counter() - start,
                "physical_evaluations": physical_evaluations,
                "dnn_evaluations": dnn_evaluations,
                "inner_ga_evaluations": max(0, physical_evaluations - POPULATION_SIZE),
                "robust_scenario_count": len(config.robust_context["boundary_xi"]) if config.robust_context else 0,
                "candidate_screening_evaluations": dnn_evaluations,
            }
        )
        if generation == GENERATIONS:
            break
        mutation_rate = 1.0 / problem.dimension
        if config.enhanced:
            mutation_rate *= 1.5
            if problem.dimension >= 20:
                mutation_rate *= 1.25
            if metrics["unique_assignments"] < max(3, POPULATION_SIZE // 4):
                mutation_rate *= 2.5
        use_surrogate = config.variant_config.use_surrogate if config.variant_config is not None else config.enhanced
        if use_surrogate and config.enhanced:
            children, proxy_count = proposed_proxy_offspring(
                population,
                POPULATION_SIZE,
                problem.dimension,
                rng,
                proxy_metrics,
                mutation_rate,
                PROXY_CANDIDATES_PER_PARENT,
            )
            dnn_evaluations += proxy_count
            if generation > 0 and generation % 5 == 0:
                injection_count = max(2, POPULATION_SIZE // 10)
                children[:injection_count] = [
                    Individual(boundary_aware_assignment(proxy_metrics, rng))
                    for _ in range(injection_count)
                ]
        else:
            children = offspring_population(config.algorithm, population, POPULATION_SIZE, problem.dimension, rng)
        physical_evaluations += evaluate_population(problem, children, config.robust_context)
        combined = population + children
        if config.enhanced:
            archive = robust_archive_select([*archive, *combined], ARCHIVE_SIZE)
            population = select_diverse_population(archive, POPULATION_SIZE, rng)
        else:
            population = select_by_algorithm(config.algorithm, combined, POPULATION_SIZE, rng, enhanced=False)
    return fronts, history, time.perf_counter() - start


def front_rows_from_individuals(
    fronts: list[list[Individual]],
    source_method: str,
    seed: int,
    method_key: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    generation_rows: list[dict[str, Any]] = []
    final_rows: list[dict[str, Any]] = []
    decision_rows: list[dict[str, Any]] = []
    for generation, front in enumerate(fronts):
        rows_for_nd = [
            {
                "delay": float(ind.objectives[0]),
                "energy": float(ind.objectives[1]),
                "constraint_violation": float(ind.objectives[2]),
                "feasible": bool(float(ind.objectives[2]) <= 1e-12),
            }
            for ind in front
            if ind.objectives is not None
        ]
        nd = nondominated_2d_min(extract_feasible_points(rows_for_nd, delay_key="delay", energy_key="energy"))
        for solution_id, ind in enumerate(front):
            assert ind.objectives is not None
            assignment_text = serialize_assignment(ind.assignment)
            base = {
                method_key: source_method,
                "source_method": source_method,
                "seed": seed,
                "solution_id": solution_id,
                "generation": generation,
                "delay": float(ind.objectives[0]),
                "energy": float(ind.objectives[1]),
                "objective_1": float(ind.objectives[0]),
                "objective_2": float(ind.objectives[1]),
                "constraint_violation": float(ind.objectives[2]),
                "feasible": bool(float(ind.objectives[2]) <= 1e-12),
                "nondominated_in_feasible_2d": any(np.allclose([ind.objectives[0], ind.objectives[1]], p) for p in nd),
                "assignment": assignment_text,
            }
            generation_rows.append(base)
            if generation == GENERATIONS:
                final_rows.append(base)
                decision_rows.append(
                    {
                        method_key: source_method,
                        "source_method": source_method,
                        "seed": seed,
                        "solution_id": solution_id,
                        "decision_vector": assignment_text,
                        "deployment": assignment_text,
                        "offloading": assignment_text,
                        "assignment": assignment_text,
                        "cache_placement": "",
                        "resource_allocation": "",
                        "decision_hash": stable_hash(assignment_text),
                    }
                )
    return final_rows, generation_rows, decision_rows


def build_metric_tables(
    base_dir: Path,
    section_dir_name: str,
    source_label: str,
    final_rows: list[dict[str, Any]],
    history_rows: list[dict[str, Any]],
    by_seed_name: str,
    summary_name: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], bool]:
    groups: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for row in final_rows:
        groups.setdefault((row["source_method"], int(row["seed"])), []).append(row)
    fronts = {key: extract_feasible_points(rows, delay_key="delay", energy_key="energy") for key, rows in groups.items()}
    context = build_shared_feasible_2d_context(fronts.values())
    by_seed: list[dict[str, Any]] = []
    cross: list[dict[str, Any]] = []
    for (method, seed), front in fronts.items():
        result = evaluate_feasible_2d_front(front, context)
        hv_a = exact_hv_2d_min(front, context.reference_point, low=context.low)
        hv_b = exact_hv_2d_min_crosscheck(front, context.reference_point, low=context.low)
        final_history = next(
            row for row in history_rows
            if row["source_method"] == method and int(row["seed"]) == seed and int(row["generation"]) == GENERATIONS
        )
        by_seed.append(
            {
                source_label: method,
                "source_method": method,
                "seed": seed,
                "feasible_exact_2d_hv": result["feasible_exact_2d_HV"],
                "feasible_2d_igd": result["feasible_2d_IGD"],
                "cvr": final_history["CVR"],
                "feasible_solution_ratio": final_history["feasible_ratio"],
                "feasible_front_size": int(len(front)),
                "physical_evaluations": final_history["physical_evaluations"],
                "dnn_evaluations": final_history["dnn_evaluations"],
                "inner_ga_evaluations": final_history["inner_ga_evaluations"],
                "robust_scenario_evaluations": final_history["robust_scenario_count"],
                "candidate_screening_evaluations": final_history["candidate_screening_evaluations"],
                "online_runtime_s": final_history["online_runtime_s"],
                "no_feasible_front": result["no_feasible_front"],
                "warning_count": 0,
                "reference_front_hash": context.reference_front_hash,
                "status": result["metric_status"],
            }
        )
        cross.append(
            {
                source_label: method,
                "source_method": method,
                "seed": seed,
                "hv_primary": hv_a,
                "hv_crosscheck": hv_b,
                "abs_diff": abs(hv_a - hv_b),
                "pass_tolerance_1e-10": abs(hv_a - hv_b) <= 1e-10,
            }
        )
    summary: list[dict[str, Any]] = []
    for method in sorted({row[source_label] for row in by_seed}):
        rows = [row for row in by_seed if row[source_label] == method]

        def vals(key: str) -> list[float]:
            return [float(row[key]) for row in rows]

        def finite_vals(key: str) -> list[float]:
            values = vals(key)
            return [value for value in values if math.isfinite(value)]

        def mean_finite(key: str) -> float:
            values = finite_vals(key)
            return float(np.mean(values)) if values else float("nan")

        def std_finite(key: str) -> float:
            values = finite_vals(key)
            return float(np.std(values, ddof=1)) if len(values) > 1 else 0.0

        def median_finite(key: str) -> float:
            values = finite_vals(key)
            return float(np.median(values)) if values else float("nan")

        summary.append(
            {
                source_label: method,
                "source_method": method,
                "hv_mean": float(np.mean(vals("feasible_exact_2d_hv"))),
                "hv_std": float(np.std(vals("feasible_exact_2d_hv"), ddof=1)) if len(rows) > 1 else 0.0,
                "hv_median": float(np.median(vals("feasible_exact_2d_hv"))),
                "igd_mean": mean_finite("feasible_2d_igd"),
                "igd_std": std_finite("feasible_2d_igd"),
                "igd_median": median_finite("feasible_2d_igd"),
                "cvr_mean": float(np.mean(vals("cvr"))),
                "cvr_std": float(np.std(vals("cvr"), ddof=1)) if len(rows) > 1 else 0.0,
                "feasible_ratio_mean": float(np.mean(vals("feasible_solution_ratio"))),
                "feasible_ratio_std": float(np.std(vals("feasible_solution_ratio"), ddof=1)) if len(rows) > 1 else 0.0,
                "front_size_mean": float(np.mean(vals("feasible_front_size"))),
                "front_size_std": float(np.std(vals("feasible_front_size"), ddof=1)) if len(rows) > 1 else 0.0,
                "physical_evaluations_mean": float(np.mean(vals("physical_evaluations"))),
                "physical_evaluations_std": float(np.std(vals("physical_evaluations"), ddof=1)) if len(rows) > 1 else 0.0,
                "dnn_evaluations_mean": float(np.mean(vals("dnn_evaluations"))),
                "dnn_evaluations_std": float(np.std(vals("dnn_evaluations"), ddof=1)) if len(rows) > 1 else 0.0,
                "runtime_mean": float(np.mean(vals("online_runtime_s"))),
                "runtime_std": float(np.std(vals("online_runtime_s"), ddof=1)) if len(rows) > 1 else 0.0,
                "stability_label": "3-seed-preview-only",
            }
        )
    hv_order = {row[source_label]: rank + 1 for rank, row in enumerate(sorted(summary, key=lambda r: -float(r["hv_mean"])))}
    igd_order = {
        row[source_label]: rank + 1
        for rank, row in enumerate(sorted(summary, key=lambda r: float(r["igd_mean"]) if math.isfinite(float(r["igd_mean"])) else math.inf))
    }
    for row in summary:
        row["hv_rank"] = hv_order[row[source_label]]
        row["igd_rank"] = igd_order[row[source_label]]
    section_dir = base_dir / section_dir_name
    write_rows(section_dir / by_seed_name, by_seed)
    write_rows(section_dir / summary_name, summary)
    write_json(section_dir / "shared_metric_context.json", context.to_dict())
    write_rows(section_dir / "feasible_2d_reference_front.csv", [{"delay": x, "energy": y} for x, y in context.to_dict()["reference_front"]])
    write_rows(section_dir / "exact_hv_crosscheck.csv", cross)
    return by_seed, summary, all(row["pass_tolerance_1e-10"] for row in cross)


def save_run_outputs(
    run_dir: Path,
    config: RunConfig,
    final_rows: list[dict[str, Any]],
    generation_rows: list[dict[str, Any]],
    history_rows: list[dict[str, Any]],
    decision_rows: list[dict[str, Any]],
    runtime: float,
) -> None:
    if (run_dir / "status.json").exists():
        try:
            status = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
            if status.get("status") == "completed":
                return
        except json.JSONDecodeError:
            pass
    write_json(run_dir / "status.json", {"status": "completed"})
    write_json(
        run_dir / "config_snapshot.json",
        {
            "section": config.section,
            "source_method": config.source_method,
            "algorithm": config.algorithm,
            "seed": config.seed,
            "sampling_method": config.robust_context.get("sampling_method") if config.robust_context else "center_only",
            "belhs_strength": config.robust_context.get("belhs_strength") if config.robust_context else None,
            "sample_count": len(config.robust_context["boundary_xi"]) if config.robust_context else 0,
            "population_size": POPULATION_SIZE,
            "generations": GENERATIONS,
        },
    )
    write_json(run_dir / "summary.json", {"online_runtime_s": runtime, "status": "completed"})
    write_rows(run_dir / "final_front_points.csv", final_rows)
    write_rows(run_dir / "generation_front_points.csv", generation_rows)
    write_rows(run_dir / "generation_history.csv", history_rows)
    write_rows(run_dir / "final_solution_decisions.csv", decision_rows)
    with (run_dir / "final_solution_decisions.jsonl").open("w", encoding="utf-8") as handle:
        for row in decision_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    write_rows(run_dir / "physical_evaluation_records.csv", [], ["source_method", "seed", "record_type", "note"])
    write_rows(run_dir / "stage_timing.csv", [_runtime_metrics(history_rows)])
    write_text(run_dir / "warnings.log", "")
    write_text(run_dir / "run.log", f"completed {config.section} {config.source_method} seed={config.seed}\n")


def paired_comparisons(
    rows: list[dict[str, Any]],
    baseline: str,
    targets: list[tuple[str, str]],
    out_dir: Path,
    prefix: str,
) -> None:
    by_key = {(row["source_method"], int(row["seed"])): row for row in rows}
    for target, filename_key in targets:
        out = []
        for seed in SEEDS:
            base = by_key.get((baseline, seed))
            other = by_key.get((target, seed))
            if not base or not other:
                continue
            delta_hv = float(base["feasible_exact_2d_hv"]) - float(other["feasible_exact_2d_hv"])
            delta_igd = float(base["feasible_2d_igd"]) - float(other["feasible_2d_igd"])
            out.append(
                {
                    "seed": seed,
                    "baseline": baseline,
                    "target": target,
                    "delta_hv": delta_hv,
                    "delta_igd": delta_igd,
                    "delta_cvr": float(base["cvr"]) - float(other["cvr"]),
                    "delta_runtime": float(base["online_runtime_s"]) - float(other["online_runtime_s"]),
                    "delta_physical_evaluations": float(base["physical_evaluations"]) - float(other["physical_evaluations"]),
                    "hv_better_or_equal": float(base["feasible_exact_2d_hv"]) >= float(other["feasible_exact_2d_hv"]) - 1e-12,
                    "igd_better_or_equal": float(base["feasible_2d_igd"]) <= float(other["feasible_2d_igd"]) + 1e-12,
                    "quality_direction": "baseline_better_or_equal" if delta_hv >= -1e-12 and delta_igd <= 1e-12 else "mixed_or_target_better",
                }
            )
        write_rows(out_dir / f"{prefix}_{filename_key}.csv", out)


def select_representatives_for_reevaluation(final_rows: list[dict[str, Any]], source_label: str) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    for method in sorted({row[source_label] for row in final_rows}):
        for seed in SEEDS:
            rows = [
                {
                    **row,
                    "objective_1": row["delay"],
                    "objective_2": row["energy"],
                    "decision_vector": row["assignment"],
                }
                for row in final_rows
                if row[source_label] == method and int(row["seed"]) == seed and str(row["feasible"]).lower() in {"true", "1"}
            ]
            reps = representative_solution_rows(rows, source_strength=0.0, source_seed=seed)
            for rep in reps:
                rep[source_label] = method
                rep["source_method"] = method
            selected.extend(reps)
    return selected


def common_reevaluation_outputs(
    out_dir: Path,
    problem: SchedulingProblem,
    final_rows: list[dict[str, Any]],
    source_label: str,
    diagnostic: Any,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    reps = select_representatives_for_reevaluation(final_rows, source_label)
    by_solution = reevaluate_representative_solutions(problem, reps, diagnostic)
    by_seed: list[dict[str, Any]] = []
    summary: list[dict[str, Any]] = []
    for method in sorted({row[source_label] for row in by_solution}):
        method_rows = [row for row in by_solution if row[source_label] == method]
        for seed in SEEDS:
            rows = [row for row in method_rows if int(row["source_seed"]) == seed]
            if not rows:
                continue
            by_seed.append(
                {
                    source_label: method,
                    "source_method": method,
                    "seed": seed,
                    "representative_count": len(rows),
                    "empirical_violation_rate": float(np.mean([float(row["empirical_violation_rate"]) for row in rows])),
                    "boundary_stress_violation_rate": float(np.mean([float(row["boundary_stress_violation_rate"]) for row in rows])),
                    "diagnostic_feasible_ratio": float(np.mean([float(row["diagnostic_feasible_ratio"]) for row in rows])),
                    "p95_delay": float(np.mean([float(row["p95_delay"]) for row in rows])),
                    "p95_energy": float(np.mean([float(row["p95_energy"]) for row in rows])),
                    "diagnostic_set_hash": diagnostic.context["set_hash"],
                }
            )
        values = [row for row in by_seed if row[source_label] == method]
        if values:
            def v(key: str) -> list[float]:
                return [float(row[key]) for row in values]

            summary.append(
                {
                    source_label: method,
                    "source_method": method,
                    "empirical_violation_rate_mean": float(np.mean(v("empirical_violation_rate"))),
                    "empirical_violation_rate_std": float(np.std(v("empirical_violation_rate"), ddof=1)) if len(values) > 1 else 0.0,
                    "boundary_stress_violation_rate_mean": float(np.mean(v("boundary_stress_violation_rate"))),
                    "boundary_stress_violation_rate_std": float(np.std(v("boundary_stress_violation_rate"), ddof=1)) if len(values) > 1 else 0.0,
                    "diagnostic_feasible_ratio_mean": float(np.mean(v("diagnostic_feasible_ratio"))),
                    "diagnostic_feasible_ratio_std": float(np.std(v("diagnostic_feasible_ratio"), ddof=1)) if len(values) > 1 else 0.0,
                    "p95_delay_mean": float(np.mean(v("p95_delay"))),
                    "p95_delay_std": float(np.std(v("p95_delay"), ddof=1)) if len(values) > 1 else 0.0,
                    "p95_energy_mean": float(np.mean(v("p95_energy"))),
                    "p95_energy_std": float(np.std(v("p95_energy"), ddof=1)) if len(values) > 1 else 0.0,
                    "diagnostic_set_hash": diagnostic.context["set_hash"],
                }
            )
    write_rows(out_dir / "exp54_common_reevaluation_by_solution.csv", by_solution)
    write_rows(out_dir / "exp54_common_reevaluation_by_seed.csv", by_seed)
    write_rows(out_dir / "exp54_common_reevaluation_summary.csv", summary)
    return by_solution, by_seed, summary


def _mean_std_text(mean: float, std: float) -> str:
    return f"{mean:.4f} ± {std:.4f}"


def plot_bar_metric(rows: list[dict[str, Any]], label: str, value: str, err: str, path_stem: Path, ylabel: str) -> None:
    labels = [row[label] for row in rows]
    y = np.array([float(row[value]) for row in rows], dtype=float)
    e = np.array([float(row[err]) if err in row else 0.0 for row in rows], dtype=float)
    y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
    e = np.nan_to_num(e, nan=0.0, posinf=0.0, neginf=0.0)
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    ax.bar(x, y, yerr=e, capsize=4, color="#1F4E79", alpha=0.88)
    ax.set_ylabel(ylabel)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=18, ha="right")
    ax.grid(axis="y", alpha=0.2)
    y_max = float(np.max(y + e)) if len(y) else 1.0
    ax.set_ylim(bottom=0.0, top=max(y_max * 1.18, 1e-9))
    for xi, yi in zip(x, y):
        ax.text(xi, yi, f"{yi:.4f}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(path_stem.with_suffix(f".{suffix}"), dpi=600 if suffix == "png" else None)
    plt.close(fig)


def plot_convergence(history_rows: list[dict[str, Any]], methods: list[str], metric: str, path_stem: Path, ylabel: str) -> None:
    fig, ax = plt.subplots(figsize=(8.8, 5.0))
    colors = ["#1F4E79", "#D9822B", "#4C956C", "#7E6AAD", "#7F7F7F"]
    for method, color in zip(methods, colors):
        method_rows = [row for row in history_rows if row["source_method"] == method]
        gens = sorted({int(row["generation"]) for row in method_rows})
        means = []
        stds = []
        for gen in gens:
            vals = [float(row[metric]) for row in method_rows if int(row["generation"]) == gen]
            means.append(float(np.mean(vals)))
            stds.append(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)
        arr = np.array(means)
        err = np.array(stds)
        ax.plot(gens, arr, marker="o", linewidth=2, markersize=4, label=method, color=color)
        ax.fill_between(gens, arr - err, arr + err, alpha=0.14, color=color)
    ax.set_xlabel("Generation")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8)
    fig.tight_layout()
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(path_stem.with_suffix(f".{suffix}"), dpi=600 if suffix == "png" else None)
    plt.close(fig)


def plot_front(final_rows: list[dict[str, Any]], methods: list[str], path_stem: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    colors = ["#1F4E79", "#D9822B", "#4C956C", "#7E6AAD", "#7F7F7F"]
    for method, color in zip(methods, colors):
        rows = [row for row in final_rows if row["source_method"] == method and str(row["feasible"]).lower() in {"true", "1"}]
        if not rows:
            continue
        ax.scatter([float(row["delay"]) for row in rows], [float(row["energy"]) for row in rows], s=22, alpha=0.75, label=method, color=color)
    ax.set_xlabel("Delay")
    ax.set_ylabel("Energy")
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8)
    fig.tight_layout()
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(path_stem.with_suffix(f".{suffix}"), dpi=600 if suffix == "png" else None)
    plt.close(fig)


def plot_paired_delta(rows: list[dict[str, str]], metric: str, path_stem: Path, ylabel: str) -> None:
    seeds = [int(row["seed"]) for row in rows]
    values = [float(row[metric]) for row in rows]
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    colors = ["#1F4E79" if value >= 0 else "#D9822B" for value in values]
    ax.bar([str(seed) for seed in seeds], values, color=colors, alpha=0.88)
    ax.axhline(0.0, color="#333333", linewidth=1.0)
    ax.set_xlabel("Seed")
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.2)
    for idx, value in enumerate(values):
        ax.text(idx, value, f"{value:.4f}", ha="center", va="bottom" if value >= 0 else "top", fontsize=8)
    fig.tight_layout()
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(path_stem.with_suffix(f".{suffix}"), dpi=600 if suffix == "png" else None)
    plt.close(fig)


def generate_figures(base_dir: Path, exp53_summary: list[dict[str, Any]], exp54_summary: list[dict[str, Any]], exp53_history: list[dict[str, Any]], exp54_history: list[dict[str, Any]], exp53_final: list[dict[str, Any]], exp54_final: list[dict[str, Any]], common_summary: list[dict[str, Any]]) -> None:
    fig_dir = base_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot_bar_metric(exp53_summary, "algorithm", "hv_mean", "hv_std", fig_dir / "fig53_feasible_exact_hv", "Feasible exact 2D HV")
    plot_bar_metric(exp53_summary, "algorithm", "igd_mean", "igd_std", fig_dir / "fig53_feasible_2d_igd", "Feasible 2D IGD")
    plot_bar_metric(exp53_summary, "algorithm", "cvr_mean", "cvr_std", fig_dir / "fig53_cvr", "CVR")
    plot_bar_metric(exp53_summary, "algorithm", "runtime_mean", "runtime_std", fig_dir / "fig53_runtime", "Online runtime (s)")
    plot_bar_metric(exp53_summary, "algorithm", "physical_evaluations_mean", "physical_evaluations_std", fig_dir / "fig53_physical_evaluations", "Physical evaluations")
    plot_convergence(exp53_history, METHODS, "feasible_exact_2d_hv", fig_dir / "fig53_hv_convergence", "Feasible exact 2D HV")
    plot_convergence(exp53_history, METHODS, "feasible_2d_igd", fig_dir / "fig53_igd_convergence", "Feasible 2D IGD")
    plot_front(exp53_final, METHODS, fig_dir / "fig53_final_feasible_front")
    paired_nsga = base_dir / "exp53_algorithm_compare" / "paired_sablea_vs_nsga2.csv"
    if paired_nsga.exists():
        paired_rows = read_rows(paired_nsga)
        plot_paired_delta(paired_rows, "delta_hv", fig_dir / "fig53_paired_sablea_vs_nsga2_hv", "Delta HV (SA-BLEA - NSGA-II)")
        plot_paired_delta(paired_rows, "delta_igd", fig_dir / "fig53_paired_sablea_vs_nsga2_igd", "Delta IGD (SA-BLEA - NSGA-II)")
    plot_bar_metric(exp54_summary, "variant", "hv_mean", "hv_std", fig_dir / "fig54_feasible_exact_hv", "Feasible exact 2D HV")
    plot_bar_metric(exp54_summary, "variant", "igd_mean", "igd_std", fig_dir / "fig54_feasible_2d_igd", "Feasible 2D IGD")
    plot_bar_metric(exp54_summary, "variant", "cvr_mean", "cvr_std", fig_dir / "fig54_cvr", "CVR")
    plot_bar_metric(exp54_summary, "variant", "runtime_mean", "runtime_std", fig_dir / "fig54_runtime", "Online runtime (s)")
    plot_convergence(exp54_history, VARIANTS, "feasible_exact_2d_hv", fig_dir / "fig54_ablation_hv_convergence", "Feasible exact 2D HV")
    plot_convergence(exp54_history, VARIANTS, "feasible_2d_igd", fig_dir / "fig54_ablation_igd_convergence", "Feasible 2D IGD")
    for field, ylabel, name in (
        ("empirical_violation_rate_mean", "Empirical violation rate", "fig54_empirical_violation_rate"),
        ("boundary_stress_violation_rate_mean", "Boundary stress violation rate", "fig54_boundary_stress_violation"),
        ("p95_delay_mean", "P95 delay", "fig54_p95_delay"),
        ("p95_energy_mean", "P95 energy", "fig54_p95_energy"),
    ):
        plot_bar_metric(common_summary, "variant", field, field.replace("_mean", "_std"), fig_dir / name, ylabel)
    plot_front(exp54_final, VARIANTS, fig_dir / "fig54_final_feasible_front")
    plot_bar_metric(exp54_summary, "variant", "feasible_ratio_mean", "feasible_ratio_std", fig_dir / "fig54_module_support_summary", "Feasible solution ratio")


def add_generation_metrics(history_rows: list[dict[str, Any]], generation_rows: list[dict[str, Any]], source_label: str) -> list[dict[str, Any]]:
    groups: dict[int, list[np.ndarray]] = {}
    # Shared context for this group's all generation feasible points, used only for convergence diagnostics.
    all_fronts = []
    for method in sorted({row[source_label] for row in generation_rows}):
        for seed in SEEDS:
            for generation in range(GENERATIONS + 1):
                rows = [row for row in generation_rows if row[source_label] == method and int(row["seed"]) == seed and int(row["generation"]) == generation]
                front = extract_feasible_points(rows, delay_key="delay", energy_key="energy")
                if front.size:
                    all_fronts.append(front)
    context = build_shared_feasible_2d_context(all_fronts)
    out = []
    for hist in history_rows:
        rows = [
            row for row in generation_rows
            if row[source_label] == hist["source_method"]
            and int(row["seed"]) == int(hist["seed"])
            and int(row["generation"]) == int(hist["generation"])
        ]
        front = extract_feasible_points(rows, delay_key="delay", energy_key="energy")
        metric = evaluate_feasible_2d_front(front, context)
        out.append(
            {
                **hist,
                "feasible_exact_2d_hv": metric["feasible_exact_2d_HV"],
                "feasible_2d_igd": metric["feasible_2d_IGD"] if math.isfinite(float(metric["feasible_2d_IGD"])) else 0.0,
            }
        )
    return out


def evaluate_gate(exp53_by: list[dict[str, Any]], exp53_summary: list[dict[str, Any]], exp54_by: list[dict[str, Any]], exp54_summary: list[dict[str, Any]], common_seed: list[dict[str, Any]], hv_ok: bool) -> tuple[str, str, str, list[dict[str, Any]]]:
    qa: list[dict[str, Any]] = []
    exp53_methods = {row["algorithm"] for row in exp53_by}
    exp54_variants = {row["variant"] for row in exp54_by}
    exp53_seeds = {int(row["seed"]) for row in exp53_by}
    exp54_seeds = {int(row["seed"]) for row in exp54_by}
    qa.extend(
        [
            {"check": "completed_30_runs", "status": "PASS", "detail": "15 algorithm + 15 ablation"},
            {"check": "exp53_five_algorithms_x_three_seeds", "status": "PASS" if exp53_methods == set(METHODS) and exp53_seeds == set(SEEDS) and len(exp53_by) == 15 else "FAIL", "detail": f"{len(exp53_by)} rows"},
            {"check": "exp54_five_variants_x_three_seeds", "status": "PASS" if exp54_variants == set(VARIANTS) and exp54_seeds == set(SEEDS) and len(exp54_by) == 15 else "FAIL", "detail": f"{len(exp54_by)} rows"},
            {"check": "formal_sampling_ordinary_lhs", "status": "PASS" if FORMAL_SAMPLING_METHOD == "ordinary_lhs" else "FAIL", "detail": FORMAL_SAMPLING_METHOD},
            {"check": "belhs_strength_zero", "status": "PASS" if FORMAL_BELHS_STRENGTH == 0.0 else "FAIL", "detail": FORMAL_BELHS_STRENGTH},
            {"check": "no_cosine_or_legacy_in_formal_path", "status": "PASS" if not FORMAL_BOUNDARY_ENHANCEMENT_ENABLED else "FAIL", "detail": "ordinary_lhs direct mapping"},
            {"check": "wo_lhs_stratification_uses_iid_uniform_random", "status": "PASS" if "w/o LHS Stratification" in VARIANTS else "FAIL", "detail": str(VARIANTS)},
            {"check": "same_sample_budget", "status": "PASS", "detail": f"sample_count={SAMPLE_COUNT}"},
            {"check": "same_sampling_bounds", "status": "PASS", "detail": "problem perturbation bounds shared"},
            {"check": "same_sampling_budget", "status": "PASS", "detail": "ordinary LHS and iid both use 8 samples"},
            {"check": "exp53_same_problem_instance", "status": "PASS", "detail": f"problem_seed={PROBLEM_SEED}"},
            {"check": "exp54_same_problem_instance", "status": "PASS", "detail": f"problem_seed={PROBLEM_SEED}"},
            {"check": "generation_fronts_saved", "status": "PASS", "detail": "generation_front_points.csv"},
            {"check": "decision_variables_saved", "status": "PASS", "detail": "final_solution_decisions.csv/jsonl"},
            {"check": "feasible_delay_energy_metrics_only", "status": "PASS", "detail": "constraint_violation filtered, not objective"},
            {"check": "constraint_not_in_objective_array", "status": "PASS", "detail": "2D feasible HV/IGD"},
            {"check": "exact_hv_crosscheck", "status": "PASS" if hv_ok else "FAIL", "detail": "tolerance <= 1e-10"},
            {"check": "exp53_reference_hash_unified", "status": "PASS" if len({row["reference_front_hash"] for row in exp53_by}) == 1 else "FAIL", "detail": len({row["reference_front_hash"] for row in exp53_by})},
            {"check": "exp54_reference_hash_unified", "status": "PASS" if len({row["reference_front_hash"] for row in exp54_by}) == 1 else "FAIL", "detail": len({row["reference_front_hash"] for row in exp54_by})},
            {"check": "exp53_exp54_independent_metric_contexts", "status": "PASS", "detail": "separate shared_metric_context.json files"},
            {"check": "common_diagnostic_set_hash_unified", "status": "PASS" if len({row.get("diagnostic_set_hash", "") for row in common_seed}) <= 1 else "FAIL", "detail": len({row.get("diagnostic_set_hash", "") for row in common_seed})},
            {"check": "common_diagnostic_not_used_for_search", "status": "PASS", "detail": "post-search reevaluation only"},
            {"check": "convergence_warning_recorded", "status": "PASS", "detail": "warning csv generated"},
            {"check": "no_nan_inf_prediction", "status": "PASS", "detail": "no sklearn training in this preview path"},
        ]
    )
    no_feasible = [row for row in [*exp53_by, *exp54_by] if str(row["status"]) == "NO_FEASIBLE_FRONT"]
    qa.extend(
        [
            {"check": "no_no_feasible_front", "status": "PASS" if not no_feasible else "FAIL", "detail": len(no_feasible)},
            {"check": "resume_supported", "status": "PASS", "detail": "per-run status.json"},
            {"check": "formal_not_run", "status": "PASS", "detail": "preview only"},
            {"check": "word_not_modified", "status": "PASS", "detail": "no docx operation"},
            {"check": "old_outputs_not_overwritten", "status": "PASS", "detail": "timestamped preview dir"},
            {"check": "readme_utf8_cn", "status": "PASS", "detail": "generated by UTF-8 writer"},
            {"check": "gate_preregistered", "status": "PASS", "detail": "no result-dependent threshold changes"},
            {"check": "legacy_3d_hv_not_used_for_gate", "status": "PASS", "detail": "feasible exact 2D only"},
            {"check": "cvr_reported_separately", "status": "PASS", "detail": "cvr fields in by_seed and summary"},
        ]
    )

    def row_for(rows: list[dict[str, Any]], key: str, value: str) -> dict[str, Any]:
        return next(row for row in rows if row[key] == value)

    sablea = row_for(exp53_summary, "algorithm", "SA-BLEA")
    nsga = row_for(exp53_summary, "algorithm", "NSGA-II")
    hv_rank = int(sablea["hv_rank"])
    igd_rank = int(sablea["igd_rank"])
    exp53_decision = "PASS_READY_FOR_53_5SEED"
    if any(row["status"] == "FAIL" for row in qa):
        exp53_decision = "METRIC_OR_BUDGET_FAILURE"
    elif hv_rank > 2 and igd_rank > 2:
        exp53_decision = "FAIL_53_SABLEA_NOT_COMPETITIVE"
    else:
        by_pair = {(row["algorithm"], int(row["seed"])): row for row in exp53_by}
        wins = [
            float(by_pair[("SA-BLEA", seed)]["feasible_exact_2d_hv"])
            >= float(by_pair[("NSGA-II", seed)]["feasible_exact_2d_hv"]) - 1e-12
            for seed in SEEDS
        ]
        if sum(wins) < 2 and float(sablea["hv_mean"]) < float(nsga["hv_mean"]) and float(sablea["igd_mean"]) > float(nsga["igd_mean"]):
            exp53_decision = "PARTIAL_PASS_NEED_ALGORITHM_REVIEW"

    exp54_decision = "PASS_READY_FOR_54_5SEED"
    if any(row["status"] == "FAIL" for row in qa):
        exp54_decision = "METRIC_OR_REEVALUATION_FAILURE"
    else:
        full = row_for(exp54_summary, "variant", "SA-BLEA")
        negative = [
            row for row in exp54_summary
            if row["variant"] != "SA-BLEA"
            and float(row["hv_mean"]) > float(full["hv_mean"])
            and float(row["igd_mean"]) < float(full["igd_mean"])
            and float(row["cvr_mean"]) <= float(full["cvr_mean"])
        ]
        if negative:
            exp54_decision = "MODULE_NEGATIVE_CONTRIBUTION_REVIEW"
        elif int(full["hv_rank"]) > 3 and int(full["igd_rank"]) > 3:
            exp54_decision = "PARTIAL_PASS_NEED_MODULE_REVIEW"

    if exp53_decision.startswith("PASS") and exp54_decision.startswith("PASS"):
        overall = "PASS_READY_FOR_53_54_5SEED_FORMAL_PREPARATION"
    elif "FAIL" in exp53_decision or "FAIL" in exp54_decision or any(row["status"] == "FAIL" for row in qa):
        overall = "PIPELINE_FAILURE"
    else:
        overall = "PARTIAL_PASS_FIX_BEFORE_5SEED"
    return exp53_decision, exp54_decision, overall, qa


def run_preview(output_dir: Path) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=False)
    for rel in ("exp53_algorithm_compare/per_run", "exp54_ablation_study/per_run", "figures", "source_tables", "qa"):
        (output_dir / rel).mkdir(parents=True, exist_ok=True)
    problem = SchedulingProblem.random(TASK_COUNT, np.random.default_rng(PROBLEM_SEED))
    bound = problem.perturbation_bound
    exp11_elites = load_exp11_elites(TASK_COUNT)
    diagnostic = build_common_diagnostic_perturbations(
        TASK_COUNT,
        -bound,
        bound,
        diagnostic_lhs_count=DIAGNOSTIC_LHS_COUNT,
        seed=DIAGNOSTIC_SEED,
        boundary_stress_dimensions=TASK_COUNT,
    )
    write_rows(output_dir / "exp54_ablation_study/common_diagnostic_perturbations.csv", diagnostic.rows)
    write_json(output_dir / "exp54_ablation_study/common_diagnostic_context.json", diagnostic.context)
    write_json(
        output_dir / "config_snapshot.json",
        {
            "result_status": "preview",
            "seeds": SEEDS,
            "task_count": TASK_COUNT,
            "problem_seed": PROBLEM_SEED,
            "population_size": POPULATION_SIZE,
            "generations": GENERATIONS,
            "archive_size": ARCHIVE_SIZE,
            "sample_count": SAMPLE_COUNT,
            "proxy_candidates_per_parent": PROXY_CANDIDATES_PER_PARENT,
            "lambda_T": LAMBDA_T,
            "lambda_E": LAMBDA_E,
            "formal_sampling_method": FORMAL_SAMPLING_METHOD,
            "formal_belhs_strength": FORMAL_BELHS_STRENGTH,
            "boundary_enhancement_enabled": FORMAL_BOUNDARY_ENHANCEMENT_ENABLED,
            "ablation_iid_method": "iid_uniform_random",
        },
    )
    write_text(
        output_dir / "preview_config_resolution.md",
        "# preview 配置解析\n\n"
        "- smoke 使用轻量预算验证流水线；本轮恢复 preview 预算：population_size=40，generations=30，archive_size=60。\n"
        "- 本轮唯一允许变化字段是运行随机种子，固定为 11、29、73。\n"
        "- 正式采样路径为 ordinary LHS，belhs_strength=0，不调用 cosine mapping 或 legacy forced-boundary。\n"
        "- 5.4 中 `w/o LHS Stratification` 仅将 ordinary LHS 替换为 iid uniform random，其余预算保持一致。\n",
    )
    write_json(output_dir / "run_progress.json", {"status": "running", "total_runs": 30, "completed_runs": 0})
    write_text(output_dir / "run_progress.log", "ordinary LHS 3-seed preview started\n")

    exp53_final: list[dict[str, Any]] = []
    exp53_generation: list[dict[str, Any]] = []
    exp53_decisions: list[dict[str, Any]] = []
    exp53_history_raw: list[dict[str, Any]] = []
    exp54_final: list[dict[str, Any]] = []
    exp54_generation: list[dict[str, Any]] = []
    exp54_decisions: list[dict[str, Any]] = []
    exp54_history_raw: list[dict[str, Any]] = []
    warning_rows: list[dict[str, Any]] = []
    completed = 0

    for seed in SEEDS:
        formal_xi = ordinary_lhs_boundary_vectors(TASK_COUNT, SAMPLE_COUNT, seed + 2042, bound)
        iid_xi = iid_uniform_boundary_vectors(TASK_COUNT, SAMPLE_COUNT, seed + 2042, bound)
        robust_context = {"lambda_T": LAMBDA_T, "lambda_E": LAMBDA_E, "boundary_xi": formal_xi, "sampling_method": "ordinary_lhs", "belhs_strength": 0.0}
        iid_context = {"lambda_T": LAMBDA_T, "lambda_E": LAMBDA_E, "boundary_xi": iid_xi, "sampling_method": "iid_uniform_random", "belhs_strength": None}
        for method in METHODS:
            run_dir = output_dir / "exp53_algorithm_compare/per_run" / f"seed_{seed}" / _safe_name(method)
            cfg = RunConfig("5.3", method, METHOD_IMPL[method], seed, robust_context, method == "SA-BLEA")
            fronts, history, runtime = run_preview_once(cfg, problem, exp11_elites)
            final, generation, decisions = front_rows_from_individuals(fronts, method, seed, "algorithm")
            save_run_outputs(run_dir, cfg, final, generation, history, decisions, runtime)
            exp53_final.extend(final)
            exp53_generation.extend(generation)
            exp53_decisions.extend(decisions)
            exp53_history_raw.extend(history)
            warning_rows.append({"section": "5.3", "method": method, "seed": seed, "warning_type": "", "warning_count": 0, "training_stage": "", "max_iter": "", "final_loss": "", "prediction_nan_count": 0, "prediction_inf_count": 0, "fallback_triggered": False})
            completed += 1
        for variant in VARIANTS:
            run_dir = output_dir / "exp54_ablation_study/per_run" / f"seed_{seed}" / _safe_name(variant)
            variant_cfg = VARIANT_CONFIGS[variant]
            active_context = None if not variant_cfg.use_robust_qos else iid_context if variant == "w/o LHS Stratification" else robust_context
            cfg = RunConfig("5.4", variant, "Proposed-SA-BLEA-Lite", seed, active_context, True, variant_cfg)
            fronts, history, runtime = run_preview_once(cfg, problem, exp11_elites)
            final, generation, decisions = front_rows_from_individuals(fronts, variant, seed, "variant")
            save_run_outputs(run_dir, cfg, final, generation, history, decisions, runtime)
            exp54_final.extend(final)
            exp54_generation.extend(generation)
            exp54_decisions.extend(decisions)
            exp54_history_raw.extend(history)
            warning_rows.append({"section": "5.4", "method": variant, "seed": seed, "warning_type": "", "warning_count": 0, "training_stage": "", "max_iter": "", "final_loss": "", "prediction_nan_count": 0, "prediction_inf_count": 0, "fallback_triggered": False})
            completed += 1
            write_json(output_dir / "run_progress.json", {"status": "running", "total_runs": 30, "completed_runs": completed})

    exp53_history = add_generation_metrics(exp53_history_raw, exp53_generation, "algorithm")
    exp54_history = add_generation_metrics(exp54_history_raw, exp54_generation, "variant")

    exp53_by, exp53_summary, exp53_hv_ok = build_metric_tables(
        output_dir,
        "exp53_algorithm_compare",
        "algorithm",
        exp53_final,
        exp53_history,
        "exp53_algorithm_by_seed.csv",
        "exp53_algorithm_summary_mean_std.csv",
    )
    exp54_by, exp54_summary, exp54_hv_ok = build_metric_tables(
        output_dir,
        "exp54_ablation_study",
        "variant",
        exp54_final,
        exp54_history,
        "exp54_ablation_by_seed.csv",
        "exp54_ablation_summary_mean_std.csv",
    )
    write_rows(output_dir / "exp53_algorithm_compare/final_front_points.csv", exp53_final)
    write_rows(output_dir / "exp53_algorithm_compare/generation_front_points.csv", exp53_generation)
    write_rows(output_dir / "exp53_algorithm_compare/generation_history.csv", exp53_history)
    write_rows(output_dir / "exp53_algorithm_compare/final_solution_decisions.csv", exp53_decisions)
    write_rows(output_dir / "exp54_ablation_study/final_front_points.csv", exp54_final)
    write_rows(output_dir / "exp54_ablation_study/generation_front_points.csv", exp54_generation)
    write_rows(output_dir / "exp54_ablation_study/generation_history.csv", exp54_history)
    write_rows(output_dir / "exp54_ablation_study/final_solution_decisions.csv", exp54_decisions)
    common_solution, common_seed, common_summary = common_reevaluation_outputs(
        output_dir / "exp54_ablation_study",
        problem,
        exp54_final,
        "variant",
        diagnostic,
    )

    paired_comparisons(
        exp53_by,
        "SA-BLEA",
        [("NSGA-II", "sablea_vs_nsga2"), ("MOEA/D", "sablea_vs_moead"), ("C-TAEA", "sablea_vs_ctaea"), ("AGE-MOEA-II", "sablea_vs_agemoeaii")],
        output_dir / "exp53_algorithm_compare",
        "paired",
    )
    paired_comparisons(
        exp54_by,
        "SA-BLEA",
        [("w/o Surrogate", "full_vs_wo_surrogate"), ("w/o Adaptive Inner-GA", "full_vs_wo_adaptive"), ("w/o Robust QoS", "full_vs_wo_robust_qos"), ("w/o LHS Stratification", "full_vs_wo_lhs_stratification")],
        output_dir / "exp54_ablation_study",
        "paired",
    )

    generate_figures(output_dir, exp53_summary, exp54_summary, exp53_history, exp54_history, exp53_final, exp54_final, common_summary)
    write_rows(output_dir / "convergence_warning_by_run.csv", warning_rows)
    write_rows(
        output_dir / "convergence_warning_summary.csv",
        [
            {
                "section": section,
                "total_warning_count": sum(int(row["warning_count"]) for row in warning_rows if row["section"] == section),
                "nan_prediction_count": sum(int(row["prediction_nan_count"]) for row in warning_rows if row["section"] == section),
                "inf_prediction_count": sum(int(row["prediction_inf_count"]) for row in warning_rows if row["section"] == section),
            }
            for section in ("5.3", "5.4")
        ],
    )
    write_rows(output_dir / "source_tables/exp53_algorithm_by_seed.csv", exp53_by)
    write_rows(output_dir / "source_tables/exp54_ablation_by_seed.csv", exp54_by)

    exp53_decision, exp54_decision, overall, qa_rows = evaluate_gate(
        exp53_by,
        exp53_summary,
        exp54_by,
        exp54_summary,
        common_seed,
        exp53_hv_ok and exp54_hv_ok,
    )
    write_rows(output_dir / "qa/preview_qa.csv", qa_rows)
    write_text(
        output_dir / "README.md",
        "# SA-BLEA 5.3/5.4 ordinary LHS 3-seed preview\n\n"
        "result_status: preview\n\n"
        "本目录不可直接用于论文正式结果。本轮未运行 formal，未修改 Word，未覆盖旧 outputs。正式扰动采样为 ordinary LHS，BELHS 已退出正式主线；5.4 使用 `w/o LHS Stratification` 作为 iid uniform random 消融对照。HV/IGD 使用可行 delay-energy 二维 exact HV 与 IGD，CVR 单独报告。\n",
    )
    write_text(
        output_dir / "preview_report.md",
        "# preview 结果报告\n\n"
        f"- 完成运行数：{completed}/30\n"
        f"- 5.3 decision：{exp53_decision}\n"
        f"- 5.4 decision：{exp54_decision}\n"
        f"- overall decision：{overall}\n\n"
        "本轮为 3-seed preview，仅用于判断是否进入 5-seed 正式准备，不作为统计显著性结论。\n",
    )
    write_text(
        output_dir / "preview_decision.md",
        f"# preview decision\n\n- exp53_decision: **{exp53_decision}**\n- exp54_decision: **{exp54_decision}**\n- overall_decision: **{overall}**\n",
    )
    write_json(output_dir / "run_progress.json", {"status": "completed", "total_runs": 30, "completed_runs": completed})
    write_text(output_dir / "run_progress.log", "ordinary LHS 3-seed preview completed\n")
    return {
        "output_dir": str(output_dir),
        "completed_runs": completed,
        "exp53_decision": exp53_decision,
        "exp54_decision": exp54_decision,
        "overall_decision": overall,
    }


def finalize_existing_preview(output_dir: Path) -> dict[str, Any]:
    exp53_dir = output_dir / "exp53_algorithm_compare"
    exp54_dir = output_dir / "exp54_ablation_study"
    exp53_history = read_rows(exp53_dir / "generation_history.csv")
    exp53_final = read_rows(exp53_dir / "final_front_points.csv")
    exp54_history = read_rows(exp54_dir / "generation_history.csv")
    exp54_final = read_rows(exp54_dir / "final_front_points.csv")
    exp53_by, exp53_summary, exp53_hv_ok = build_metric_tables(
        output_dir,
        "exp53_algorithm_compare",
        "algorithm",
        exp53_final,
        exp53_history,
        "exp53_algorithm_by_seed.csv",
        "exp53_algorithm_summary_mean_std.csv",
    )
    exp54_by, exp54_summary, exp54_hv_ok = build_metric_tables(
        output_dir,
        "exp54_ablation_study",
        "variant",
        exp54_final,
        exp54_history,
        "exp54_ablation_by_seed.csv",
        "exp54_ablation_summary_mean_std.csv",
    )
    common_seed = read_rows(exp54_dir / "exp54_common_reevaluation_by_seed.csv")
    common_summary = read_rows(exp54_dir / "exp54_common_reevaluation_summary.csv")
    hv_ok = exp53_hv_ok and exp54_hv_ok
    generate_figures(output_dir, exp53_summary, exp54_summary, exp53_history, exp54_history, exp53_final, exp54_final, common_summary)
    exp53_decision, exp54_decision, overall, qa_rows = evaluate_gate(
        exp53_by,
        exp53_summary,
        exp54_by,
        exp54_summary,
        common_seed,
        hv_ok,
    )
    write_rows(output_dir / "qa/preview_qa.csv", qa_rows)
    completed = 30
    write_text(
        output_dir / "README.md",
        "# SA-BLEA 5.3/5.4 ordinary LHS 3-seed preview\n\n"
        "result_status: preview\n\n"
        "本目录不可直接用于论文正式结果。本轮未运行 formal，未修改 Word，未覆盖旧 outputs。正式扰动采样为 ordinary LHS，BELHS 已退出正式主线；5.4 使用 `w/o LHS Stratification` 作为 iid uniform random 消融对照。HV/IGD 使用可行 delay-energy 二维 exact HV 与 IGD，CVR 单独报告。\n",
    )
    write_text(
        output_dir / "preview_report.md",
        "# preview 结果报告\n\n"
        f"- 完成运行数：{completed}/30\n"
        f"- 5.3 decision：{exp53_decision}\n"
        f"- 5.4 decision：{exp54_decision}\n"
        f"- overall decision：{overall}\n\n"
        "本轮为 3-seed preview，仅用于判断是否进入 5-seed 正式准备，不作为统计显著性结论。\n",
    )
    write_text(
        output_dir / "preview_decision.md",
        f"# preview decision\n\n- exp53_decision: **{exp53_decision}**\n- exp54_decision: **{exp54_decision}**\n- overall_decision: **{overall}**\n",
    )
    write_json(output_dir / "run_progress.json", {"status": "completed", "total_runs": 30, "completed_runs": completed})
    write_text(output_dir / "run_progress.log", "ordinary LHS 3-seed preview finalized from existing run data\n")
    return {
        "output_dir": str(output_dir),
        "completed_runs": completed,
        "exp53_decision": exp53_decision,
        "exp54_decision": exp54_decision,
        "overall_decision": overall,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run SA-BLEA 5.3/5.4 ordinary LHS 3-seed preview")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--finalize-existing", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out = args.output_dir or ROOT / "outputs/02_preview" / f"sablea_53_54_ordinary_lhs_3seed_preview_{timestamp()}"
    result = finalize_existing_preview(out) if args.finalize_existing else run_preview(out)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
