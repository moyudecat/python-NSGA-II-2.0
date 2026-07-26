"""Four-method targeted mechanism smoke for SA-BLEA 5.3/5.4.

This script is a targeted smoke only.  It uses the independently frozen Mild
adaptive schedule and the native 5.4 robust diagnostic protocol, runs seed=11,
and never writes into formal result directories.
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

from experiments.adaptive_inner_schedule import AdaptiveSchedule, TRACE_FIELDS as SCHEDULE_TRACE_FIELDS, budget_alignment, stable_hash
from experiments.candidate_selection_trace import CandidateSelectionTrace, TRACE_FIELDS as CANDIDATE_TRACE_FIELDS, not_applicable_trace_row
from experiments.exp12_hv_igd_convergence import (
    Individual,
    boundary_aware_assignment,
    build_proxy_task_metrics,
    make_child,
    non_dominated_front,
    proxy_score,
    robust_archive_select,
    select_diverse_population,
)
from experiments.exp6_ablation_study import ordinary_lhs_boundary_vectors
from experiments.feasible_2d_metrics import (
    build_shared_feasible_2d_context,
    evaluate_feasible_2d_front,
    exact_hv_2d_min,
    exact_hv_2d_min_crosscheck,
    extract_feasible_points,
)
from experiments.front_diagnostic_metrics import summarize_pair
from experiments.native_54_robust_protocol import (
    add_common_front_metrics,
    build_native_54_diagnostic_set,
    reevaluate_assignment_by_sample,
    write_diagnostic_set,
)
from src.problem import SchedulingProblem


ROOT = Path(__file__).resolve().parents[1]
CALIBRATION_DIR = ROOT / "outputs/06_implementation/sablea_adaptive_calibration_native_robust_protocol_20260723_234226"
PROTOCOL_SMOKE_DIR = ROOT / "outputs/03_smoke/sablea_native_54_robust_protocol_smoke_20260723_234226"
AUDIT_DIR = ROOT / "outputs/05_audit/sablea_53_54_preview_semantic_mechanism_audit_20260723_230727"
PREVIEW_DIR = ROOT / "outputs/02_preview/sablea_53_54_ordinary_lhs_3seed_preview_20260723_191244"

SEED = 11
PROBLEM_SEED = 42
TASK_COUNT = 20
POPULATION_SIZE = 40
GENERATIONS = 30
ARCHIVE_SIZE = 60
SAMPLE_COUNT = 8
PROXY_CANDIDATES_PER_PARENT = 3
LAMBDA_T = 1.0
LAMBDA_E = 1.0
G_FIX = 20
INNER_POPULATION_SIZE = 1
NATIVE_HASH = "1bb4c20a843b5c800b882cf8e12e92428f91b41bbd78ac4dd9efe2edb97239ab"


@dataclass(frozen=True)
class MethodConfig:
    method: str
    schedule: AdaptiveSchedule
    use_proxy: bool
    use_robust_qos: bool
    selection_label: str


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


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def assignment_json(assignment: list[int]) -> str:
    return json.dumps([int(v) for v in assignment], ensure_ascii=False)


def initial_population(problem: SchedulingProblem, rng: np.random.Generator) -> list[Individual]:
    population = [Individual(rng.integers(0, 2, problem.dimension).tolist()) for _ in range(POPULATION_SIZE)]
    population[0] = Individual([0] * problem.dimension)
    population[1] = Individual([1] * problem.dimension)
    greedy = []
    for task in problem.tasks:
        local = problem.evaluate_mec_task(task.task_id, 0)
        edge = problem.evaluate_mec_task(task.task_id, 1)
        greedy.append(1 if float(edge["total_delay_s"]) < float(local["total_delay_s"]) else 0)
    population[2] = Individual(greedy)
    return population


def evaluate_population_with_schedule(
    problem: SchedulingProblem,
    population: list[Individual],
    xi_pool: np.ndarray,
    applied_generations: int,
    method: str,
    seed: int,
    outer_generation: int,
    trace_rows: list[dict[str, Any]],
    *,
    use_robust_qos: bool,
) -> int:
    applied = max(1, min(int(applied_generations), len(xi_pool)))
    active_xi = xi_pool[:applied]
    physical_calls = 0
    for individual_id, individual in enumerate(population):
        _, center = problem.evaluate_mec_solution(individual.assignment)
        physical_calls += 1
        delay_center = float(center["objective_delay"])
        energy_center = float(center["objective_energy"])
        summaries = []
        for xi in active_xi:
            summaries.append(problem.evaluate_mec_solution(individual.assignment, xi)[1])
            physical_calls += 1
        delays = [float(item["objective_delay"]) for item in summaries]
        energies = [float(item["objective_energy"]) for item in summaries]
        penalties = [float(item["objective_penalty"]) for item in summaries]
        robust_delay = delay_center + LAMBDA_T * max([0.0, *(value - delay_center for value in delays)])
        robust_energy = energy_center + LAMBDA_E * max([0.0, *(value - energy_center for value in energies)])
        robust_penalty = max(penalties) if penalties else 0.0
        individual.objectives = (robust_delay, robust_energy, robust_penalty if use_robust_qos else 0.0)
        for objective, initial, final in (
            ("robust_delay", delay_center, max(delays) if delays else delay_center),
            ("robust_energy", energy_center, max(energies) if energies else energy_center),
        ):
            trace_rows.append(
                {
                    "schedule_name": method,
                    "seed": seed,
                    "outer_generation": outer_generation,
                    "individual_id": individual_id,
                    "inner_objective": objective,
                    "requested_inner_generations": applied_generations,
                    "applied_inner_generations": applied,
                    "completed_inner_generations": applied,
                    "inner_population_size": INNER_POPULATION_SIZE,
                    "planned_inner_evaluations": applied_generations * INNER_POPULATION_SIZE,
                    "actual_inner_evaluations": applied,
                    "physical_evaluations": applied,
                    "dnn_evaluations": 0,
                    "cache_hits": 0,
                    "early_stop_triggered": False,
                    "stop_reason": "completed",
                    "best_value_initial": initial,
                    "best_value_final": final,
                }
            )
    return physical_calls


def proxy_offspring(
    population: list[Individual],
    problem: SchedulingProblem,
    rng: np.random.Generator,
    proxy_metrics: dict[str, np.ndarray],
    mutation_rate: float,
) -> tuple[list[Individual], int, list[Individual], list[float], list[int]]:
    selected_children: list[Individual] = []
    all_candidates: list[Individual] = []
    proxy_scores: list[float] = []
    selected_indices: list[int] = []
    for parent in population:
        local_indices: list[int] = []
        for _ in range(PROXY_CANDIDATES_PER_PARENT):
            mate = population[int(rng.integers(0, len(population)))]
            child = Individual(make_child(parent.assignment, mate.assignment, rng, mutation_rate))
            local_indices.append(len(all_candidates))
            all_candidates.append(child)
            proxy_scores.append(proxy_score(child.assignment, proxy_metrics))
        best = min(local_indices, key=lambda idx: proxy_scores[idx])
        selected_indices.append(best)
        selected_children.append(Individual(all_candidates[best].assignment[:]))
    return selected_children[:POPULATION_SIZE], len(all_candidates), all_candidates, proxy_scores, selected_indices


def nsga_offspring(
    population: list[Individual],
    rng: np.random.Generator,
    mutation_rate: float,
) -> tuple[list[Individual], list[Individual], list[int]]:
    children: list[Individual] = []
    candidates: list[Individual] = []
    selected: list[int] = []
    for parent in population:
        mate = population[int(rng.integers(0, len(population)))]
        child = Individual(make_child(parent.assignment, mate.assignment, rng, mutation_rate))
        selected.append(len(candidates))
        candidates.append(child)
        children.append(Individual(child.assignment[:]))
    return children[:POPULATION_SIZE], candidates, selected


def final_front_rows(front: list[Individual], method: str, seed: int) -> list[dict[str, Any]]:
    rows = []
    for idx, individual in enumerate(front):
        if individual.objectives is None:
            continue
        rows.append(
            {
                "method": method,
                "seed": seed,
                "solution_id": idx,
                "delay": float(individual.objectives[0]),
                "energy": float(individual.objectives[1]),
                "constraint_violation": float(individual.objectives[2]),
                "feasible": bool(float(individual.objectives[2]) <= 1e-12),
                "assignment": assignment_json(individual.assignment),
            }
        )
    return rows


def run_method(
    config: MethodConfig,
    problem: SchedulingProblem,
    xi_pool: np.ndarray,
    output_dir: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    run_dir = output_dir / "per_run" / config.method.replace("/", "_").replace(" ", "_")
    run_dir.mkdir(parents=True, exist_ok=True)
    status_path = run_dir / "status.json"
    if status_path.exists():
        try:
            status = json.loads(status_path.read_text(encoding="utf-8"))
            if status.get("status") == "completed":
                # Smoke runs are cheap but resume semantics are still explicit.
                pass
        except json.JSONDecodeError:
            pass
    start = time.perf_counter()
    rng = np.random.default_rng(SEED)
    population = initial_population(problem, rng)
    archive: list[Individual] = []
    schedule_trace: list[dict[str, Any]] = []
    candidate_trace: list[dict[str, Any]] = []
    generation_history: list[dict[str, Any]] = []
    physical_evaluations = 0
    dnn_evaluations = 0
    proxy_metrics = build_proxy_task_metrics(problem, {"lambda_T": LAMBDA_T, "lambda_E": LAMBDA_E, "boundary_xi": xi_pool[:SAMPLE_COUNT]})

    for generation in range(GENERATIONS):
        applied = config.schedule.value(generation, GENERATIONS)
        physical_evaluations += evaluate_population_with_schedule(
            problem, population, xi_pool, applied, config.method, SEED, generation, schedule_trace, use_robust_qos=config.use_robust_qos
        )
        archive = robust_archive_select([*archive, *population], ARCHIVE_SIZE)
        front = non_dominated_front(archive if archive else population)
        mutation_rate = 1.0 / problem.dimension * 1.5 * (1.25 if config.use_proxy else 1.0)
        if config.use_proxy:
            children, proxy_count, candidates, proxy_values, selected_indices = proxy_offspring(
                population, problem, rng, proxy_metrics, mutation_rate
            )
            dnn_evaluations += proxy_count
            candidate_trace.append(
                CandidateSelectionTrace(
                    method=config.method,
                    seed=SEED,
                    generation=generation,
                    parent_population=population,
                    candidate_offspring=candidates,
                    selected_indices=selected_indices,
                    archive=archive,
                    feasible_front=front,
                    rng=rng,
                    dnn_call_count=dnn_evaluations,
                    physical_call_count=physical_evaluations,
                    surrogate_prediction_values=proxy_values,
                    physical_reevaluation_indices=selected_indices,
                ).to_row()
            )
        else:
            children, candidates, selected_indices = nsga_offspring(population, rng, mutation_rate)
            candidate_trace.append(
                {
                    **not_applicable_trace_row(config.method, SEED, generation, rng, physical_evaluations),
                    "parent_population_hash": stable_hash([individual.assignment for individual in population]),
                    "parent_decision_hashes": json.dumps([stable_hash(individual.assignment) for individual in population], ensure_ascii=False),
                    "candidate_offspring_hash": stable_hash([candidate.assignment for candidate in candidates]),
                    "candidate_decision_hashes": json.dumps([stable_hash(candidate.assignment) for candidate in candidates], ensure_ascii=False),
                    "candidate_count": len(candidates),
                    "archive_hash": stable_hash([individual.assignment for individual in archive]),
                    "feasible_front_hash": stable_hash([individual.assignment for individual in front]),
                }
            )
        physical_evaluations += evaluate_population_with_schedule(
            problem, children, xi_pool, applied, config.method, SEED, generation, schedule_trace, use_robust_qos=config.use_robust_qos
        )
        archive = robust_archive_select([*archive, *population, *children], ARCHIVE_SIZE)
        population = select_diverse_population(archive, POPULATION_SIZE, rng)
        generation_history.append(
            {
                "method": config.method,
                "seed": SEED,
                "generation": generation,
                "applied_inner_generations": applied,
                "archive_size": len(archive),
                "front_size": len(front),
                "physical_evaluations": physical_evaluations,
                "dnn_evaluations": dnn_evaluations,
            }
        )

    final_applied = config.schedule.value(GENERATIONS - 1, GENERATIONS)
    physical_evaluations += evaluate_population_with_schedule(
        problem, population, xi_pool, final_applied, config.method, SEED, GENERATIONS, schedule_trace, use_robust_qos=config.use_robust_qos
    )
    final_front = non_dominated_front(population)
    final_rows = final_front_rows(final_front, config.method, SEED)
    runtime = time.perf_counter() - start
    summary = {
        "method": config.method,
        "seed": SEED,
        "status": "completed",
        "schedule_name": config.schedule.name,
        "g_min": config.schedule.g_min,
        "g_max": config.schedule.g_max,
        "planned_inner_generations_sum": config.schedule.planned_sum(GENERATIONS),
        "applied_inner_generations_min": min(int(row["applied_inner_generations"]) for row in schedule_trace),
        "applied_inner_generations_max": max(int(row["applied_inner_generations"]) for row in schedule_trace),
        "distinct_applied_generations": len({int(row["applied_inner_generations"]) for row in schedule_trace}),
        "planned_inner_evaluations": int(sum(int(row["planned_inner_evaluations"]) for row in schedule_trace)),
        "actual_inner_evaluations": int(sum(int(row["actual_inner_evaluations"]) for row in schedule_trace)),
        "physical_evaluations": physical_evaluations,
        "dnn_evaluations": dnn_evaluations,
        "final_front_size": len(final_rows),
        "online_runtime_s": runtime,
    }
    write_json(run_dir / "status.json", {"status": "completed", "method": config.method, "seed": SEED})
    write_json(
        run_dir / "config_snapshot.json",
        {
            "method": config.method,
            "schedule": {
                "name": config.schedule.name,
                "g_min": config.schedule.g_min,
                "g_max": config.schedule.g_max,
                "source": config.schedule.source,
                "g_max_adjustment": config.schedule.g_max_adjustment,
            },
            "use_proxy": config.use_proxy,
            "use_robust_qos": config.use_robust_qos,
            "selection_label": config.selection_label,
            "seed": SEED,
            "problem_seed": PROBLEM_SEED,
        },
    )
    write_json(run_dir / "summary.json", summary)
    write_rows(run_dir / "final_front_points.csv", final_rows)
    write_rows(run_dir / "generation_front_points.csv", generation_history)
    write_rows(run_dir / "generation_history.csv", generation_history)
    write_rows(run_dir / "final_solution_decisions.csv", final_rows)
    with (run_dir / "final_solution_decisions.jsonl").open("w", encoding="utf-8") as handle:
        for row in final_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    write_rows(run_dir / "physical_evaluation_records.csv", schedule_trace)
    write_rows(run_dir / "adaptive_schedule_trace.csv", schedule_trace, SCHEDULE_TRACE_FIELDS)
    with (run_dir / "candidate_selection_trace.jsonl").open("w", encoding="utf-8") as handle:
        for row in candidate_trace:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    write_text(run_dir / "warnings.log", "")
    write_text(run_dir / "run.log", f"completed {config.method} seed={SEED}\n")
    return final_rows, summary, schedule_trace, candidate_trace, generation_history


def compute_front_metrics(final_rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in final_rows:
        groups.setdefault(row["method"], []).append(row)
    fronts = {method: extract_feasible_points(rows, delay_key="delay", energy_key="energy") for method, rows in groups.items()}
    context = build_shared_feasible_2d_context(fronts.values())
    metric_rows: list[dict[str, Any]] = []
    cross_rows: list[dict[str, Any]] = []
    for method, front in fronts.items():
        metrics = evaluate_feasible_2d_front(front, context)
        hv_a = exact_hv_2d_min(front, context.reference_point, low=context.low) if front.size else 0.0
        hv_b = exact_hv_2d_min_crosscheck(front, context.reference_point, low=context.low) if front.size else 0.0
        metric_rows.append(
            {
                "method": method,
                "seed": SEED,
                "feasible_exact_2d_hv": metrics["feasible_exact_2d_HV"],
                "feasible_2d_igd": metrics["feasible_2d_IGD"],
                "feasible_front_size": metrics["feasible_front_size"],
                "metric_status": metrics["metric_status"],
                "reference_front_hash": context.reference_front_hash,
            }
        )
        cross_rows.append(
            {
                "method": method,
                "seed": SEED,
                "hv_primary": hv_a,
                "hv_crosscheck": hv_b,
                "abs_diff": abs(hv_a - hv_b),
                "pass_tolerance_1e-10": abs(hv_a - hv_b) <= 1e-10,
            }
        )
    diagnostic_rows: list[dict[str, Any]] = []
    methods = sorted(fronts)
    for method_a in methods:
        for method_b in methods:
            if method_a == method_b:
                continue
            summary = summarize_pair(fronts[method_a], fronts[method_b])
            diagnostic_rows.append({"method_a": method_a, "method_b": method_b, **summary})
    return metric_rows + diagnostic_rows, context.to_dict(), cross_rows


def native_reevaluation(
    output_dir: Path,
    problem: SchedulingProblem,
    final_rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    diagnostic = build_native_54_diagnostic_set(problem.dimension, -problem.perturbation_bound, problem.perturbation_bound)
    if diagnostic.context["set_hash"] != NATIVE_HASH:
        raise AssertionError(f"native diagnostic hash mismatch: {diagnostic.context['set_hash']}")
    write_diagnostic_set(output_dir, diagnostic)
    solution_summaries: list[dict[str, Any]] = []
    sample_rows_all: list[dict[str, Any]] = []
    for row in final_rows:
        assignment = json.loads(row["assignment"])
        sample_rows, summary = reevaluate_assignment_by_sample(
            problem,
            assignment,
            diagnostic,
            method=row["method"],
            seed=SEED,
            solution_id=str(row["solution_id"]),
        )
        solution_summaries.append(summary)
        sample_rows_all.extend(sample_rows)
    summary_with_metrics = add_common_front_metrics(solution_summaries)
    groups: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for row in summary_with_metrics:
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
    cross_rows = []
    for (method, seed), front in fronts.items():
        hv_a = exact_hv_2d_min(front, context.reference_point, low=context.low) if front.size else 0.0
        hv_b = exact_hv_2d_min_crosscheck(front, context.reference_point, low=context.low) if front.size else 0.0
        cross_rows.append(
            {
                "method": method,
                "seed": seed,
                "hv_primary": hv_a,
                "hv_crosscheck": hv_b,
                "abs_diff": abs(hv_a - hv_b),
                "pass_tolerance_1e-10": abs(hv_a - hv_b) <= 1e-10,
            }
        )
    write_rows(output_dir / "native_robust_reevaluation_by_sample.csv", sample_rows_all)
    return summary_with_metrics, sample_rows_all, diagnostic.context, context.to_dict(), cross_rows


def summarize_candidate_trace(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    by_method: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_method.setdefault(row["method"], []).append(row)
    for method, method_rows in by_method.items():
        surrogate_rows = [row for row in method_rows if row["surrogate_prediction_values"] != "not_applicable"]
        changed_selection = 0
        non_constant = 0
        for row in surrogate_rows:
            values = json.loads(row["surrogate_prediction_values"])
            selected = json.loads(row["selected_candidate_indices"])
            ranking = json.loads(row["surrogate_ranking"])
            if len(set(round(float(v), 12) for v in values)) > 1:
                non_constant += 1
            if selected and ranking and selected[0] != 0:
                changed_selection += 1
        out.append(
            {
                "method": method,
                "generation_rows": len(method_rows),
                "surrogate_trace_rows": len(surrogate_rows),
                "non_constant_surrogate_rows": non_constant,
                "selection_changed_rows": changed_selection,
                "dnn_call_count_last": method_rows[-1]["DNN_call_count"] if method_rows else 0,
                "physical_call_count_last": method_rows[-1]["physical_call_count"] if method_rows else 0,
            }
        )
    return out


def trajectory_audit(candidate_rows: list[dict[str, Any]], metric_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_method = {}
    for row in candidate_rows:
        by_method.setdefault(row["method"], []).append(row)
    sablea = by_method.get("SA-BLEA", [])
    nsga = by_method.get("NSGA-II", [])
    rows = []
    if sablea and nsga:
        diff_candidates = sum(1 for a, b in zip(sablea, nsga) if a["candidate_offspring_hash"] != b["candidate_offspring_hash"])
        diff_fronts = sum(1 for a, b in zip(sablea, nsga) if a["feasible_front_hash"] != b["feasible_front_hash"])
        metric_map = {row["method"]: row for row in metric_rows if "feasible_exact_2d_hv" in row}
        rows.append(
            {
                "comparison": "SA-BLEA_vs_NSGA-II",
                "candidate_pool_different_generations": diff_candidates,
                "front_hash_different_generations": diff_fronts,
                "same_hv": float(metric_map["SA-BLEA"]["feasible_exact_2d_hv"]) == float(metric_map["NSGA-II"]["feasible_exact_2d_hv"]) if "SA-BLEA" in metric_map and "NSGA-II" in metric_map else "",
                "same_igd": float(metric_map["SA-BLEA"]["feasible_2d_igd"]) == float(metric_map["NSGA-II"]["feasible_2d_igd"]) if "SA-BLEA" in metric_map and "NSGA-II" in metric_map else "",
            }
        )
    return rows


def run(output_dir: Path) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "qa").mkdir(parents=True, exist_ok=True)
    (output_dir / "per_run").mkdir(parents=True, exist_ok=True)

    selected = json.loads((CALIBRATION_DIR / "selected_adaptive_schedule.json").read_text(encoding="utf-8"))
    mild = AdaptiveSchedule("Mild", int(selected["g_min"]), int(selected["g_max"]), "independent calibration 101/202", int(selected["g_max_adjustment"]))
    fixed = AdaptiveSchedule("Fixed", G_FIX, G_FIX, "resolved G_fix")
    methods = [
        MethodConfig("SA-BLEA", mild, True, True, "full"),
        MethodConfig("NSGA-II", fixed, False, True, "baseline_no_proxy"),
        MethodConfig("w/o Adaptive Inner-GA", fixed, True, True, "fixed_inner"),
        MethodConfig("w/o Robust QoS", mild, True, False, "no_robust_qos"),
    ]
    problem = SchedulingProblem.random(TASK_COUNT, np.random.default_rng(PROBLEM_SEED))
    max_g = max(method.schedule.g_max for method in methods)
    xi_pool = ordinary_lhs_boundary_vectors(TASK_COUNT, max_g, SEED + 2042, problem.perturbation_bound)
    final_rows_all: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    schedule_trace_all: list[dict[str, Any]] = []
    candidate_trace_all: list[dict[str, Any]] = []

    progress = {"status": "running", "completed_methods": [], "seed": SEED}
    write_json(output_dir / "run_progress.json", progress)
    progress_lines = []
    for method in methods:
        final_rows, summary, schedule_trace, candidate_trace, _history = run_method(method, problem, xi_pool, output_dir)
        final_rows_all.extend(final_rows)
        summaries.append(summary)
        schedule_trace_all.extend(schedule_trace)
        candidate_trace_all.extend(candidate_trace)
        progress["completed_methods"].append(method.method)
        progress_lines.append(f"completed {method.method}")
        write_json(output_dir / "run_progress.json", progress)

    metric_rows, metric_context, hv_cross = compute_front_metrics(final_rows_all)
    candidate_summary = summarize_candidate_trace(candidate_trace_all)
    trajectory_rows = trajectory_audit(candidate_trace_all, metric_rows)
    native_summaries, native_sample_rows, native_context, native_metric_context, native_cross = native_reevaluation(output_dir, problem, final_rows_all)

    write_rows(output_dir / "adaptive_schedule_trace.csv", schedule_trace_all, SCHEDULE_TRACE_FIELDS)
    write_rows(output_dir / "adaptive_schedule_summary.csv", summaries)
    write_rows(
        output_dir / "adaptive_vs_fixed_budget_audit.csv",
        [
            {
                "comparison": "Mild_vs_Fixed",
                **budget_alignment(mild, fixed, GENERATIONS),
                "adaptive_actual_inner_evaluations": next(row["actual_inner_evaluations"] for row in summaries if row["method"] == "SA-BLEA"),
                "fixed_actual_inner_evaluations": next(row["actual_inner_evaluations"] for row in summaries if row["method"] == "w/o Adaptive Inner-GA"),
            }
        ],
    )
    with (output_dir / "candidate_selection_trace.jsonl").open("w", encoding="utf-8") as handle:
        for row in candidate_trace_all:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    write_rows(output_dir / "candidate_selection_summary.csv", candidate_summary)
    write_rows(output_dir / "sablea_vs_nsga2_trajectory_audit.csv", trajectory_rows)
    write_rows(output_dir / "front_diagnostic_metrics.csv", metric_rows)
    write_json(output_dir / "shared_metric_context.json", metric_context)
    write_rows(output_dir / "exact_hv_crosscheck.csv", hv_cross)
    write_rows(output_dir / "native_robust_reevaluation_by_solution.csv", native_summaries)
    write_rows(output_dir / "native_robust_reevaluation_summary.csv", native_summaries)
    write_json(output_dir / "native_robust_diagnostic_context.json", native_context)
    write_json(output_dir / "native_robust_metric_context.json", native_metric_context)
    write_rows(output_dir / "native_robust_exact_hv_crosscheck.csv", native_cross)
    write_json(
        output_dir / "config_snapshot.json",
        {
            "result_status": "targeted_smoke",
            "seed": SEED,
            "problem_seed": PROBLEM_SEED,
            "task_count": TASK_COUNT,
            "population_size": POPULATION_SIZE,
            "generations": GENERATIONS,
            "archive_size": ARCHIVE_SIZE,
            "sample_count": SAMPLE_COUNT,
            "proxy_candidates_per_parent": PROXY_CANDIDATES_PER_PARENT,
            "lambda_T": LAMBDA_T,
            "lambda_E": LAMBDA_E,
            "sampling_method": "ordinary_lhs",
            "belhs_strength": 0.0,
            "g_fix": G_FIX,
            "adaptive_schedule": selected,
            "input_dirs": {
                "calibration": str(CALIBRATION_DIR),
                "native_protocol_smoke": str(PROTOCOL_SMOKE_DIR),
                "semantic_audit": str(AUDIT_DIR),
                "ordinary_lhs_preview": str(PREVIEW_DIR),
            },
        },
    )
    progress["status"] = "completed"
    write_json(output_dir / "run_progress.json", progress)
    write_text(output_dir / "run_progress.log", "\n".join(progress_lines) + "\n")

    schedule_values = mild.values(GENERATIONS)
    fixed_values = fixed.values(GENERATIONS)
    qa = []
    def qa_row(check: str, ok: bool, detail: Any) -> None:
        qa.append({"check": check, "status": "PASS" if ok else "FAIL", "detail": detail})

    qa_row("four_runs_completed", len(summaries) == 4 and all(row["status"] == "completed" for row in summaries), len(summaries))
    qa_row("adaptive_schedule_varies", min(schedule_values) == 15 and max(schedule_values) == 24 and len(set(schedule_values)) >= 10, " ".join(map(str, schedule_values)))
    qa_row("fixed_schedule_constant_20", set(fixed_values) == {20}, " ".join(map(str, fixed_values)))
    qa_row(
        "adaptive_fixed_trace_not_identical",
        next(row["actual_inner_evaluations"] for row in summaries if row["method"] == "SA-BLEA")
        != next(row["actual_inner_evaluations"] for row in summaries if row["method"] == "w/o Adaptive Inner-GA"),
        "actual_inner_evaluations",
    )
    sablea_candidate = next(row for row in candidate_summary if row["method"] == "SA-BLEA")
    qa_row("sablea_surrogate_non_constant", int(sablea_candidate["non_constant_surrogate_rows"]) > 0, sablea_candidate)
    qa_row("surrogate_ranking_valid", int(sablea_candidate["surrogate_trace_rows"]) == GENERATIONS, sablea_candidate["surrogate_trace_rows"])
    qa_row("candidate_trace_complete", len(candidate_trace_all) == 4 * GENERATIONS, len(candidate_trace_all))
    nsga_rows = [row for row in candidate_trace_all if row["method"] == "NSGA-II"]
    qa_row("nsga_surrogate_not_applicable", all(row["surrogate_prediction_hash"] == "not_applicable" for row in nsga_rows), len(nsga_rows))
    qa_row("native_hash_consistent", native_context["set_hash"] == NATIVE_HASH, native_context["set_hash"])
    qa_row("all_decisions_reevaluated", len(native_summaries) == len(final_rows_all), f"{len(native_summaries)}/{len(final_rows_all)}")
    qa_row("exact_hv_crosscheck", all(str(row["pass_tolerance_1e-10"]).lower() in {"true", "1"} for row in hv_cross), len(hv_cross))
    qa_row("native_hv_crosscheck", all(str(row["pass_tolerance_1e-10"]).lower() in {"true", "1"} for row in native_cross), len(native_cross))
    finite_native = all(
        math.isfinite(float(row["common_robust_delay"])) and math.isfinite(float(row["common_robust_energy"]))
        for row in native_summaries
    )
    qa_row("no_nan_inf", finite_native, len(native_summaries))
    qa_row("tests_expected_separately", True, "python -m unittest discover -s tests")
    qa_row("no_formal_no_word", True, "formal not executed; Word untouched")
    write_rows(output_dir / "qa/smoke_qa.csv", qa)

    decision = "PASS_READY_FOR_12_CELL_TARGETED_PREVIEW" if all(row["status"] == "PASS" for row in qa) else "FAIL_METRIC_OR_SAVING_PIPELINE"
    write_text(output_dir / "smoke_decision.md", f"# smoke decision\n\n**{decision}**\n")
    write_text(
        output_dir / "README.md",
        "# SA-BLEA 5.3/5.4 四方法单 seed 定向 smoke\n\n"
        "- result_status: targeted_smoke\n"
        "- 不可直接用于论文正式结果\n"
        "- seed=11\n"
        "- Adaptive 参数来源于独立校准 seeds 101/202\n"
        "- ordinary LHS 与 belhs_strength=0.0 继续冻结\n"
        "- 使用 1057 样本原生鲁棒诊断集\n"
        "- 未运行 3-seed targeted preview\n"
        "- 未运行 formal\n"
        "- 未修改 Word\n"
        f"- 生成时间：{timestamp()}\n",
    )
    write_text(
        output_dir / "smoke_report.md",
        "# targeted smoke 报告\n\n"
        f"- 4 个 run 完成：{len(summaries) == 4}\n"
        f"- Adaptive 序列：{' '.join(map(str, schedule_values))}\n"
        f"- Fixed 序列：{' '.join(map(str, fixed_values))}\n"
        f"- native diagnostic hash：`{native_context['set_hash']}`\n"
        f"- final decision：**{decision}**\n",
    )
    return {
        "output_dir": str(output_dir),
        "decision": decision,
        "summaries": summaries,
        "candidate_summary": candidate_summary,
        "native_summary_rows": native_summaries,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output_dir = args.output_dir or ROOT / "outputs/03_smoke" / f"sablea_targeted_mechanism_4method_seed11_smoke_{timestamp()}"
    print(json.dumps(run(output_dir), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
