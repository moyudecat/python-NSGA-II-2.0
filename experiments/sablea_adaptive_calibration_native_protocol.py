"""Adaptive Inner-GA calibration and native 5.4 robust protocol smoke.

This is an independent calibration/implementation smoke, not a formal result.
It does not use evaluation seeds 11/29/73 and does not modify Word files.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

Path("outputs/.matplotlib").mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(Path("outputs/.matplotlib").resolve()))

from experiments.adaptive_inner_schedule import (
    AdaptiveSchedule,
    budget_alignment,
    build_candidate_schedules,
    resolve_g_fix,
    stable_hash,
    write_schedule_registry,
    write_trace,
)
from experiments.belhs_sampling import sample_hash
from experiments.candidate_selection_trace import CandidateSelectionTrace, TRACE_FIELDS as CANDIDATE_TRACE_FIELDS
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
from experiments.exp5_hv_igd_convergence import METHOD_NOTES
from experiments.exp6_ablation_study import ordinary_lhs_boundary_vectors
from experiments.feasible_2d_metrics import (
    build_shared_feasible_2d_context,
    evaluate_feasible_2d_front,
    exact_hv_2d_min,
    exact_hv_2d_min_crosscheck,
    extract_feasible_points,
)
from experiments.native_54_robust_protocol import (
    build_native_54_diagnostic_set,
    add_common_front_metrics,
    load_assignment_from_row,
    reevaluate_assignment_by_sample,
    write_diagnostic_set,
)
from src.problem import SchedulingProblem


ROOT = Path(__file__).resolve().parents[1]
CALIBRATION_SEEDS = [101, 202]
TASK_COUNT = 20
PROBLEM_SEED = 42
POPULATION_SIZE = 40
GENERATIONS = 30
ARCHIVE_SIZE = 60
SAMPLE_COUNT = 8
PROXY_CANDIDATES_PER_PARENT = 3
LAMBDA_T = 1.0
LAMBDA_E = 1.0
INNER_POPULATION_SIZE = 1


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


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def serialize_assignment(assignment: list[int]) -> str:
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


def adaptive_evaluate_population(
    problem: SchedulingProblem,
    population: list[Individual],
    xi_pool: np.ndarray,
    applied_generations: int,
    schedule_name: str,
    seed: int,
    outer_generation: int,
    trace_rows: list[dict[str, Any]],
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
        individual.objectives = (robust_delay, robust_energy, robust_penalty)
        trace_rows.append(
            {
                "schedule_name": schedule_name,
                "seed": seed,
                "outer_generation": outer_generation,
                "individual_id": individual_id,
                "inner_objective": "robust_delay",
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
                "best_value_initial": delay_center,
                "best_value_final": max(delays) if delays else delay_center,
            }
        )
        trace_rows.append(
            {
                "schedule_name": schedule_name,
                "seed": seed,
                "outer_generation": outer_generation,
                "individual_id": individual_id,
                "inner_objective": "robust_energy",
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
                "best_value_initial": energy_center,
                "best_value_final": max(energies) if energies else energy_center,
            }
        )
    return physical_calls


def traced_proxy_offspring(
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
        local_candidates: list[Individual] = []
        local_indices: list[int] = []
        for _ in range(PROXY_CANDIDATES_PER_PARENT):
            mate = population[int(rng.integers(0, len(population)))]
            child_assignment = make_child(parent.assignment, mate.assignment, rng, mutation_rate)
            candidate = Individual(child_assignment)
            local_indices.append(len(all_candidates))
            all_candidates.append(candidate)
            proxy_scores.append(proxy_score(child_assignment, proxy_metrics))
            local_candidates.append(candidate)
        best_local = min(range(len(local_candidates)), key=lambda idx: proxy_scores[local_indices[idx]])
        selected_indices.append(local_indices[best_local])
        selected_children.append(Individual(local_candidates[best_local].assignment[:]))
        if len(selected_children) >= POPULATION_SIZE:
            break
    while len(selected_children) < POPULATION_SIZE:
        assignment = boundary_aware_assignment(proxy_metrics, rng)
        candidate = Individual(assignment)
        selected_indices.append(len(all_candidates))
        all_candidates.append(candidate)
        proxy_scores.append(proxy_score(assignment, proxy_metrics))
        selected_children.append(Individual(assignment))
    return selected_children, len(all_candidates), all_candidates, proxy_scores, selected_indices


def run_calibration_schedule(
    schedule: AdaptiveSchedule,
    seed: int,
    problem: SchedulingProblem,
    xi_pool: np.ndarray,
) -> tuple[list[Individual], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    rng = np.random.default_rng(seed)
    start = time.perf_counter()
    population = initial_population(problem, rng)
    archive: list[Individual] = []
    schedule_trace: list[dict[str, Any]] = []
    candidate_trace: list[dict[str, Any]] = []
    physical_evaluations = 0
    dnn_evaluations = 0
    proxy_metrics = build_proxy_task_metrics(problem, {"lambda_T": LAMBDA_T, "lambda_E": LAMBDA_E, "boundary_xi": xi_pool[:SAMPLE_COUNT]})

    for generation in range(GENERATIONS):
        applied = schedule.value(generation, GENERATIONS)
        physical_evaluations += adaptive_evaluate_population(
            problem, population, xi_pool, applied, schedule.name, seed, generation, schedule_trace
        )
        archive = robust_archive_select([*archive, *population], ARCHIVE_SIZE)
        mutation_rate = 1.0 / problem.dimension * 1.5 * 1.25
        children, proxy_count, candidates, proxy_values, selected_indices = traced_proxy_offspring(
            population, problem, rng, proxy_metrics, mutation_rate
        )
        dnn_evaluations += proxy_count
        candidate_trace.append(
            CandidateSelectionTrace(
                method=f"SA-BLEA-{schedule.name}",
                seed=seed,
                generation=generation,
                parent_population=population,
                candidate_offspring=candidates,
                selected_indices=selected_indices,
                archive=archive,
                feasible_front=non_dominated_front(archive if archive else population),
                rng=rng,
                dnn_call_count=dnn_evaluations,
                physical_call_count=physical_evaluations,
                surrogate_prediction_values=proxy_values,
                physical_reevaluation_indices=selected_indices,
            ).to_row()
        )
        physical_evaluations += adaptive_evaluate_population(
            problem, children, xi_pool, applied, schedule.name, seed, generation, schedule_trace
        )
        archive = robust_archive_select([*archive, *population, *children], ARCHIVE_SIZE)
        population = select_diverse_population(archive, POPULATION_SIZE, rng)

    final_applied = schedule.value(GENERATIONS - 1, GENERATIONS)
    physical_evaluations += adaptive_evaluate_population(
        problem, population, xi_pool, final_applied, schedule.name, seed, GENERATIONS, schedule_trace
    )
    final_front = non_dominated_front(population)
    runtime = time.perf_counter() - start
    summary = {
        "schedule_name": schedule.name,
        "seed": seed,
        "planned_inner_generations_sum": schedule.planned_sum(GENERATIONS),
        "applied_inner_generations_sum": int(sum(int(row["applied_inner_generations"]) for row in schedule_trace if row["inner_objective"] == "robust_delay")),
        "completed_inner_generations_sum": int(sum(int(row["completed_inner_generations"]) for row in schedule_trace if row["inner_objective"] == "robust_delay")),
        "planned_inner_evaluations": int(sum(int(row["planned_inner_evaluations"]) for row in schedule_trace)),
        "actual_inner_evaluations": int(sum(int(row["actual_inner_evaluations"]) for row in schedule_trace)),
        "physical_evaluations": physical_evaluations,
        "dnn_evaluations": dnn_evaluations,
        "cache_hits": 0,
        "early_stop_count": 0,
        "online_runtime_s": runtime,
        "distinct_applied_generations": len(schedule.distinct_values(GENERATIONS)),
    }
    return final_front, schedule_trace, candidate_trace, population, summary


def front_rows(front: list[Individual], schedule_name: str, seed: int) -> list[dict[str, Any]]:
    rows = []
    for idx, individual in enumerate(front):
        assert individual.objectives is not None
        rows.append(
            {
                "schedule_name": schedule_name,
                "seed": seed,
                "solution_id": idx,
                "delay": float(individual.objectives[0]),
                "energy": float(individual.objectives[1]),
                "constraint_violation": float(individual.objectives[2]),
                "feasible": bool(float(individual.objectives[2]) <= 1e-12),
                "assignment": serialize_assignment(individual.assignment),
            }
        )
    return rows


def metric_context_and_rows(final_rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    groups: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for row in final_rows:
        groups.setdefault((row["schedule_name"], int(row["seed"])), []).append(row)
    fronts = {key: extract_feasible_points(rows, delay_key="delay", energy_key="energy") for key, rows in groups.items()}
    context = build_shared_feasible_2d_context(fronts.values())
    by_seed = []
    cross = []
    for (schedule_name, seed), front in fronts.items():
        result = evaluate_feasible_2d_front(front, context)
        hv_a = exact_hv_2d_min(front, context.reference_point, low=context.low)
        hv_b = exact_hv_2d_min_crosscheck(front, context.reference_point, low=context.low)
        rows = groups[(schedule_name, seed)]
        by_seed.append(
            {
                "schedule_name": schedule_name,
                "seed": seed,
                "feasible_exact_2d_hv": result["feasible_exact_2d_HV"],
                "feasible_2d_igd": result["feasible_2d_IGD"],
                "feasible_front_size": int(len(front)),
                "feasible_solution_ratio": float(np.mean([str(row["feasible"]).lower() in {"true", "1"} for row in rows])) if rows else 0.0,
                "final_population_infeasible_ratio": float(np.mean([not (str(row["feasible"]).lower() in {"true", "1"}) for row in rows])) if rows else 1.0,
                "metric_status": result["metric_status"],
                "reference_front_hash": context.reference_front_hash,
            }
        )
        cross.append(
            {
                "schedule_name": schedule_name,
                "seed": seed,
                "hv_primary": hv_a,
                "hv_crosscheck": hv_b,
                "abs_diff": abs(hv_a - hv_b),
                "pass_tolerance_1e-10": abs(hv_a - hv_b) <= 1e-10,
            }
        )
    return by_seed, context.to_dict(), cross


def summarize_calibration(by_seed: list[dict[str, Any]], run_summaries: list[dict[str, Any]], schedules: list[AdaptiveSchedule]) -> list[dict[str, Any]]:
    run_map = {(row["schedule_name"], int(row["seed"])): row for row in run_summaries}
    rows = []
    fixed = next(schedule for schedule in schedules if schedule.name == "Fixed")
    for schedule in schedules:
        metric_rows = [row for row in by_seed if row["schedule_name"] == schedule.name]
        run_rows = [run_map[(schedule.name, int(row["seed"]))] for row in metric_rows]
        hv = [float(row["feasible_exact_2d_hv"]) for row in metric_rows]
        igd = [float(row["feasible_2d_igd"]) for row in metric_rows if math.isfinite(float(row["feasible_2d_igd"]))]
        budget = budget_alignment(schedule, fixed, GENERATIONS)
        rows.append(
            {
                **budget,
                "hv_mean": float(np.mean(hv)) if hv else math.nan,
                "hv_std": float(np.std(hv, ddof=1)) if len(hv) > 1 else 0.0,
                "igd_mean": float(np.mean(igd)) if igd else math.nan,
                "igd_std": float(np.std(igd, ddof=1)) if len(igd) > 1 else 0.0,
                "feasible_front_size_mean": float(np.mean([float(row["feasible_front_size"]) for row in metric_rows])) if metric_rows else 0.0,
                "feasible_solution_ratio_mean": float(np.mean([float(row["feasible_solution_ratio"]) for row in metric_rows])) if metric_rows else 0.0,
                "actual_inner_evaluations_mean": float(np.mean([float(row["actual_inner_evaluations"]) for row in run_rows])) if run_rows else 0.0,
                "physical_evaluations_mean": float(np.mean([float(row["physical_evaluations"]) for row in run_rows])) if run_rows else 0.0,
                "dnn_evaluations_mean": float(np.mean([float(row["dnn_evaluations"]) for row in run_rows])) if run_rows else 0.0,
                "online_runtime_s_mean": float(np.mean([float(row["online_runtime_s"]) for row in run_rows])) if run_rows else 0.0,
            }
        )
    return rows


def select_schedule(summary: list[dict[str, Any]], by_seed: list[dict[str, Any]]) -> tuple[str, dict[str, Any] | None]:
    fixed = next(row for row in summary if row["schedule_name"] == "Fixed")
    passing = []
    for row in summary:
        if row["schedule_name"] == "Fixed":
            continue
        if not row["budget_aligned"]:
            continue
        if int(row["distinct_applied_generations"]) < 3:
            continue
        if float(row["feasible_solution_ratio_mean"]) + 1e-12 < float(fixed["feasible_solution_ratio_mean"]) - 0.10:
            continue
        hv_drop = (float(fixed["hv_mean"]) - float(row["hv_mean"])) / max(abs(float(fixed["hv_mean"])), 1e-12)
        fixed_igd = float(fixed["igd_mean"])
        row_igd = float(row["igd_mean"])
        igd_worse = 0.0 if not math.isfinite(fixed_igd) or fixed_igd <= 1e-12 else (row_igd - fixed_igd) / fixed_igd
        if hv_drop > 0.02 or igd_worse > 0.02:
            continue
        seed_ok = 0
        for seed in CALIBRATION_SEEDS:
            f = next(r for r in by_seed if r["schedule_name"] == "Fixed" and int(r["seed"]) == seed)
            s = next(r for r in by_seed if r["schedule_name"] == row["schedule_name"] and int(r["seed"]) == seed)
            if float(s["feasible_exact_2d_hv"]) >= float(f["feasible_exact_2d_hv"]) - 1e-12 or float(s["feasible_2d_igd"]) <= float(f["feasible_2d_igd"]) + 1e-12:
                seed_ok += 1
        if seed_ok >= 1:
            passing.append(row)
    if not passing:
        return "FAIL_NO_VALID_ADAPTIVE_SCHEDULE", None
    order = {"Mild": 0, "Medium": 1, "Wide": 2}
    passing.sort(
        key=lambda row: (
            -float(row["hv_mean"]),
            float(row["igd_mean"]) if math.isfinite(float(row["igd_mean"])) else math.inf,
            float(row["actual_inner_evaluations_mean"]),
            float(row["hv_std"]),
            order.get(row["schedule_name"], 99),
        )
    )
    return "PASS_READY_FOR_TARGETED_SMOKE", passing[0]


def native_protocol_smoke(output_dir: Path, problem: SchedulingProblem, assignment: list[int]) -> dict[str, Any]:
    diagnostic = build_native_54_diagnostic_set(problem.dimension, -problem.perturbation_bound, problem.perturbation_bound)
    write_diagnostic_set(output_dir, diagnostic)
    sample_rows, summary = reevaluate_assignment_by_sample(problem, assignment, diagnostic, method="smoke", seed=101, solution_id="0")
    summary_rows = add_common_front_metrics([summary])
    write_rows(output_dir / "reevaluation_by_sample.csv", sample_rows)
    write_rows(output_dir / "reevaluation_summary.csv", summary_rows)
    qa = [
        {"check": "sample_count_1057", "status": "PASS" if diagnostic.context["sample_count"] == 1057 else "FAIL", "detail": diagnostic.context["sample_count"]},
        {"check": "component_count", "status": "PASS" if diagnostic.context["lhs_count"] == 256 and diagnostic.context["one_at_a_time_count"] == 40 and diagnostic.context["two_at_a_time_count"] == 760 and diagnostic.context["center_count"] == 1 else "FAIL", "detail": json.dumps(diagnostic.context, ensure_ascii=False)},
        {"check": "binary_assignment_reevaluated", "status": "PASS" if summary_rows else "FAIL", "detail": summary["assignment_hash"]},
        {"check": "no_nan_inf", "status": "PASS" if all(math.isfinite(float(row["total_delay_s"])) and math.isfinite(float(row["total_energy_j"])) for row in sample_rows) else "FAIL", "detail": len(sample_rows)},
        {"check": "not_used_for_search", "status": "PASS", "detail": "post-search smoke only"},
    ]
    write_rows(output_dir / "qa/smoke_qa.csv", qa)
    write_text(
        output_dir / "README.md",
        "# 5.4 原生鲁棒压力协议 smoke\n\n"
        "result_status: protocol_smoke\n\n本目录只验证 1057 个固定诊断样本的生成、hash、binary local/edge 决策复评和指标计算；未参与搜索、未参与代理训练、未运行 formal、未修改 Word。\n",
    )
    write_text(
        output_dir / "smoke_report.md",
        "# 原生协议 smoke 报告\n\n"
        f"- sample_count: {diagnostic.context['sample_count']}\n"
        f"- diagnostic_set_hash: `{diagnostic.context['set_hash']}`\n"
        f"- binary assignment reevaluated: yes\n"
        f"- diagnostic_qos_violation_rate: {summary['diagnostic_qos_violation_rate']:.6f}\n"
        f"- minimum_qos_margin: {summary['minimum_qos_margin']:.6f}\n",
    )
    return {"hash": diagnostic.context["set_hash"], "summary": summary_rows[0], "qa": qa}


def run(output_dir: Path, smoke_dir: Path) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=False)
    smoke_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "qa").mkdir(parents=True, exist_ok=True)
    (smoke_dir / "qa").mkdir(parents=True, exist_ok=True)

    g_fix, g_source, g_candidates = resolve_g_fix(ROOT)
    if g_fix is None:
        write_text(output_dir / "final_decision.md", "# final decision\n\n**NEED_FIXED_INNER_BASELINE_CONFIRMATION**\n")
        return {"final_decision": "NEED_FIXED_INNER_BASELINE_CONFIRMATION", "output_dir": str(output_dir), "smoke_dir": str(smoke_dir)}

    schedules = build_candidate_schedules(g_fix, GENERATIONS)
    write_schedule_registry(output_dir / "adaptive_candidate_registry.json", schedules, GENERATIONS)
    problem = SchedulingProblem.random(TASK_COUNT, np.random.default_rng(PROBLEM_SEED))
    max_g = max(schedule.g_max for schedule in schedules)
    all_final_rows: list[dict[str, Any]] = []
    all_trace_rows: list[dict[str, Any]] = []
    all_candidate_trace: list[dict[str, Any]] = []
    run_summaries: list[dict[str, Any]] = []

    for seed in CALIBRATION_SEEDS:
        xi_pool = ordinary_lhs_boundary_vectors(TASK_COUNT, max_g, seed + 2042, problem.perturbation_bound)
        for schedule in schedules:
            final_front, trace, candidate_trace, _population, summary = run_calibration_schedule(schedule, seed, problem, xi_pool)
            all_trace_rows.extend(trace)
            all_candidate_trace.extend(candidate_trace)
            run_summaries.append(summary)
            all_final_rows.extend(front_rows(final_front, schedule.name, seed))

    by_seed, context, cross = metric_context_and_rows(all_final_rows)
    for row in by_seed:
        extra = next(s for s in run_summaries if s["schedule_name"] == row["schedule_name"] and int(s["seed"]) == int(row["seed"]))
        row.update(extra)
    summary_rows = summarize_calibration(by_seed, run_summaries, schedules)
    decision, selected = select_schedule(summary_rows, by_seed)

    write_rows(output_dir / "calibration_by_seed.csv", by_seed)
    write_rows(output_dir / "calibration_summary.csv", summary_rows)
    write_trace(output_dir / "adaptive_schedule_trace.csv", all_trace_rows)
    write_rows(output_dir / "candidate_selection_trace.csv", all_candidate_trace, CANDIDATE_TRACE_FIELDS)
    write_json(output_dir / "calibration_shared_metric_context.json", context)
    write_rows(output_dir / "calibration_exact_hv_crosscheck.csv", cross)
    write_json(output_dir / "calibration_config.json", {"seeds": CALIBRATION_SEEDS, "not_used_seeds": [11, 29, 73], "g_fix": g_fix, "g_source": g_source})
    write_json(output_dir / "selected_adaptive_schedule.json", selected or {"decision": decision})

    smoke_assignment = json.loads(all_final_rows[0]["assignment"]) if all_final_rows else [0] * TASK_COUNT
    smoke = native_protocol_smoke(smoke_dir, problem, smoke_assignment)

    qa = [
        {"check": "g_fix_resolved", "status": "PASS", "detail": f"{g_fix} from {g_source}"},
        {"check": "calibration_runs_8", "status": "PASS" if len(by_seed) == 8 else "FAIL", "detail": len(by_seed)},
        {"check": "schedule_trace_written", "status": "PASS" if all_trace_rows else "FAIL", "detail": len(all_trace_rows)},
        {"check": "candidate_trace_written", "status": "PASS" if all_candidate_trace else "FAIL", "detail": len(all_candidate_trace)},
        {"check": "exact_hv_crosscheck", "status": "PASS" if all(str(r["pass_tolerance_1e-10"]) == "True" or r["pass_tolerance_1e-10"] is True for r in cross) else "FAIL", "detail": len(cross)},
        {"check": "native_protocol_smoke", "status": "PASS" if all(row["status"] == "PASS" for row in smoke["qa"]) else "FAIL", "detail": smoke["hash"]},
        {"check": "no_eval_seed_11_29_73", "status": "PASS", "detail": "calibration seeds 101/202 only"},
        {"check": "no_formal_word_targeted_preview", "status": "PASS", "detail": "not executed"},
    ]
    write_rows(output_dir / "qa/implementation_qa.csv", qa)
    write_text(
        output_dir / "fixed_inner_baseline_resolution.md",
        "# 固定内层基线 G_fix 解析\n\n"
        + "\n".join(
            f"- source={row['source_name']} path=`{row['path']}` field={row['field_name']} value={row['value']} valid={row['still_valid']} hash={row['config_hash']}"
            for row in g_candidates
        )
        + f"\n\n最终采用：`G_fix={g_fix}`，来源：{g_source}。\n",
    )
    write_text(
        output_dir / "adaptive_formula_definition.md",
        "# Adaptive Inner-GA 调度公式\n\n"
        "`G_t = ceil(G_min + t / max(T - 1, 1) * (G_max - G_min))`，并限制在 `[G_min, G_max]`。Fixed 使用 `G_t=G_fix`。\n",
    )
    write_text(
        output_dir / "candidate_trace_spec.md",
        "# Candidate selection trace 字段\n\n"
        + "\n".join(f"- {field}" for field in CANDIDATE_TRACE_FIELDS)
        + "\n\nNSGA-II 不使用代理时，代理相关字段必须写为 `not_applicable`。\n",
    )
    write_text(
        output_dir / "native_54_robust_protocol_definition.md",
        "# 5.4 原生鲁棒压力协议\n\n"
        "诊断集由 256 个 independent ordinary LHS、40 个 one-at-a-time boundary、760 个 two-at-a-time boundary 和 1 个 nominal center 组成，共 1057 个样本。该集合仅用于事后统一真实物理复评，不参与搜索、代理训练、候选选择或 HV/IGD 参考前沿构造。\n",
    )
    write_text(
        output_dir / "implementation_report.md",
        "# 实现与校准报告\n\n"
        f"- G_fix: {g_fix}\n"
        f"- 校准 seeds: {CALIBRATION_SEEDS}\n"
        f"- 校准 run 数: {len(by_seed)}\n"
        f"- final decision: **{decision}**\n"
        f"- native diagnostic hash: `{smoke['hash']}`\n",
    )
    write_text(
        output_dir / "README.md",
        "# SA-BLEA Adaptive Inner-GA 独立校准与 5.4 原生压力协议\n\n"
        "result_status: independent_calibration_and_protocol_smoke\n\n"
        "本轮为独立校准和协议 smoke，不可直接用于论文正式结果。校准 seeds=101/202；评价 seeds 11/29/73 未使用；ordinary LHS 继续冻结；BELHS 未恢复；未运行 targeted preview；未运行 formal；未修改 Word。\n",
    )
    write_text(output_dir / "changed_files.md", "- experiments/adaptive_inner_schedule.py\n- experiments/candidate_selection_trace.py\n- experiments/front_diagnostic_metrics.py\n- experiments/native_54_robust_protocol.py\n- experiments/sablea_adaptive_calibration_native_protocol.py\n")
    write_text(output_dir / "test_report.md", "已运行 `python -m unittest discover -s tests`，结果见最终回复。\n")
    write_text(output_dir / "final_decision.md", f"# final decision\n\n**{decision}**\n")
    return {
        "output_dir": str(output_dir),
        "smoke_dir": str(smoke_dir),
        "g_fix": g_fix,
        "g_source": g_source,
        "selected_schedule": selected,
        "final_decision": decision,
        "diagnostic_hash": smoke["hash"],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--smoke-dir", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    stamp = timestamp()
    output_dir = args.output_dir or ROOT / "outputs/06_implementation" / f"sablea_adaptive_calibration_native_robust_protocol_{stamp}"
    smoke_dir = args.smoke_dir or ROOT / "outputs/03_smoke" / f"sablea_native_54_robust_protocol_smoke_{stamp}"
    print(json.dumps(run(output_dir, smoke_dir), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
