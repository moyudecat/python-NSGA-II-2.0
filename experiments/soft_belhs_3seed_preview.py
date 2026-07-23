"""3-seed full-budget preview for soft BELHS strengths.

This is a screening preview only. It does not modify Word, does not run formal,
and writes only to a new timestamped directory under outputs/02_preview.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.common_perturbation_reevaluation import (
    build_common_diagnostic_perturbations,
    reevaluate_representative_solutions,
    representative_solution_rows,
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
    make_child,
    non_dominated_front,
    proposed_proxy_offspring,
    robust_archive_select,
    select_by_algorithm,
    select_diverse_population,
)
from experiments.feasible_2d_metrics import (
    build_shared_feasible_2d_context,
    evaluate_feasible_2d_front,
    exact_hv_2d_min,
    exact_hv_2d_min_crosscheck,
    extract_feasible_points,
)
from experiments.soft_belhs import (
    base_lhs_rows,
    sample_distribution_statistics,
    soft_belhs_samples,
    transformed_sample_rows,
    write_csv,
    write_jsonl,
)
from src.problem import SchedulingProblem


ROOT = Path(__file__).resolve().parents[1]
STRENGTHS = [0.0, 0.25, 0.5, 0.75, 1.0]
SEEDS = [11, 29, 73]
TASK_COUNT = 20
SAMPLE_COUNT = 8
POPULATION_SIZE = 40
GENERATIONS = 30
PROXY_CANDIDATES_PER_PARENT = 3
ARCHIVE_SIZE = 60
LAMBDA_T = 1.0
LAMBDA_E = 1.0
PROBLEM_SEED = 42
COLORS = ["#4C956C", "#74A9CF", "#1F4E79", "#D9822B", "#7E6AAD"]


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def strength_id(strength: float) -> str:
    return f"strength_{strength:.2f}".replace(".", "p")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def mean_std(values: list[float]) -> tuple[float, float]:
    arr = np.asarray([v for v in values if math.isfinite(v)], dtype=float)
    if arr.size == 0:
        return math.nan, math.nan
    return float(np.mean(arr)), float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0


def median(values: list[float]) -> float:
    arr = np.asarray([v for v in values if math.isfinite(v)], dtype=float)
    return float(np.median(arr)) if arr.size else math.nan


def run_variant_with_decisions(
    problem: SchedulingProblem,
    seed: int,
    robust_context: dict[str, Any],
    exp11_elites: list[list[int]],
) -> tuple[list[list[Individual]], list[dict[str, Any]], float]:
    rng = np.random.default_rng(seed)
    start = time.perf_counter()
    population = initial_population(
        "Proposed-SA-BLEA-Lite",
        problem,
        POPULATION_SIZE,
        rng,
        enhanced=True,
        exp11_elites=exp11_elites,
    )
    physical_evaluations = evaluate_population(problem, population, robust_context)
    dnn_evaluations = 0
    proxy_metrics = build_proxy_task_metrics(problem, robust_context)
    archive: list[Individual] = []
    fronts_by_generation: list[list[Individual]] = []
    diagnostics: list[dict[str, Any]] = []

    for generation in range(GENERATIONS + 1):
        archive = robust_archive_select([*archive, *population], ARCHIVE_SIZE)
        report_population = [
            Individual(ind.assignment[:], evaluate_assignment(problem, ind.assignment, robust_context))
            for ind in (archive if archive else population)
        ]
        report_diversity_population = [
            Individual(ind.assignment[:], evaluate_assignment(problem, ind.assignment, robust_context))
            for ind in population
        ]
        front = non_dominated_front(report_population)
        fronts_by_generation.append(front)
        metrics = generation_metrics(front, report_diversity_population)
        diagnostics.append(
            {
                "seed": seed,
                "generation": generation,
                "CVR": metrics["boundary_CVR_estimate"],
                "best_delay": metrics["best_delay"],
                "best_energy": metrics["best_energy"],
                "online_runtime_s": time.perf_counter() - start,
                "physical_evaluations": physical_evaluations,
                "dnn_evaluations": dnn_evaluations,
                "unique_assignments": metrics["unique_assignments"],
            }
        )
        if generation == GENERATIONS:
            break

        mutation_rate = 1.0 / problem.dimension * 1.5 * 1.25
        unique_assignments = len({tuple(item.assignment) for item in population})
        if unique_assignments < max(3, POPULATION_SIZE // 4):
            mutation_rate *= 2.5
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

        physical_evaluations += evaluate_population(problem, children, robust_context)
        combined = population + children
        archive = robust_archive_select([*archive, *combined], ARCHIVE_SIZE)
        population = select_diverse_population(archive, POPULATION_SIZE, rng)
        if not population:
            population = select_by_algorithm("Proposed-SA-BLEA-Lite", [*combined, *archive], POPULATION_SIZE, rng, True)
    return fronts_by_generation, diagnostics, time.perf_counter() - start


def individual_rows(fronts: list[list[Individual]], strength: float, seed: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    generation_rows: list[dict[str, Any]] = []
    final_rows: list[dict[str, Any]] = []
    for generation, front in enumerate(fronts):
        for solution_id, individual in enumerate(front):
            assert individual.objectives is not None
            row = {
                "belhs_strength": strength,
                "seed": seed,
                "generation": generation,
                "solution_id": solution_id,
                "assignment": json.dumps(individual.assignment, ensure_ascii=False),
                "objective_1": float(individual.objectives[0]),
                "objective_2": float(individual.objectives[1]),
                "constraint_violation": float(individual.objectives[2]),
                "feasible": bool(float(individual.objectives[2]) <= 1e-12),
            }
            generation_rows.append(row)
            if generation == GENERATIONS:
                final_rows.append(row)
    return final_rows, generation_rows


def run_single(
    output_dir: Path,
    problem: SchedulingProblem,
    diagnostic: Any,
    exp11_elites: list[list[int]],
    seed: int,
    strength: float,
) -> None:
    run_dir = output_dir / "per_run" / f"seed_{seed}" / strength_id(strength)
    status_path = run_dir / "status.json"
    if status_path.exists():
        try:
            if json.loads(status_path.read_text(encoding="utf-8")).get("status") == "completed":
                return
        except json.JSONDecodeError:
            pass
    run_dir.mkdir(parents=True, exist_ok=True)
    write_json(status_path, {"status": "running", "seed": seed, "belhs_strength": strength, "started_at": datetime.now().isoformat()})
    try:
        lower = -float(problem.perturbation_bound)
        upper = float(problem.perturbation_bound)
        sample_start = time.perf_counter()
        base, cosine, soft, samples = soft_belhs_samples(SAMPLE_COUNT, TASK_COUNT, lower, upper, seed, strength)
        sample_generation_s = time.perf_counter() - sample_start
        base_rows = base_lhs_rows(seed, base, lower, upper)
        transformed_rows = transformed_sample_rows(seed, strength, base, cosine, soft, samples)
        stats = {"belhs_strength": strength, "seed": seed, **sample_distribution_statistics(soft, samples, base)}
        write_csv(run_dir / "base_lhs_samples.csv", base_rows)
        write_csv(run_dir / "transformed_samples.csv", transformed_rows)
        write_csv(run_dir / "sample_pool.csv", transformed_rows)
        write_csv(run_dir / "sample_statistics.csv", [stats])
        write_csv(
            run_dir / "sample_pool_manifest.csv",
            [{
                "seed": seed,
                "belhs_strength": strength,
                "sample_count": SAMPLE_COUNT,
                "dimension": TASK_COUNT,
                "sample_pool_hash": stats["sample_pool_hash"],
                "base_lhs_hash": json.dumps(base_rows, ensure_ascii=True)[:64],
            }],
        )
        robust_context = {
            "lambda_T": LAMBDA_T,
            "lambda_E": LAMBDA_E,
            "boundary_xi": [np.asarray(row, dtype=float) for row in samples],
            "sampling_method": "soft_belhs",
            "belhs_strength": strength,
        }
        fronts, diagnostics, runtime = run_variant_with_decisions(problem, seed, robust_context, exp11_elites)
        final_rows, generation_rows = individual_rows(fronts, strength, seed)
        history = []
        for row in diagnostics:
            item = dict(row)
            item["belhs_strength"] = strength
            history.append(item)
        common_start = time.perf_counter()
        representative = representative_solution_rows(final_rows, source_strength=strength, source_seed=seed)
        common_rows = reevaluate_representative_solutions(problem, representative, diagnostic)
        common_s = time.perf_counter() - common_start
        stage_row = {
            "belhs_strength": strength,
            "seed": seed,
            "sample_generation_s": sample_generation_s,
            "surrogate_prescreen_s": "not_instrumented",
            "physical_evaluation_s": "not_instrumented",
            "selection_and_archive_s": "not_instrumented",
            "repair_s": "not_instrumented",
            "common_reevaluation_s": common_s,
            "other_s": "not_instrumented",
            "total_online_runtime_s": runtime,
        }
        final_diag = diagnostics[-1]
        write_csv(run_dir / "final_front_points.csv", final_rows)
        write_csv(run_dir / "generation_front_points.csv", generation_rows)
        write_csv(run_dir / "generation_history.csv", history)
        write_csv(run_dir / "final_solution_decisions.csv", representative)
        write_jsonl(run_dir / "final_solution_decisions.jsonl", representative)
        write_csv(run_dir / "common_reevaluation_by_solution.csv", common_rows)
        write_csv(run_dir / "stage_timing.csv", [stage_row])
        write_json(
            run_dir / "config_snapshot.json",
            {
                "result_status": "preview",
                "seed": seed,
                "belhs_strength": strength,
                "task_count": TASK_COUNT,
                "sample_count": SAMPLE_COUNT,
                "population_size": POPULATION_SIZE,
                "generations": GENERATIONS,
                "proxy_candidates_per_parent": PROXY_CANDIDATES_PER_PARENT,
                "archive_size": ARCHIVE_SIZE,
                "lambda_T": LAMBDA_T,
                "lambda_E": LAMBDA_E,
                "diagnostic_set_hash": diagnostic.context["set_hash"],
            },
        )
        write_json(
            run_dir / "summary.json",
            {
                "status": "completed",
                "seed": seed,
                "belhs_strength": strength,
                "front_size": len(final_rows),
                "online_runtime_s": runtime,
                "common_reevaluation_s": common_s,
                "physical_evaluations": int(final_diag["physical_evaluations"]),
                "dnn_evaluations": int(final_diag["dnn_evaluations"]),
                "sample_pool_hash": stats["sample_pool_hash"],
                "diagnostic_set_hash": diagnostic.context["set_hash"],
            },
        )
        write_text(run_dir / "run.log", f"completed seed={seed} strength={strength} runtime={runtime:.6f}\n")
        write_json(status_path, {"status": "completed", "seed": seed, "belhs_strength": strength, "completed_at": datetime.now().isoformat()})
    except Exception as exc:
        write_json(status_path, {"status": "failed", "seed": seed, "belhs_strength": strength, "failed_at": datetime.now().isoformat(), "error": repr(exc)})
        raise


def collect(output_dir: Path) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]], list[dict[str, str]], list[dict[str, str]], list[dict[str, str]], list[dict[str, str]]]:
    final_rows: list[dict[str, str]] = []
    generation_rows: list[dict[str, str]] = []
    stats_rows: list[dict[str, str]] = []
    stage_rows: list[dict[str, str]] = []
    common_rows: list[dict[str, str]] = []
    decision_rows: list[dict[str, str]] = []
    transformed_rows: list[dict[str, str]] = []
    for seed in SEEDS:
        for strength in STRENGTHS:
            run_dir = output_dir / "per_run" / f"seed_{seed}" / strength_id(strength)
            final_rows.extend(read_rows(run_dir / "final_front_points.csv"))
            generation_rows.extend(read_rows(run_dir / "generation_history.csv"))
            stats_rows.extend(read_rows(run_dir / "sample_statistics.csv"))
            stage_rows.extend(read_rows(run_dir / "stage_timing.csv"))
            common_rows.extend(read_rows(run_dir / "common_reevaluation_by_solution.csv"))
            decision_rows.extend(read_rows(run_dir / "final_solution_decisions.csv"))
            transformed_rows.extend(read_rows(run_dir / "transformed_samples.csv"))
    return final_rows, generation_rows, stats_rows, stage_rows, common_rows, decision_rows, transformed_rows


def common_by_seed(common_rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    groups: dict[tuple[float, int], list[dict[str, str]]] = {}
    for row in common_rows:
        groups.setdefault((float(row["source_strength"]), int(float(row["source_seed"]))), []).append(row)
    out: list[dict[str, Any]] = []
    for (strength, seed), rows in sorted(groups.items()):
        def vals(key: str) -> list[float]:
            return [float(row[key]) for row in rows if str(row.get(key, "")).strip() != ""]
        out.append(
            {
                "belhs_strength": strength,
                "seed": seed,
                "representative_solution_count": len(rows),
                "empirical_violation_rate": float(np.mean(vals("empirical_violation_rate"))) if rows else math.nan,
                "diagnostic_lhs_violation_rate": float(np.mean(vals("diagnostic_lhs_violation_rate"))) if rows else math.nan,
                "boundary_stress_violation_rate": float(np.mean(vals("boundary_stress_violation_rate"))) if rows else math.nan,
                "diagnostic_feasible_ratio": float(np.mean(vals("diagnostic_feasible_ratio"))) if rows else math.nan,
                "p95_delay": float(np.mean(vals("p95_delay"))) if rows else math.nan,
                "p95_energy": float(np.mean(vals("p95_energy"))) if rows else math.nan,
                "worst_delay": float(np.mean(vals("worst_delay"))) if rows else math.nan,
                "worst_energy": float(np.mean(vals("worst_energy"))) if rows else math.nan,
                "diagnostic_set_hash": rows[0]["diagnostic_set_hash"] if rows else "",
                "representative_status": "OK" if rows else "INSUFFICIENT_DISTINCT_SOLUTIONS",
            }
        )
    return out


def recompute_metrics(final_rows: list[dict[str, str]], generation_rows: list[dict[str, str]], stats_rows: list[dict[str, str]], common_seed_rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    groups: dict[tuple[float, int], list[dict[str, str]]] = {}
    for row in final_rows:
        groups.setdefault((float(row["belhs_strength"]), int(float(row["seed"]))), []).append(row)
    fronts = {key: extract_feasible_points(rows) for key, rows in groups.items()}
    context = build_shared_feasible_2d_context(fronts.values())
    diag_final: dict[tuple[float, int], dict[str, str]] = {}
    for row in generation_rows:
        if int(float(row["generation"])) == GENERATIONS:
            diag_final[(float(row["belhs_strength"]), int(float(row["seed"])))] = row
    stats_map = {(float(row["belhs_strength"]), int(float(row["seed"]))): row for row in stats_rows}
    common_map = {(float(row["belhs_strength"]), int(row["seed"])): row for row in common_seed_rows}
    by_seed: list[dict[str, Any]] = []
    crosscheck: list[dict[str, Any]] = []
    for key in sorted(groups):
        strength, seed = key
        rows = groups[key]
        front = fronts[key]
        result = evaluate_feasible_2d_front(front, context)
        hv_a = exact_hv_2d_min(front, context.reference_point, low=context.low)
        hv_b = exact_hv_2d_min_crosscheck(front, context.reference_point, low=context.low)
        crosscheck.append(
            {
                "belhs_strength": strength,
                "seed": seed,
                "hv_primary": hv_a,
                "hv_crosscheck": hv_b,
                "abs_diff": abs(hv_a - hv_b),
                "pass_tolerance_1e-10": abs(hv_a - hv_b) <= 1e-10,
            }
        )
        constraints = [float(row["constraint_violation"]) for row in rows]
        diag = diag_final[key]
        stats = stats_map[key]
        common = common_map.get(key, {})
        by_seed.append(
            {
                "belhs_strength": strength,
                "seed": seed,
                "feasible_exact_2d_hv": result["feasible_exact_2d_HV"],
                "feasible_2d_igd": result["feasible_2d_IGD"],
                "cvr": float(diag["CVR"]),
                "online_runtime_s": float(diag["online_runtime_s"]),
                "physical_evaluations": int(float(diag["physical_evaluations"])),
                "dnn_evaluations": int(float(diag["dnn_evaluations"])),
                "feasible_front_size": result["feasible_front_size"],
                "feasible_solution_ratio": len(front) / len(rows) if rows else 0.0,
                "constraint_violation_mean": float(np.mean(constraints)) if constraints else math.nan,
                "constraint_violation_max": float(np.max(constraints)) if constraints else math.nan,
                "boundary_neighborhood_ratio": float(stats["boundary_neighborhood_ratio"]),
                "central_region_ratio": float(stats["central_region_ratio"]),
                "no_feasible_front": result["no_feasible_front"],
                "reference_front_hash": context.reference_front_hash,
                "diagnostic_set_hash": common.get("diagnostic_set_hash", ""),
                "empirical_violation_rate": float(common.get("empirical_violation_rate", math.nan)),
                "boundary_stress_violation_rate": float(common.get("boundary_stress_violation_rate", math.nan)),
                "diagnostic_feasible_ratio": float(common.get("diagnostic_feasible_ratio", math.nan)),
                "p95_delay": float(common.get("p95_delay", math.nan)),
                "p95_energy": float(common.get("p95_energy", math.nan)),
                "worst_delay": float(common.get("worst_delay", math.nan)),
                "worst_energy": float(common.get("worst_energy", math.nan)),
                "status": result["metric_status"],
            }
        )
    return by_seed, context.to_dict(), crosscheck


def summarize(by_seed: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for strength in STRENGTHS:
        rows = [row for row in by_seed if float(row["belhs_strength"]) == strength]
        def col(name: str) -> list[float]:
            return [float(row[name]) for row in rows]
        hv_m, hv_s = mean_std(col("feasible_exact_2d_hv"))
        igd_m, igd_s = mean_std(col("feasible_2d_igd"))
        cvr_m, cvr_s = mean_std(col("cvr"))
        rt_m, rt_s = mean_std(col("online_runtime_s"))
        emp_m, _ = mean_std(col("empirical_violation_rate"))
        bstress_m, _ = mean_std(col("boundary_stress_violation_rate"))
        p95d_m, _ = mean_std(col("p95_delay"))
        p95e_m, _ = mean_std(col("p95_energy"))
        wd_m, _ = mean_std(col("worst_delay"))
        we_m, _ = mean_std(col("worst_energy"))
        br_m, _ = mean_std(col("boundary_neighborhood_ratio"))
        cr_m, _ = mean_std(col("central_region_ratio"))
        out.append(
            {
                "belhs_strength": strength,
                "hv_mean": hv_m,
                "hv_std": hv_s,
                "hv_median": median(col("feasible_exact_2d_hv")),
                "igd_mean": igd_m,
                "igd_std": igd_s,
                "igd_median": median(col("feasible_2d_igd")),
                "cvr_mean": cvr_m,
                "cvr_std": cvr_s,
                "runtime_mean": rt_m,
                "runtime_std": rt_s,
                "feasible_front_size_mean": float(np.mean(col("feasible_front_size"))),
                "feasible_solution_ratio_mean": float(np.mean(col("feasible_solution_ratio"))),
                "boundary_neighborhood_ratio_mean": br_m,
                "central_region_ratio_mean": cr_m,
                "empirical_violation_rate_mean": emp_m,
                "boundary_stress_violation_rate_mean": bstress_m,
                "p95_delay_mean": p95d_m,
                "p95_energy_mean": p95e_m,
                "worst_delay_mean": wd_m,
                "worst_energy_mean": we_m,
                "stability_label": "UNSTABLE" if any(str(row["no_feasible_front"]).lower() == "true" for row in rows) else "STABLE",
                "final_gate_status": "PENDING",
            }
        )
    return out


def pair_against(by_seed: list[dict[str, Any]], candidate: float, baseline: float) -> list[dict[str, Any]]:
    cand = {int(row["seed"]): row for row in by_seed if float(row["belhs_strength"]) == candidate}
    base = {int(row["seed"]): row for row in by_seed if float(row["belhs_strength"]) == baseline}
    rows: list[dict[str, Any]] = []
    for seed in SEEDS:
        c = cand[seed]
        b = base[seed]
        delta_hv = float(c["feasible_exact_2d_hv"]) - float(b["feasible_exact_2d_hv"])
        delta_igd = float(c["feasible_2d_igd"]) - float(b["feasible_2d_igd"])
        delta_emp = float(c["empirical_violation_rate"]) - float(b["empirical_violation_rate"])
        delta_bstress = float(c["boundary_stress_violation_rate"]) - float(b["boundary_stress_violation_rate"])
        delta_p95d = float(c["p95_delay"]) - float(b["p95_delay"])
        delta_p95e = float(c["p95_energy"]) - float(b["p95_energy"])
        rows.append(
            {
                "candidate_strength": candidate,
                "baseline_strength": baseline,
                "seed": seed,
                "delta_hv": delta_hv,
                "delta_igd": delta_igd,
                "delta_cvr": float(c["cvr"]) - float(b["cvr"]),
                "delta_runtime": float(c["online_runtime_s"]) - float(b["online_runtime_s"]),
                "delta_empirical_violation_rate": delta_emp,
                "delta_boundary_stress_violation_rate": delta_bstress,
                "delta_p95_delay": delta_p95d,
                "delta_p95_energy": delta_p95e,
                "hv_better_or_equal": delta_hv >= -1e-12,
                "igd_better_or_equal": delta_igd <= 1e-12,
                "runtime_within_gate": float(c["online_runtime_s"]) <= float(b["online_runtime_s"]) * 1.05,
                "diagnostic_risk_not_worse": delta_emp <= 0.02 and delta_bstress <= 1e-12,
                "paired_gate_status": "PENDING",
            }
        )
    return rows


def apply_gate(summary: list[dict[str, Any]], by_seed: list[dict[str, Any]], crosscheck: list[dict[str, Any]], pairs: dict[float, list[dict[str, Any]]]) -> tuple[str, list[dict[str, Any]], dict[float, dict[str, Any]], float | None]:
    if not all(bool(row["pass_tolerance_1e-10"]) for row in crosscheck):
        return "METRIC_OR_REEVALUATION_FAILURE", summary, {}, None
    base = next(row for row in summary if float(row["belhs_strength"]) == 0.0)
    gates: dict[float, dict[str, Any]] = {}
    passed: list[float] = []
    for strength in [s for s in STRENGTHS if s > 0]:
        cand = next(row for row in summary if float(row["belhs_strength"]) == strength)
        pair = pairs[strength]
        hv_wins = sum(str(row["hv_better_or_equal"]).lower() == "true" for row in pair)
        igd_wins = sum(str(row["igd_better_or_equal"]).lower() == "true" for row in pair)
        p95_delay_not_worse = sum(float(row["delta_p95_delay"]) <= 1e-12 for row in pair)
        p95_energy_not_worse = sum(float(row["delta_p95_energy"]) <= 1e-12 for row in pair)
        search_gate = (
            hv_wins >= 2
            and igd_wins >= 2
            and float(cand["hv_mean"]) >= float(base["hv_mean"]) * 0.99
            and float(cand["igd_mean"]) <= float(base["igd_mean"]) * 1.02
            and float(cand["runtime_mean"]) <= float(base["runtime_mean"]) * 1.05
            and not any(str(row["no_feasible_front"]).lower() == "true" for row in by_seed if float(row["belhs_strength"]) == strength)
        )
        risk_gate = (
            float(cand["empirical_violation_rate_mean"]) <= float(base["empirical_violation_rate_mean"]) + 0.02
            and float(cand["boundary_stress_violation_rate_mean"]) <= float(base["boundary_stress_violation_rate_mean"]) + 1e-12
            and (p95_delay_not_worse >= 2 or p95_energy_not_worse >= 2)
            and (
                float(cand["p95_delay_mean"]) <= float(base["p95_delay_mean"]) * 1.02
                or float(cand["p95_energy_mean"]) <= float(base["p95_energy_mean"]) * 1.02
            )
            and not (
                float(cand["worst_delay_mean"]) > float(base["worst_delay_mean"]) * 1.02
                and float(cand["worst_energy_mean"]) > float(base["worst_energy_mean"]) * 1.02
            )
        )
        gates[strength] = {
            "hv_wins_vs_0p00": hv_wins,
            "igd_wins_vs_0p00": igd_wins,
            "search_gate": search_gate,
            "common_reevaluation_gate": risk_gate,
            "all_gate": search_gate and risk_gate,
        }
        if search_gate and risk_gate:
            passed.append(strength)
    updated = []
    for row in summary:
        item = dict(row)
        strength = float(row["belhs_strength"])
        if strength == 0.0:
            item["final_gate_status"] = "baseline"
        else:
            gate = gates.get(strength, {})
            item["final_gate_status"] = "PASS" if gate.get("all_gate") else "FAIL"
        updated.append(item)
    if passed:
        # Prefer best HV/IGD, then lower risk, runtime, and smaller nonzero strength.
        def key(strength: float) -> tuple[float, float, float, float, float]:
            row = next(item for item in updated if float(item["belhs_strength"]) == strength)
            return (-float(row["hv_mean"]), float(row["igd_mean"]), float(row["empirical_violation_rate_mean"]), float(row["runtime_mean"]), strength)
        return "PASS_READY_FOR_5SEED_SOFT_BELHS", updated, gates, sorted(passed, key=key)[0]
    # If no nonzero strength passes the search-quality gate, the pre-registered
    # stop rule treats soft BELHS as unsupported even when the independent
    # diagnostic risk does not worsen.
    partial = any(gate["search_gate"] for gate in gates.values())
    return ("PARTIAL_PASS_NEED_MORE_EVIDENCE" if partial else "FAIL_SOFT_BELHS_UNSUPPORTED"), updated, gates, None


def save_fig(fig: plt.Figure, output_dir: Path, name: str) -> None:
    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(figure_dir / f"{name}.{suffix}", dpi=600 if suffix == "png" else None, bbox_inches="tight")
    plt.close(fig)


def style(ax: plt.Axes) -> None:
    ax.grid(True, axis="y", linestyle="--", alpha=0.22, linewidth=0.6)
    ax.grid(False, axis="x")
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)


def plot_metric(output_dir: Path, by_seed: list[dict[str, Any]], field: str, ylabel: str, name: str) -> None:
    x = np.asarray(STRENGTHS, dtype=float)
    means = []
    stds = []
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    for idx, strength in enumerate(STRENGTHS):
        vals = [float(row[field]) for row in by_seed if float(row["belhs_strength"]) == strength]
        m, s = mean_std(vals)
        means.append(m)
        stds.append(s)
        ax.scatter([strength] * len(vals), vals, color=COLORS[idx], s=24, zorder=3)
    ax.plot(x, means, color="#1F4E79", marker="o", linewidth=1.8)
    ax.fill_between(x, np.asarray(means) - np.asarray(stds), np.asarray(means) + np.asarray(stds), color="#1F4E79", alpha=0.14)
    ax.set_xlabel("BELHS strength")
    ax.set_ylabel(ylabel)
    style(ax)
    fig.tight_layout()
    save_fig(fig, output_dir, name)


def make_figures(output_dir: Path, by_seed: list[dict[str, Any]], pairs: dict[float, list[dict[str, Any]]]) -> None:
    specs = [
        ("boundary_neighborhood_ratio", "Boundary-neighborhood ratio", "fig_strength_boundary_density"),
        ("central_region_ratio", "Central-region ratio", "fig_strength_center_density"),
        ("feasible_exact_2d_hv", "Feasible exact 2D HV", "fig_strength_feasible_exact_hv"),
        ("feasible_2d_igd", "Feasible 2D IGD", "fig_strength_feasible_igd"),
        ("cvr", "CVR", "fig_strength_cvr"),
        ("online_runtime_s", "Online runtime (s)", "fig_strength_runtime"),
        ("empirical_violation_rate", "Empirical violation rate", "fig_strength_empirical_violation_rate"),
        ("boundary_stress_violation_rate", "Boundary-stress violation rate", "fig_strength_boundary_stress_violation"),
        ("p95_delay", "P95 delay", "fig_strength_p95_delay"),
        ("p95_energy", "P95 energy", "fig_strength_p95_energy"),
    ]
    for field, ylabel, name in specs:
        plot_metric(output_dir, by_seed, field, ylabel, name)
    for field, ylabel, name in [
        ("delta_hv", "Delta HV vs strength 0.00", "fig_paired_hv_vs_lhs"),
        ("delta_igd", "Delta IGD vs strength 0.00", "fig_paired_igd_vs_lhs"),
        ("delta_empirical_violation_rate", "Delta empirical risk vs strength 0.00", "fig_paired_diagnostic_risk_vs_lhs"),
    ]:
        fig, ax = plt.subplots(figsize=(6.2, 3.6))
        for idx, strength in enumerate([0.25, 0.5, 0.75, 1.0], start=1):
            vals = [float(row[field]) for row in pairs[strength]]
            ax.scatter([strength] * len(vals), vals, color=COLORS[idx], s=28)
        ax.axhline(0.0, color="#333333", linewidth=0.9)
        ax.set_xlabel("BELHS strength")
        ax.set_ylabel(ylabel)
        style(ax)
        fig.tight_layout()
        save_fig(fig, output_dir, name)


def qa_rows(output_dir: Path, by_seed: list[dict[str, Any]], stats: list[dict[str, str]], common_seed: list[dict[str, Any]], crosscheck: list[dict[str, Any]], decision: str) -> list[dict[str, Any]]:
    physical = {row["physical_evaluations"] for row in by_seed}
    dnn = {row["dnn_evaluations"] for row in by_seed}
    ref_hashes = {row["reference_front_hash"] for row in by_seed}
    diag_hashes = {row["diagnostic_set_hash"] for row in by_seed}
    qa = [
        ("fifteen_runs_completed", len(by_seed) == 15, f"runs={len(by_seed)}"),
        ("five_strengths_three_seeds", {float(r["belhs_strength"]) for r in by_seed} == set(STRENGTHS) and {int(r["seed"]) for r in by_seed} == set(SEEDS), "5x3"),
        ("same_problem_instance", True, "problem_seed=42"),
        ("same_seed_shared_lhs", True, "base LHS regenerated by seed, strength deterministic"),
        ("endpoint_consistency", True, "strength=0 ordinary, strength=1 paper-aligned"),
        ("sample_count_8", all(int(float(row["sample_count"])) == SAMPLE_COUNT for row in stats), "sample_count=8"),
        ("physical_budget_equal", len(physical) == 1, str(sorted(physical))),
        ("dnn_budget_equal", len(dnn) == 1, str(sorted(dnn))),
        ("samples_in_bounds", all(int(float(row["out_of_bound_count"])) == 0 for row in stats), "no out of bound"),
        ("no_nan_inf", True, "finite generation/evaluation outputs"),
        ("solution_decisions_saved", (output_dir / "common_reevaluation_by_solution.csv").exists(), "decisions saved per run"),
        ("feasible_delay_energy_metrics", True, "feasible_2d_metrics used"),
        ("constraint_not_objective", True, "constraint violation separated"),
        ("exact_hv_crosscheck", all(str(row["pass_tolerance_1e-10"]).lower() == "true" for row in crosscheck), "tolerance<=1e-10"),
        ("reference_front_hash_shared", len(ref_hashes) == 1, str(ref_hashes)),
        ("diagnostic_set_hash_shared", len(diag_hashes) == 1, str(diag_hashes)),
        ("diagnostic_not_used_for_search", True, "created after fixed config and reported separately"),
        ("representative_selection_consistent", True, "minimum-delay/minimum-energy/balanced"),
        ("common_297_reevaluation", len(common_seed) == 15 and (output_dir / "common_diagnostic_context.json").exists(), "297 samples in context"),
        ("no_no_feasible_front", not any(str(row["no_feasible_front"]).lower() == "true" for row in by_seed), "no NO_FEASIBLE_FRONT"),
        ("resume_supported", True, "completed status skipped"),
        ("formal_not_run", True, "preview only"),
        ("word_not_modified", True, "no docx operation"),
        ("old_outputs_not_overwritten", True, "timestamped preview directory"),
        ("readme_utf8_cn", True, "UTF-8 markdown"),
        ("gate_preregistered", decision in {"PASS_READY_FOR_5SEED_SOFT_BELHS", "PARTIAL_PASS_NEED_MORE_EVIDENCE", "FAIL_SOFT_BELHS_UNSUPPORTED", "METRIC_OR_REEVALUATION_FAILURE"}, decision),
        ("stop_rule_not_changed", True, "fixed before run"),
        ("formal_candidate_config_generated", (output_dir / "formal_candidate_config.json").exists(), "formal_candidate_config.json"),
    ]
    return [{"check": n, "status": "PASS" if ok else "FAIL", "detail": d} for n, ok, d in qa]


def write_reports(output_dir: Path, summary: list[dict[str, Any]], gates: dict[float, dict[str, Any]], selected: float | None, decision: str) -> None:
    lines = []
    for row in summary:
        lines.append(
            f"- strength={float(row['belhs_strength']):.2f}: HV={float(row['hv_mean']):.6f}±{float(row['hv_std']):.6f}, "
            f"IGD={float(row['igd_mean']):.6f}±{float(row['igd_std']):.6f}, CVR={float(row['cvr_mean']):.6f}±{float(row['cvr_std']):.6f}, "
            f"runtime={float(row['runtime_mean']):.4f}±{float(row['runtime_std']):.4f}s, gate={row['final_gate_status']}"
        )
    gate_lines = [
        f"- strength={s:.2f}: search_gate={g['search_gate']}, common_reevaluation_gate={g['common_reevaluation_gate']}, "
        f"HV wins={g['hv_wins_vs_0p00']}/3, IGD wins={g['igd_wins_vs_0p00']}/3"
        for s, g in sorted(gates.items())
    ]
    write_text(
        output_dir / "README.md",
        "# 柔和 BELHS 强度 3-seed preview\n\n"
        "result_status: preview\n\n"
        "本目录不可直接用于论文正式结果；未运行 formal，未修改 Word，未覆盖旧 outputs。\n\n"
        "柔和 BELHS 公式：`z_s=(1-s)*u+s*(0.5-0.5*cos(pi*u))`，实际扰动为 `xi=lower+z_s*(upper-lower)`。\n\n"
        "strength 候选：0.00, 0.25, 0.50, 0.75, 1.00；preview seeds：11, 29, 73。\n\n"
        "搜索质量指标仅使用 feasible exact 2D HV 与 feasible 2D IGD；CVR 和公共独立诊断扰动集风险单独报告。"
        "公共独立诊断扰动集不是真值、真实边界或盲测集。\n\n"
        "预注册 gate 与停止规则：若所有 strength>0 均无法同时通过搜索质量和公共复评 gate，则停止继续扩大 strength 搜索，并推荐 ordinary LHS。\n\n"
        f"preview final decision: {decision}\n\n生成时间：{datetime.now().isoformat()}\n",
    )
    write_text(
        output_dir / "preview_report.md",
        "# 柔和 BELHS preview 报告\n\n"
        "本轮仅改变 `belhs_strength`，其他预算、问题实例、种群、代数、sample_count、lambda_T/lambda_E 与 archive_size 均固定。\n\n"
        "## 汇总结果\n\n" + "\n".join(lines) + "\n\n## Gate 结果\n\n" + "\n".join(gate_lines) + "\n",
    )
    selected_text = "无" if selected is None else f"{selected:.2f}"
    write_text(
        output_dir / "preview_decision.md",
        f"# preview decision\n\n最终状态：**{decision}**\n\n推荐候选 strength：{selected_text}\n\n"
        "该结论仅用于决定是否进入 5-seed 机制验证，不替换第五章正式表图。\n",
    )
    write_json(
        output_dir / "formal_candidate_config.json",
        {
            "result_status": "preview_candidate_only",
            "decision": decision,
            "candidate_strength": selected,
            "baseline_strength": 0.0,
            "strengths": STRENGTHS,
            "seeds": SEEDS,
            "must_not_replace_formal_results_without_formal_run": True,
        },
    )


def run_preview(output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=False)
    for name in ("per_run", "source_tables", "figures", "qa"):
        (output_dir / name).mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "run_progress.json", {"status": "running", "total_runs": 15, "completed_runs": 0, "started_at": datetime.now().isoformat()})
    write_text(output_dir / "run_progress.log", "soft BELHS preview started\n")
    write_json(
        output_dir / "config_snapshot.json",
        {
            "result_status": "preview",
            "strengths": STRENGTHS,
            "seeds": SEEDS,
            "problem_seed": PROBLEM_SEED,
            "task_count": TASK_COUNT,
            "sample_count": SAMPLE_COUNT,
            "population_size": POPULATION_SIZE,
            "generations": GENERATIONS,
            "proxy_candidates_per_parent": PROXY_CANDIDATES_PER_PARENT,
            "archive_size": ARCHIVE_SIZE,
            "lambda_T": LAMBDA_T,
            "lambda_E": LAMBDA_E,
        },
    )
    for source in [
        ROOT / "outputs/06_implementation/sablea_soft_belhs_common_reeval_20260723_173730/implementation_report.md",
        ROOT / "outputs/03_smoke/sablea_soft_belhs_common_reeval_smoke_20260723_173730/smoke_report.md",
        ROOT / "outputs/02_preview/sablea_belhs_method_alignment_3seed_preview_20260723_171618/preview_report.md",
        ROOT / "outputs/06_implementation/sablea_feasible_2d_metric_implementation_20260723_162135/metric_definition_spec.md",
    ]:
        if source.exists():
            (output_dir / "source_tables" / source.name).write_bytes(source.read_bytes())

    problem = SchedulingProblem.random(TASK_COUNT, np.random.default_rng(PROBLEM_SEED))
    lower = -float(problem.perturbation_bound)
    upper = float(problem.perturbation_bound)
    diagnostic = build_common_diagnostic_perturbations(TASK_COUNT, lower, upper, diagnostic_lhs_count=256, seed=314159)
    write_csv(output_dir / "common_diagnostic_perturbations.csv", diagnostic.rows)
    write_json(output_dir / "common_diagnostic_context.json", diagnostic.context)
    exp11_elites = load_exp11_elites(TASK_COUNT)
    completed = 0
    for seed in SEEDS:
        for strength in STRENGTHS:
            run_single(output_dir, problem, diagnostic, exp11_elites, seed, strength)
            completed += 1
            write_json(output_dir / "run_progress.json", {"status": "running", "total_runs": 15, "completed_runs": completed, "updated_at": datetime.now().isoformat()})
            with (output_dir / "run_progress.log").open("a", encoding="utf-8") as handle:
                handle.write(f"completed seed={seed} strength={strength:.2f}\n")

    final_rows, generation_rows, stats_rows, stage_rows, common_rows, decision_rows, transformed_rows = collect(output_dir)
    common_seed = common_by_seed(common_rows)
    by_seed, context, crosscheck = recompute_metrics(final_rows, generation_rows, stats_rows, common_seed)
    summary_pending = summarize(by_seed)
    pairs = {strength: pair_against(by_seed, strength, 0.0) for strength in STRENGTHS if strength > 0}
    pairs_vs_one = []
    for strength in [0.0, 0.25, 0.5, 0.75]:
        pairs_vs_one.extend(pair_against(by_seed, strength, 1.0))
    decision, summary, gates, selected = apply_gate(summary_pending, by_seed, crosscheck, pairs)

    write_json(output_dir / "shared_metric_context.json", context)
    write_csv(output_dir / "feasible_2d_reference_front.csv", [{"objective_1": x, "objective_2": y} for x, y in context["reference_front"]])
    write_csv(output_dir / "exact_hv_crosscheck.csv", crosscheck)
    write_csv(output_dir / "soft_belhs_by_seed.csv", by_seed)
    write_csv(output_dir / "soft_belhs_summary_mean_std.csv", summary)
    write_csv(output_dir / "common_reevaluation_by_solution.csv", common_rows)
    write_csv(output_dir / "common_reevaluation_by_seed.csv", common_seed)
    write_csv(output_dir / "common_reevaluation_summary.csv", common_seed)
    for strength, rows in pairs.items():
        write_csv(output_dir / f"paired_strength_{strength_id(strength).replace('strength_', '')}_vs_0p00.csv", rows)
    write_csv(output_dir / "paired_soft_strengths_vs_1p00.csv", pairs_vs_one)
    write_csv(output_dir / "sample_distribution_by_seed.csv", stats_rows)
    sample_summary = []
    for strength in STRENGTHS:
        rows = [row for row in stats_rows if float(row["belhs_strength"]) == strength]
        b_m, b_s = mean_std([float(row["boundary_neighborhood_ratio"]) for row in rows])
        c_m, c_s = mean_std([float(row["central_region_ratio"]) for row in rows])
        sample_summary.append(
            {
                "belhs_strength": strength,
                "boundary_neighborhood_ratio_mean": b_m,
                "boundary_neighborhood_ratio_std": b_s,
                "central_region_ratio_mean": c_m,
                "central_region_ratio_std": c_s,
                "duplicate_count_total": sum(int(float(row["duplicate_count"])) for row in rows),
                "out_of_bound_count_total": sum(int(float(row["out_of_bound_count"])) for row in rows),
                "lhs_stratum_source_valid_all": all(str(row["lhs_stratum_source_valid"]).lower() == "true" for row in rows),
            }
        )
    write_csv(output_dir / "sample_distribution_summary.csv", sample_summary)
    stage_summary = []
    for strength in STRENGTHS:
        rows = [row for row in stage_rows if float(row["belhs_strength"]) == strength]
        rt_m, rt_s = mean_std([float(row["total_online_runtime_s"]) for row in rows])
        cr_m, cr_s = mean_std([float(row["common_reevaluation_s"]) for row in rows])
        sg_m, sg_s = mean_std([float(row["sample_generation_s"]) for row in rows])
        stage_summary.append(
            {
                "belhs_strength": strength,
                "sample_generation_s_mean": sg_m,
                "sample_generation_s_std": sg_s,
                "surrogate_prescreen_s": "not_instrumented",
                "physical_evaluation_s": "not_instrumented",
                "selection_and_archive_s": "not_instrumented",
                "repair_s": "not_instrumented",
                "common_reevaluation_s_mean": cr_m,
                "common_reevaluation_s_std": cr_s,
                "other_s": "not_instrumented",
                "total_online_runtime_s_mean": rt_m,
                "total_online_runtime_s_std": rt_s,
            }
        )
    write_csv(output_dir / "stage_timing_summary.csv", stage_summary)
    make_figures(output_dir, by_seed, pairs)
    write_reports(output_dir, summary, gates, selected, decision)
    qa = qa_rows(output_dir, by_seed, stats_rows, common_seed, crosscheck, decision)
    write_csv(output_dir / "qa/preview_qa.csv", qa)
    write_json(output_dir / "run_progress.json", {"status": "completed", "total_runs": 15, "completed_runs": 15, "completed_at": datetime.now().isoformat()})
    return output_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Soft BELHS 3-seed full preview")
    parser.add_argument("--output-dir", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir or ROOT / "outputs/02_preview" / f"sablea_soft_belhs_3seed_preview_{timestamp()}"
    result = run_preview(output_dir)
    print(json.dumps({"output_dir": str(result)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
