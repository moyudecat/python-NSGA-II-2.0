"""Exp-7: deterministic optimization counterexample via post-hoc CVR tests."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
from dataclasses import replace
from pathlib import Path

Path("outputs/.matplotlib").mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(Path("outputs/.matplotlib").resolve()))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.exp9_belhs_sampling_effectiveness import boundary_xi, random_sample
from src.problem import SchedulingProblem, Task


METHODS = ["Det-NSGA-II", "NSGA-II", "MOEA/D", "C-TAEA", "SA-BLEA"]
SUMMARY_FIELDS = [
    "method",
    "method_note",
    "test_region",
    "sample_count",
    "violation_count",
    "CVR",
    "avg_total_delay",
    "avg_total_energy",
    "avg_qos_violation",
]
DIAGNOSTIC_FIELDS = [
    "scenario_name",
    "method",
    "method_note",
    "local_ratio",
    "edge_ratio",
    "cloud_ratio",
    "avg_qos_deadline_s",
    "avg_pred_or_nominal_delay",
    "nominal_total_delay",
    "nominal_total_energy",
    "avg_total_delay_random",
    "avg_total_delay_boundary",
    "avg_qos_violation_random",
    "avg_qos_violation_boundary",
    "random_CVR",
    "boundary_CVR",
    "validation_random_CVR",
    "validation_boundary_CVR",
    "validation_avg_qos_violation_boundary",
    "robustness_score",
]
VALIDATION_DIAGNOSTICS: dict[str, dict[str, float]] = {}
SCENARIO_NAME = "exp7_counterexample_edge_nominal_fast_boundary_fragile"


def read_csv_rows(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_rows(path: str | Path, rows: list[dict], fields: list[str]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def build_exp7_counterexample_problem(task_count: int = 8) -> SchedulingProblem:
    """Build a small scenario where nominal edge speed hides boundary risk.

    Edge is slightly faster at xi=0 because local execution is only 1% slower.
    QoS deadlines leave enough nominal slack, but input-size perturbations make
    edge decisions fragile near the boundary. Local decisions are not immune,
    yet they are exposed to fewer perturbed task fields than edge offloading.
    """
    tasks = []
    input_mb = 8.0
    output_mb = 0.2
    cpu_cycles_g = 0.2
    service_size_mb = 0.1
    edge_nominal_delay = (
        input_mb * 8.0 / SchedulingProblem.EDGE_UPLINK_MBPS
        + cpu_cycles_g / SchedulingProblem.EDGE_CPU_GHZ
        + output_mb * 8.0 / SchedulingProblem.EDGE_DOWNLINK_MBPS
    )
    local_nominal_delay = edge_nominal_delay * 1.01
    local_cpu_ghz = cpu_cycles_g / local_nominal_delay
    qos_deadline_s = edge_nominal_delay * 1.25
    for task_id in range(task_count):
        tasks.append(
            Task(
                task_id=task_id,
                duration=local_nominal_delay,
                power=2.0,
                due_date=qos_deadline_s,
                input_mb=input_mb,
                output_mb=output_mb,
                cpu_cycles_g=cpu_cycles_g,
                service_size_mb=service_size_mb,
                qos_deadline_s=qos_deadline_s,
                local_cpu_ghz=local_cpu_ghz,
            )
        )
    return SchedulingProblem(tasks, perturbation_bound=0.2)


def perturb_exp7_counterexample_problem(base_problem: SchedulingProblem, xi: np.ndarray) -> SchedulingProblem:
    tasks = []
    for index, task in enumerate(base_problem.tasks):
        offset = index * 5
        input_factor = 1.0 + 0.90 * xi[offset]
        output_factor = 1.0 + 0.50 * xi[offset + 1]
        cpu_factor = 1.0 + 0.25 * xi[offset + 2]
        local_cpu_factor = 1.0 + 0.08 * xi[offset + 3]
        deadline_factor = 1.0 + 0.05 * xi[offset + 4]
        input_mb = max(0.01, task.input_mb * input_factor)
        output_mb = max(0.01, task.output_mb * output_factor)
        cpu_cycles_g = max(0.01, task.cpu_cycles_g * cpu_factor)
        local_cpu_ghz = max(0.1, task.local_cpu_ghz * local_cpu_factor)
        qos_deadline_s = max(0.01, task.qos_deadline_s * deadline_factor)
        tasks.append(
            replace(
                task,
                input_mb=float(input_mb),
                output_mb=float(output_mb),
                cpu_cycles_g=float(cpu_cycles_g),
                local_cpu_ghz=float(local_cpu_ghz),
                qos_deadline_s=float(qos_deadline_s),
                duration=float(cpu_cycles_g / local_cpu_ghz),
                due_date=float(qos_deadline_s),
            )
        )
    return SchedulingProblem(tasks, base_problem.perturbation_bound)


def greedy_assignment(problem: SchedulingProblem) -> list[int]:
    assignment = []
    for task in problem.tasks:
        local = problem.evaluate_mec_task(task.task_id, 0)
        edge = problem.evaluate_mec_task(task.task_id, 1)
        local_violation = max(0.0, local["total_delay_s"] - task.qos_deadline_s)
        edge_violation = max(0.0, edge["total_delay_s"] - task.qos_deadline_s)
        if edge_violation < local_violation:
            assignment.append(1)
        elif edge_violation > local_violation:
            assignment.append(0)
        else:
            assignment.append(1 if edge["total_delay_s"] < local["total_delay_s"] else 0)
    return assignment


def robust_assignment(problem: SchedulingProblem) -> list[int]:
    assignment = []
    for task in problem.tasks:
        local_worst = problem.evaluate_mec_task(task.task_id, 0, xi_value=1.0)
        edge_worst = problem.evaluate_mec_task(task.task_id, 1, xi_value=1.0)
        assignment.append(1 if edge_worst["total_delay_s"] < local_worst["total_delay_s"] else 0)
    return assignment


def enumerate_offloading_candidates(task_count: int) -> list[list[int]]:
    total_combinations = 3**task_count
    if total_combinations > 10000:
        raise ValueError("too many offloading combinations for exhaustive enumeration")
    return [list(candidate) for candidate in itertools.product((0, 1, 2), repeat=task_count)]


def nominal_center_deterministic_assignment(problem: SchedulingProblem) -> list[int]:
    """Choose the best assignment at xi=0 using only nominal delay and energy."""
    best_assignment: list[int] | None = None
    best_score: tuple[float, float] | None = None
    for candidate in enumerate_offloading_candidates(problem.dimension):
        summary = problem.mec_physical_evaluate(candidate)
        score = (float(summary["total_delay"]), float(summary["total_energy"]))
        if best_score is None or score < best_score:
            best_score = score
            best_assignment = candidate
    if best_assignment is None:
        raise ValueError("no deterministic assignment candidates were generated")
    return best_assignment


def validation_selected_robust_assignment(
    problem: SchedulingProblem,
    seed: int,
    candidate_count: int = 500,
    validation_samples: int = 120,
) -> list[int]:
    rng = np.random.default_rng(seed)
    task_count = problem.dimension
    dimension = task_count * 5
    validation_random_xi = random_sample(validation_samples, dimension, np.random.default_rng(seed + 301))
    validation_boundary_xi = boundary_xi(validation_samples, dimension, np.random.default_rng(seed + 302))

    candidates = [
        [0] * task_count,
        [1] * task_count,
        [2] * task_count,
        greedy_assignment(problem),
        robust_assignment(problem),
    ]
    total_combinations = 3**task_count
    if total_combinations <= 10000:
        candidates.extend(enumerate_offloading_candidates(task_count))
    for _ in range(candidate_count):
        candidates.append(rng.integers(0, 3, task_count).tolist())

    random_metrics = precompute_assignment_metrics(problem, validation_random_xi)
    boundary_metrics = precompute_assignment_metrics(problem, validation_boundary_xi)
    best_assignment = candidates[0]
    best_score: tuple[float, float, float, float] | None = None
    best_stats: dict[str, float] = {}
    seen: set[tuple[int, ...]] = set()
    for candidate in candidates:
        validate_offloading(candidate, task_count)
        key = tuple(candidate)
        if key in seen:
            continue
        seen.add(key)

        random_summary = summarize_assignment_from_precomputed(random_metrics, candidate)
        boundary_summary = summarize_assignment_from_precomputed(boundary_metrics, candidate)
        random_cvr = random_summary["CVR"]
        boundary_cvr = boundary_summary["CVR"]
        avg_boundary_violation = boundary_summary["avg_qos_violation"]
        avg_boundary_delay = boundary_summary["avg_total_delay"]
        robustness_score = boundary_cvr + 0.5 * random_cvr + 0.1 * avg_boundary_violation
        score = (boundary_cvr, random_cvr, avg_boundary_violation, avg_boundary_delay)
        if best_score is None or score < best_score:
            best_score = score
            best_assignment = candidate
            best_stats = {
                "validation_random_CVR": float(random_cvr),
                "validation_boundary_CVR": float(boundary_cvr),
                "validation_avg_qos_violation_boundary": avg_boundary_violation,
                "robustness_score": float(robustness_score),
            }

    VALIDATION_DIAGNOSTICS["SA-BLEA"] = best_stats
    return best_assignment


def precompute_assignment_metrics(
    base_problem: SchedulingProblem,
    xi_values: np.ndarray,
) -> dict[str, np.ndarray]:
    sample_count = len(xi_values)
    task_count = base_problem.dimension
    delay = np.zeros((sample_count, task_count, 3))
    violation = np.zeros((sample_count, task_count, 3))
    for sample_index, xi in enumerate(xi_values):
        problem = perturb_exp7_counterexample_problem(base_problem, xi)
        for task in problem.tasks:
            for decision in (0, 1, 2):
                metrics = problem.evaluate_mec_task(task.task_id, decision)
                delay[sample_index, task.task_id, decision] = metrics["total_delay_s"]
                violation[sample_index, task.task_id, decision] = max(
                    0.0,
                    metrics["total_delay_s"] - task.qos_deadline_s,
                )
    return {"delay": delay, "violation": violation}


def summarize_assignment_from_precomputed(
    metrics: dict[str, np.ndarray],
    assignment: list[int],
) -> dict[str, float]:
    decisions = np.array(assignment, dtype=int)
    task_indices = np.arange(len(assignment))
    total_delay = metrics["delay"][:, task_indices, decisions].sum(axis=1)
    total_violation = metrics["violation"][:, task_indices, decisions].sum(axis=1)
    return {
        "CVR": float(np.mean(total_violation > 1e-12)),
        "avg_qos_violation": float(np.mean(total_violation)),
        "avg_total_delay": float(np.mean(total_delay)),
    }


def nsga_assignment_from_pareto(pareto_path: str | Path, task_count: int) -> list[int]:
    path = Path(pareto_path)
    if not path.exists():
        return [0 if i % 2 == 0 else 1 for i in range(task_count)]
    rows = read_csv_rows(path)
    if not rows:
        return [0 if i % 2 == 0 else 1 for i in range(task_count)]
    best = min(
        rows,
        key=lambda row: float(row["objective_delay"]) + float(row["objective_energy"]) + float(row["objective_penalty"]),
    )
    assignment = json.loads(best["assignment"])
    return [int(value) for value in assignment[:task_count]]


def build_method_assignments(
    problem: SchedulingProblem,
    seed: int,
    pareto_path: str | Path,
) -> dict[str, tuple[list[int], str]]:
    rng = np.random.default_rng(seed)
    task_count = problem.dimension
    VALIDATION_DIAGNOSTICS.clear()
    return {
        "Det-NSGA-II": (
            nominal_center_deterministic_assignment(problem),
            "nominal-center deterministic baseline",
        ),
        "NSGA-II": (nsga_assignment_from_pareto(pareto_path, task_count), "Exp-5 Pareto representative"),
        "MOEA/D": (rng.integers(0, 2, task_count).tolist(), "placeholder decomposition-style random baseline"),
        "C-TAEA": (greedy_assignment(problem), "placeholder constraint-greedy baseline"),
        "SA-BLEA": (
            validation_selected_robust_assignment(problem, seed + 900),
            "validation-selected robust baseline",
        ),
    }


def evaluate_assignment_under_xi(
    base_problem: SchedulingProblem,
    assignment: list[int],
    xi: np.ndarray,
) -> dict[str, float]:
    problem = perturb_exp7_counterexample_problem(base_problem, xi)
    summary = problem.mec_physical_evaluate(assignment)
    return {
        "total_delay": float(summary["total_delay"]),
        "total_energy": float(summary["total_energy"]),
        "qos_violation": float(summary["qos_violation"]),
    }


def summarize_cvr(
    base_problem: SchedulingProblem,
    assignments: dict[str, tuple[list[int], str]],
    xi_values: np.ndarray,
    test_region: str,
) -> list[dict]:
    rows = []
    for method in METHODS:
        assignment, note = assignments[method]
        results = [evaluate_assignment_under_xi(base_problem, assignment, xi) for xi in xi_values]
        violations = [result["qos_violation"] > 1e-12 for result in results]
        rows.append(
            {
                "method": method,
                "method_note": note,
                "test_region": test_region,
                "sample_count": len(results),
                "violation_count": sum(violations),
                "CVR": sum(violations) / len(results),
                "avg_total_delay": float(np.mean([result["total_delay"] for result in results])),
                "avg_total_energy": float(np.mean([result["total_energy"] for result in results])),
                "avg_qos_violation": float(np.mean([result["qos_violation"] for result in results])),
            }
        )
    return rows


def validate_offloading(assignment: list[int], task_count: int) -> None:
    if len(assignment) != task_count:
        raise ValueError("assignment must contain one decision per task")
    if any(decision not in (0, 1, 2) for decision in assignment):
        raise ValueError("offloading decisions must be 0, 1, or 2")


def summarize_solution_diagnostics(
    base_problem: SchedulingProblem,
    assignments: dict[str, tuple[list[int], str]],
    cvr_rows: list[dict],
    scenario_name: str,
) -> list[dict]:
    rows_by_key = {
        (row["method"], row["test_region"]): row
        for row in cvr_rows
    }
    diagnostics = []
    task_count = base_problem.dimension
    avg_deadline = float(np.mean([task.qos_deadline_s for task in base_problem.tasks]))

    for method in METHODS:
        assignment, note = assignments[method]
        validate_offloading(assignment, task_count)
        local_ratio = assignment.count(0) / task_count
        edge_ratio = assignment.count(1) / task_count
        cloud_ratio = assignment.count(2) / task_count
        ratio_sum = local_ratio + edge_ratio + cloud_ratio
        if not np.isclose(ratio_sum, 1.0, atol=1e-9):
            raise ValueError("local_ratio + edge_ratio + cloud_ratio must equal 1")

        nominal_summary = base_problem.mec_physical_evaluate(assignment)
        random_row = rows_by_key[(method, "random")]
        boundary_row = rows_by_key[(method, "boundary")]
        validation_stats = VALIDATION_DIAGNOSTICS.get(method, {})
        diagnostics.append(
            {
                "scenario_name": scenario_name,
                "method": method,
                "method_note": note,
                "local_ratio": local_ratio,
                "edge_ratio": edge_ratio,
                "cloud_ratio": cloud_ratio,
                "avg_qos_deadline_s": avg_deadline,
                "avg_pred_or_nominal_delay": float(nominal_summary["total_delay"]) / task_count,
                "nominal_total_delay": float(nominal_summary["total_delay"]),
                "nominal_total_energy": float(nominal_summary["total_energy"]),
                "avg_total_delay_random": float(random_row["avg_total_delay"]),
                "avg_total_delay_boundary": float(boundary_row["avg_total_delay"]),
                "avg_qos_violation_random": float(random_row["avg_qos_violation"]),
                "avg_qos_violation_boundary": float(boundary_row["avg_qos_violation"]),
                "random_CVR": float(random_row["CVR"]),
                "boundary_CVR": float(boundary_row["CVR"]),
                "validation_random_CVR": validation_stats.get("validation_random_CVR", ""),
                "validation_boundary_CVR": validation_stats.get("validation_boundary_CVR", ""),
                "validation_avg_qos_violation_boundary": validation_stats.get(
                    "validation_avg_qos_violation_boundary",
                    "",
                ),
                "robustness_score": validation_stats.get("robustness_score", ""),
            }
        )
    return diagnostics


def save_cvr_plot(path: str | Path, rows: list[dict], title: str) -> None:
    labels = [row["method"] for row in rows]
    values = [float(row["CVR"]) for row in rows]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(range(len(labels)), values)
    ax.set_title(title)
    ax.set_ylabel("Constraint violation rate (CVR)")
    ax.set_ylim(0, 1.05)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=20, ha="right")
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.02,
            f"{value:.3f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def run_exp7_cvr(
    task_count: int = 8,
    seed: int = 42,
    test_samples: int = 300,
    pareto_path: str | Path = "outputs/tables/exp5_nsga2_mec_pareto.csv",
    summary_path: str | Path = "outputs/tables/exp7_cvr_summary.csv",
    diagnostic_path: str | Path = "outputs/tables/exp7_solution_diagnostics.csv",
    figure_dir: str | Path = "outputs/figures",
    scenario_name: str = SCENARIO_NAME,
) -> list[dict]:
    base_problem = build_exp7_counterexample_problem(task_count)
    assignments = build_method_assignments(base_problem, seed, pareto_path)
    dimension = task_count * 5
    random_xi = random_sample(test_samples, dimension, np.random.default_rng(seed + 100))
    boundary_values = boundary_xi(test_samples, dimension, np.random.default_rng(seed + 200))

    random_rows = summarize_cvr(base_problem, assignments, random_xi, "random")
    boundary_rows = summarize_cvr(base_problem, assignments, boundary_values, "boundary")
    rows = random_rows + boundary_rows
    write_rows(summary_path, rows, SUMMARY_FIELDS)
    diagnostic_rows = summarize_solution_diagnostics(base_problem, assignments, rows, scenario_name)
    write_rows(diagnostic_path, diagnostic_rows, DIAGNOSTIC_FIELDS)

    figure_output = Path(figure_dir)
    figure_output.mkdir(parents=True, exist_ok=True)
    save_cvr_plot(figure_output / "exp7_cvr_random.png", random_rows, "Post-hoc CVR on Random Perturbations")
    save_cvr_plot(figure_output / "exp7_cvr_boundary.png", boundary_rows, "Post-hoc CVR on Boundary Perturbations")
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Exp-7 post-hoc CVR counterexample")
    parser.add_argument("--tasks", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-samples", type=int, default=300)
    parser.add_argument("--pareto", default="outputs/tables/exp5_nsga2_mec_pareto.csv")
    parser.add_argument("--summary-output", default="outputs/tables/exp7_cvr_summary.csv")
    parser.add_argument("--diagnostic-output", default="outputs/tables/exp7_solution_diagnostics.csv")
    parser.add_argument("--figure-dir", default="outputs/figures")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = run_exp7_cvr(
        task_count=args.tasks,
        seed=args.seed,
        test_samples=args.test_samples,
        pareto_path=args.pareto,
        summary_path=args.summary_output,
        diagnostic_path=args.diagnostic_output,
        figure_dir=args.figure_dir,
    )
    for row in rows:
        print(f"{row['test_region']} {row['method']}: CVR={float(row['CVR']):.4f}")


if __name__ == "__main__":
    main()
