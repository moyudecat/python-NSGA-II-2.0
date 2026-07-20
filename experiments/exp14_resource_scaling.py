"""Exp-14: Resource scaling and engineering interpretability.

The experiment studies how edge resource scale affects Proposed-SA-BLEA-Lite
results. It uses a lightweight resource-level simulation by temporarily scaling
edge CPU and communication constants in SchedulingProblem.
"""

from __future__ import annotations

import argparse
import os
import time
from contextlib import contextmanager
from pathlib import Path

Path("outputs/.matplotlib").mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(Path("outputs/.matplotlib").resolve()))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.exp12_hv_igd_convergence import (
    Individual,
    approximate_hv,
    boundary_aware_assignment,
    boundary_vectors,
    build_proxy_task_metrics,
    evaluate_assignment,
    evaluate_population,
    generation_metrics,
    igd,
    initial_population,
    load_exp11_elites,
    non_dominated_front,
    non_dominated_indices,
    proposed_proxy_offspring,
    robust_archive_select,
    select_diverse_population,
    write_rows,
)
from src.problem import SchedulingProblem


SERVER_NUMS = [2, 3, 4, 5, 6]
RAW_FIELDS = [
    "resource_level",
    "server_num",
    "run",
    "generation",
    "HV",
    "IGD",
    "best_delay",
    "best_energy",
    "qos_rate",
    "boundary_CVR",
    "robust_feasible_ratio",
    "edge_ratio",
    "local_ratio",
    "unique_assignments",
    "online_time_s",
    "physical_eval_count",
]
SUMMARY_FIELDS = [
    "resource_level",
    "server_num",
    "generation",
    "HV_mean",
    "IGD_mean",
    "best_delay_mean",
    "best_energy_mean",
    "qos_rate_mean",
    "boundary_CVR_mean",
    "edge_ratio_mean",
    "local_ratio_mean",
]
FINAL_FIELDS = [
    "resource_level",
    "server_num",
    "final_HV_mean",
    "final_IGD_mean",
    "final_best_delay_mean",
    "final_best_energy_mean",
    "final_qos_rate_mean",
    "final_boundary_CVR_mean",
    "final_robust_feasible_ratio_mean",
    "final_edge_ratio_mean",
    "final_local_ratio_mean",
    "final_unique_assignments_mean",
    "avg_online_time_s",
    "avg_physical_eval_count",
]
FIGURE_NAMES = [
    "exp14_resource_delay_energy.png",
    "exp14_resource_qos_cvr.png",
    "exp14_resource_offloading_ratio.png",
    "exp14_resource_runtime.png",
]


@contextmanager
def scaled_edge_resources(server_num: int):
    baseline = {
        "EDGE_CPU_GHZ": SchedulingProblem.EDGE_CPU_GHZ,
        "EDGE_UPLINK_MBPS": SchedulingProblem.EDGE_UPLINK_MBPS,
        "EDGE_DOWNLINK_MBPS": SchedulingProblem.EDGE_DOWNLINK_MBPS,
    }
    factor = server_num / 4.0
    SchedulingProblem.EDGE_CPU_GHZ = baseline["EDGE_CPU_GHZ"] * factor
    SchedulingProblem.EDGE_UPLINK_MBPS = baseline["EDGE_UPLINK_MBPS"] * (0.75 + 0.25 * factor)
    SchedulingProblem.EDGE_DOWNLINK_MBPS = baseline["EDGE_DOWNLINK_MBPS"] * (0.75 + 0.25 * factor)
    try:
        yield factor
    finally:
        for name, value in baseline.items():
            setattr(SchedulingProblem, name, value)


def robust_report_population(
    problem: SchedulingProblem,
    population: list[Individual],
    robust_context: dict,
) -> list[Individual]:
    return [
        Individual(item.assignment[:], evaluate_assignment(problem, item.assignment, robust_context))
        for item in population
    ]


def offloading_ratios(population: list[Individual]) -> tuple[float, float]:
    assignments = [decision for item in population for decision in item.assignment]
    if not assignments:
        return 0.0, 0.0
    edge_ratio = float(np.mean(np.array(assignments) == 1))
    local_ratio = float(np.mean(np.array(assignments) == 0))
    return edge_ratio, local_ratio


def run_resource_level(
    problem: SchedulingProblem,
    server_num: int,
    run_index: int,
    population_size: int,
    generations: int,
    seed: int,
    lambda_T: float,
    lambda_E: float,
    boundary_samples: int,
    proxy_candidates_per_parent: int,
    archive_size: int,
    exp11_elites: list[list[int]],
) -> tuple[list[list[tuple[float, float, float]]], list[dict]]:
    rng = np.random.default_rng(seed)
    start = time.perf_counter()
    robust_context = {
        "lambda_T": lambda_T,
        "lambda_E": lambda_E,
        "boundary_xi": boundary_vectors(
            problem.dimension,
            boundary_samples,
            np.random.default_rng(seed + 7000),
            problem.perturbation_bound,
        ),
    }
    population = initial_population(
        "Proposed-SA-BLEA-Lite",
        problem,
        population_size,
        rng,
        enhanced=True,
        exp11_elites=exp11_elites,
    )
    physical_eval_count = evaluate_population(problem, population, robust_context)
    proxy_metrics = build_proxy_task_metrics(problem, robust_context)
    proxy_prescreen_count = 0
    archive: list[Individual] = []
    fronts_by_generation = []
    diagnostic_rows = []

    for generation in range(generations + 1):
        archive = robust_archive_select([*archive, *population], archive_size)
        report_population = robust_report_population(problem, archive if archive else population, robust_context)
        report_diversity_population = robust_report_population(problem, population, robust_context)
        front = non_dominated_front(report_population)
        fronts_by_generation.append([item.objectives for item in front if item.objectives is not None])
        metrics = generation_metrics(front, report_diversity_population)
        edge_ratio, local_ratio = offloading_ratios(report_diversity_population)
        diagnostic_rows.append(
            {
                "resource_level": f"server-{server_num}",
                "server_num": server_num,
                "run": run_index,
                "generation": generation,
                "best_delay": metrics["best_delay"],
                "best_energy": metrics["best_energy"],
                "qos_rate": metrics["robust_feasible_ratio"],
                "boundary_CVR": metrics["boundary_CVR_estimate"],
                "robust_feasible_ratio": metrics["robust_feasible_ratio"],
                "edge_ratio": edge_ratio,
                "local_ratio": local_ratio,
                "unique_assignments": metrics["unique_assignments"],
                "online_time_s": time.perf_counter() - start,
                "physical_eval_count": physical_eval_count,
            }
        )
        if generation == generations:
            break

        unique_assignments = len({tuple(item.assignment) for item in population})
        mutation_rate = 1.0 / problem.dimension * 1.5 * 1.25
        if unique_assignments < max(3, population_size // 4):
            mutation_rate *= 2.5
        children, proxy_count = proposed_proxy_offspring(
            population,
            population_size,
            problem.dimension,
            rng,
            proxy_metrics,
            mutation_rate,
            proxy_candidates_per_parent,
        )
        proxy_prescreen_count += proxy_count
        if generation > 0 and generation % 5 == 0:
            injection_count = max(2, population_size // 10)
            children[:injection_count] = [
                Individual(boundary_aware_assignment(proxy_metrics, rng))
                for _ in range(injection_count)
            ]
        physical_eval_count += evaluate_population(problem, children, robust_context)
        combined = population + children
        archive = robust_archive_select([*archive, *combined], archive_size)
        population = select_diverse_population(archive, population_size, rng)
    return fronts_by_generation, diagnostic_rows


def summarize(raw_rows: list[dict], generations: int) -> tuple[list[dict], list[dict]]:
    summary_rows = []
    final_rows = []
    for server_num in SERVER_NUMS:
        rows_for_level = [row for row in raw_rows if int(row["server_num"]) == server_num]
        resource_level = f"server-{server_num}"
        for generation in range(generations + 1):
            rows = [row for row in rows_for_level if int(row["generation"]) == generation]
            summary_rows.append(
                {
                    "resource_level": resource_level,
                    "server_num": server_num,
                    "generation": generation,
                    "HV_mean": float(np.mean([float(row["HV"]) for row in rows])),
                    "IGD_mean": float(np.mean([float(row["IGD"]) for row in rows])),
                    "best_delay_mean": float(np.mean([float(row["best_delay"]) for row in rows])),
                    "best_energy_mean": float(np.mean([float(row["best_energy"]) for row in rows])),
                    "qos_rate_mean": float(np.mean([float(row["qos_rate"]) for row in rows])),
                    "boundary_CVR_mean": float(np.mean([float(row["boundary_CVR"]) for row in rows])),
                    "edge_ratio_mean": float(np.mean([float(row["edge_ratio"]) for row in rows])),
                    "local_ratio_mean": float(np.mean([float(row["local_ratio"]) for row in rows])),
                }
            )
        final_generation_rows = [row for row in rows_for_level if int(row["generation"]) == generations]
        final_rows.append(
            {
                "resource_level": resource_level,
                "server_num": server_num,
                "final_HV_mean": float(np.mean([float(row["HV"]) for row in final_generation_rows])),
                "final_IGD_mean": float(np.mean([float(row["IGD"]) for row in final_generation_rows])),
                "final_best_delay_mean": float(np.mean([float(row["best_delay"]) for row in final_generation_rows])),
                "final_best_energy_mean": float(np.mean([float(row["best_energy"]) for row in final_generation_rows])),
                "final_qos_rate_mean": float(np.mean([float(row["qos_rate"]) for row in final_generation_rows])),
                "final_boundary_CVR_mean": float(np.mean([float(row["boundary_CVR"]) for row in final_generation_rows])),
                "final_robust_feasible_ratio_mean": float(
                    np.mean([float(row["robust_feasible_ratio"]) for row in final_generation_rows])
                ),
                "final_edge_ratio_mean": float(np.mean([float(row["edge_ratio"]) for row in final_generation_rows])),
                "final_local_ratio_mean": float(np.mean([float(row["local_ratio"]) for row in final_generation_rows])),
                "final_unique_assignments_mean": float(
                    np.mean([float(row["unique_assignments"]) for row in final_generation_rows])
                ),
                "avg_online_time_s": float(np.mean([float(row["online_time_s"]) for row in final_generation_rows])),
                "avg_physical_eval_count": float(
                    np.mean([float(row["physical_eval_count"]) for row in final_generation_rows])
                ),
            }
        )
    return summary_rows, final_rows


def save_line_plot(path: Path, final_rows: list[dict], fields: list[str], labels: list[str], title: str, ylabel: str) -> None:
    x = [int(row["server_num"]) for row in final_rows]
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for field, label in zip(fields, labels):
        ax.plot(x, [float(row[field]) for row in final_rows], marker="o", label=label)
    ax.set_title(title)
    ax.set_xlabel("server_num")
    ax.set_ylabel(ylabel)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_runtime_plot(path: Path, final_rows: list[dict]) -> None:
    x = [int(row["server_num"]) for row in final_rows]
    fig, ax1 = plt.subplots(figsize=(7.5, 4.5))
    ax1.plot(x, [float(row["avg_online_time_s"]) for row in final_rows], marker="o", label="online_time_s")
    ax1.set_xlabel("server_num")
    ax1.set_ylabel("Online time (s)")
    ax2 = ax1.twinx()
    ax2.plot(
        x,
        [float(row["avg_physical_eval_count"]) for row in final_rows],
        marker="s",
        color="tab:orange",
        label="physical_eval_count",
    )
    ax2.set_ylabel("Physical evaluations")
    ax1.set_title("Resource Scaling Runtime")
    lines, labels = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines + lines2, labels + labels2, loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def run_exp14(
    runs: int = 5,
    population_size: int = 40,
    generations: int = 30,
    task_count: int = 20,
    seed: int = 42,
    server_nums: list[int] | None = None,
    lambda_T: float = 1.0,
    lambda_E: float = 1.0,
    boundary_samples: int = 8,
    proxy_candidates_per_parent: int = 3,
    archive_size: int = 60,
    raw_path: str | Path = "outputs/tables/exp14_resource_scaling_raw.csv",
    summary_path: str | Path = "outputs/tables/exp14_resource_scaling_summary.csv",
    final_path: str | Path = "outputs/tables/exp14_resource_scaling_final.csv",
    figure_dir: str | Path = "outputs/figures",
) -> list[dict]:
    global SERVER_NUMS
    if server_nums is not None:
        SERVER_NUMS = server_nums
    problem = SchedulingProblem.random(task_count, np.random.default_rng(seed))
    exp11_elites = load_exp11_elites(task_count)
    all_fronts: dict[tuple[int, int, int], list[tuple[float, float, float]]] = {}
    diagnostics_by_key: dict[tuple[int, int, int], dict] = {}
    final_points = []

    for server_num in SERVER_NUMS:
        with scaled_edge_resources(server_num):
            for run_index in range(runs):
                fronts, diagnostics = run_resource_level(
                    problem,
                    server_num,
                    run_index,
                    population_size,
                    generations,
                    seed + server_num * 1000 + run_index,
                    lambda_T,
                    lambda_E,
                    boundary_samples,
                    proxy_candidates_per_parent,
                    archive_size,
                    exp11_elites,
                )
                for generation, front in enumerate(fronts):
                    all_fronts[(server_num, run_index, generation)] = front
                for row in diagnostics:
                    diagnostics_by_key[(server_num, run_index, int(row["generation"]))] = row
                final_points.extend(fronts[-1])

    final_array = np.array(final_points, dtype=float)
    reference_front = final_array[non_dominated_indices([tuple(point) for point in final_array])]
    all_points = np.array([point for front in all_fronts.values() for point in front], dtype=float)
    low = all_points.min(axis=0)
    high = all_points.max(axis=0)
    reference_point = high + 0.15 * np.maximum(high - low, 1.0)

    raw_rows = []
    for server_num in SERVER_NUMS:
        for run_index in range(runs):
            for generation in range(generations + 1):
                front = np.array(all_fronts[(server_num, run_index, generation)], dtype=float)
                diagnostics = diagnostics_by_key[(server_num, run_index, generation)]
                raw_rows.append(
                    {
                        **diagnostics,
                        "HV": approximate_hv(front, reference_point, low),
                        "IGD": igd(front, reference_front, low, reference_point),
                    }
                )

    summary_rows, final_rows = summarize(raw_rows, generations)
    write_rows(raw_path, raw_rows, RAW_FIELDS)
    write_rows(summary_path, summary_rows, SUMMARY_FIELDS)
    write_rows(final_path, final_rows, FINAL_FIELDS)

    figure_output = Path(figure_dir)
    figure_output.mkdir(parents=True, exist_ok=True)
    save_line_plot(
        figure_output / "exp14_resource_delay_energy.png",
        final_rows,
        ["final_best_delay_mean", "final_best_energy_mean"],
        ["delay", "energy"],
        "Resource Scaling: Delay and Energy",
        "Objective value",
    )
    save_line_plot(
        figure_output / "exp14_resource_qos_cvr.png",
        final_rows,
        ["final_qos_rate_mean", "final_boundary_CVR_mean"],
        ["qos_rate", "boundary_CVR"],
        "Resource Scaling: QoS and Boundary CVR",
        "Rate",
    )
    save_line_plot(
        figure_output / "exp14_resource_offloading_ratio.png",
        final_rows,
        ["final_edge_ratio_mean", "final_local_ratio_mean"],
        ["edge_ratio", "local_ratio"],
        "Resource Scaling: Offloading Ratio",
        "Ratio",
    )
    save_runtime_plot(figure_output / "exp14_resource_runtime.png", final_rows)
    return final_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Exp-14 resource scaling experiment")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--population", type=int, default=40)
    parser.add_argument("--generations", type=int, default=30)
    parser.add_argument("--tasks", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--raw-output", default="outputs/tables/exp14_resource_scaling_raw.csv")
    parser.add_argument("--summary-output", default="outputs/tables/exp14_resource_scaling_summary.csv")
    parser.add_argument("--final-output", default="outputs/tables/exp14_resource_scaling_final.csv")
    parser.add_argument("--figure-dir", default="outputs/figures")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = run_exp14(
        runs=args.runs,
        population_size=args.population,
        generations=args.generations,
        task_count=args.tasks,
        seed=args.seed,
        raw_path=args.raw_output,
        summary_path=args.summary_output,
        final_path=args.final_output,
        figure_dir=args.figure_dir,
    )
    for row in rows:
        print(
            f"server_num={row['server_num']}: delay={float(row['final_best_delay_mean']):.4f}, "
            f"energy={float(row['final_best_energy_mean']):.4f}, "
            f"boundary_CVR={float(row['final_boundary_CVR_mean']):.4f}, "
            f"edge_ratio={float(row['final_edge_ratio_mean']):.4f}"
        )


if __name__ == "__main__":
    main()
