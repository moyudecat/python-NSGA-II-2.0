"""Exp-13: Ablation study and online overhead analysis.

This experiment studies module-level contributions in Proposed-SA-BLEA-Lite.
It keeps the implementation lightweight and does not claim a full SA-BLEA
algorithm.
"""

from __future__ import annotations

import argparse
import os
import time
from dataclasses import dataclass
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
    crowding_scores,
    evaluate_assignment,
    evaluate_population,
    generation_metrics,
    igd,
    initial_population,
    load_exp11_elites,
    make_child,
    non_dominated_front,
    non_dominated_indices,
    objective_array,
    offspring_population,
    proposed_proxy_offspring,
    robust_archive_select,
    select_by_algorithm,
    select_diverse_population,
    select_nsga2,
    write_rows,
)
from src.problem import SchedulingProblem


VARIANTS = [
    "Full-Proposed",
    "w/o Proxy-Prescreen",
    "w/o Robust-Archive",
    "w/o Diversity-Recovery",
    "w/o Boundary-Risk",
    "w/o Representative-Init",
]
RAW_FIELDS = [
    "variant",
    "run",
    "generation",
    "HV",
    "IGD",
    "unique_assignments",
    "robust_feasible_ratio",
    "boundary_CVR",
    "avg_robust_penalty",
    "online_time_s",
    "physical_eval_count",
    "proxy_prescreen_count",
]
SUMMARY_FIELDS = [
    "variant",
    "generation",
    "HV_mean",
    "HV_std",
    "IGD_mean",
    "IGD_std",
    "unique_assignments_mean",
    "robust_feasible_ratio_mean",
    "boundary_CVR_mean",
    "online_time_s_mean",
    "physical_eval_count_mean",
]
FINAL_FIELDS = [
    "variant",
    "final_HV_mean",
    "final_HV_std",
    "final_IGD_mean",
    "final_IGD_std",
    "final_unique_assignments_mean",
    "final_robust_feasible_ratio_mean",
    "final_boundary_CVR_mean",
    "final_avg_robust_penalty_mean",
    "avg_online_time_s",
    "avg_physical_eval_count",
    "avg_proxy_prescreen_count",
]
FIGURE_NAMES = [
    "exp13_ablation_hv_igd_bar.png",
    "exp13_ablation_cvr_bar.png",
    "exp13_ablation_runtime_bar.png",
]


@dataclass(frozen=True)
class AblationConfig:
    use_proxy_prescreen: bool = True
    use_robust_archive: bool = True
    use_diversity_recovery: bool = True
    use_boundary_risk: bool = True
    use_representative_init: bool = True


VARIANT_CONFIGS = {
    "Full-Proposed": AblationConfig(),
    "w/o Proxy-Prescreen": AblationConfig(use_proxy_prescreen=False),
    "w/o Robust-Archive": AblationConfig(use_robust_archive=False),
    "w/o Diversity-Recovery": AblationConfig(use_diversity_recovery=False),
    "w/o Boundary-Risk": AblationConfig(use_boundary_risk=False),
    "w/o Representative-Init": AblationConfig(use_representative_init=False),
}


def proxy_filtered_children(
    population: list[Individual],
    population_size: int,
    task_count: int,
    rng: np.random.Generator,
    proxy_metrics: dict[str, np.ndarray],
    mutation_rate: float,
    candidates_per_parent: int,
    enabled: bool,
) -> tuple[list[Individual], int]:
    if enabled:
        return proposed_proxy_offspring(
            population,
            population_size,
            task_count,
            rng,
            proxy_metrics,
            mutation_rate,
            candidates_per_parent,
        )
    children = []
    while len(children) < population_size:
        parent_indices = rng.choice(len(population), 2, replace=False)
        child = make_child(
            population[int(parent_indices[0])].assignment,
            population[int(parent_indices[1])].assignment,
            rng,
            mutation_rate,
        )
        children.append(Individual(child))
    return children, 0


def select_ablation_population(
    config: AblationConfig,
    archive: list[Individual],
    combined: list[Individual],
    population_size: int,
    rng: np.random.Generator,
) -> list[Individual]:
    if config.use_robust_archive:
        return select_diverse_population(archive, population_size, rng)
    return select_by_algorithm("Proposed-SA-BLEA-Lite", combined, population_size, rng, enhanced=True)


def robust_report_population(
    problem: SchedulingProblem,
    population: list[Individual],
    robust_context: dict,
) -> list[Individual]:
    return [
        Individual(item.assignment[:], evaluate_assignment(problem, item.assignment, robust_context))
        for item in population
    ]


def run_variant(
    variant: str,
    problem: SchedulingProblem,
    run_index: int,
    population_size: int,
    generations: int,
    seed: int,
    robust_context: dict,
    exp11_elites: list[list[int]],
    proxy_candidates_per_parent: int,
    archive_size: int,
) -> tuple[list[list[tuple[float, float, float]]], list[dict]]:
    config = VARIANT_CONFIGS[variant]
    rng = np.random.default_rng(seed)
    start = time.perf_counter()
    active_context = robust_context if config.use_boundary_risk else None
    elites = exp11_elites if config.use_representative_init else []
    population = initial_population(
        "Proposed-SA-BLEA-Lite",
        problem,
        population_size,
        rng,
        enhanced=True,
        exp11_elites=elites,
    )
    physical_eval_count = evaluate_population(problem, population, active_context)
    proxy_prescreen_count = 0
    archive: list[Individual] = []
    proxy_metrics = build_proxy_task_metrics(problem, active_context)
    fronts_by_generation = []
    diagnostic_rows = []

    for generation in range(generations + 1):
        if config.use_robust_archive:
            archive = robust_archive_select([*archive, *population], archive_size)
        report_population = archive if config.use_robust_archive and archive else population
        report_population = robust_report_population(problem, report_population, robust_context)
        report_diversity_population = robust_report_population(problem, population, robust_context)
        front = non_dominated_front(report_population)
        fronts_by_generation.append([item.objectives for item in front if item.objectives is not None])
        metrics = generation_metrics(front, report_diversity_population)
        diagnostic_rows.append(
            {
                "variant": variant,
                "run": run_index,
                "generation": generation,
                "unique_assignments": metrics["unique_assignments"],
                "robust_feasible_ratio": metrics["robust_feasible_ratio"],
                "boundary_CVR": metrics["boundary_CVR_estimate"],
                "avg_robust_penalty": metrics["avg_robust_penalty"],
                "online_time_s": time.perf_counter() - start,
                "physical_eval_count": physical_eval_count,
                "proxy_prescreen_count": proxy_prescreen_count,
            }
        )
        if generation == generations:
            break

        mutation_rate = 1.0 / problem.dimension * 1.5 * 1.25
        if config.use_diversity_recovery:
            unique_assignments = len({tuple(item.assignment) for item in population})
            if unique_assignments < max(3, population_size // 4):
                mutation_rate *= 2.5
        children, proxy_count = proxy_filtered_children(
            population,
            population_size,
            problem.dimension,
            rng,
            proxy_metrics,
            mutation_rate,
            proxy_candidates_per_parent,
            config.use_proxy_prescreen,
        )
        proxy_prescreen_count += proxy_count
        if config.use_diversity_recovery and generation > 0 and generation % 5 == 0:
            injection_count = max(2, population_size // 10)
            children[:injection_count] = [
                Individual(boundary_aware_assignment(proxy_metrics, rng))
                for _ in range(injection_count)
            ]

        physical_eval_count += evaluate_population(problem, children, active_context)
        combined = population + children
        if config.use_robust_archive:
            archive = robust_archive_select([*archive, *combined], archive_size)
        population = select_ablation_population(config, archive, combined, population_size, rng)
    return fronts_by_generation, diagnostic_rows


def compute_summary(raw_rows: list[dict], generations: int) -> tuple[list[dict], list[dict]]:
    summary_rows = []
    final_rows = []
    for variant in VARIANTS:
        variant_rows = [row for row in raw_rows if row["variant"] == variant]
        for generation in range(generations + 1):
            rows = [row for row in variant_rows if int(row["generation"]) == generation]
            summary_rows.append(
                {
                    "variant": variant,
                    "generation": generation,
                    "HV_mean": float(np.mean([float(row["HV"]) for row in rows])),
                    "HV_std": float(np.std([float(row["HV"]) for row in rows])),
                    "IGD_mean": float(np.mean([float(row["IGD"]) for row in rows])),
                    "IGD_std": float(np.std([float(row["IGD"]) for row in rows])),
                    "unique_assignments_mean": float(np.mean([float(row["unique_assignments"]) for row in rows])),
                    "robust_feasible_ratio_mean": float(
                        np.mean([float(row["robust_feasible_ratio"]) for row in rows])
                    ),
                    "boundary_CVR_mean": float(np.mean([float(row["boundary_CVR"]) for row in rows])),
                    "online_time_s_mean": float(np.mean([float(row["online_time_s"]) for row in rows])),
                    "physical_eval_count_mean": float(
                        np.mean([float(row["physical_eval_count"]) for row in rows])
                    ),
                }
            )
        final_generation_rows = [row for row in variant_rows if int(row["generation"]) == generations]
        final_rows.append(
            {
                "variant": variant,
                "final_HV_mean": float(np.mean([float(row["HV"]) for row in final_generation_rows])),
                "final_HV_std": float(np.std([float(row["HV"]) for row in final_generation_rows])),
                "final_IGD_mean": float(np.mean([float(row["IGD"]) for row in final_generation_rows])),
                "final_IGD_std": float(np.std([float(row["IGD"]) for row in final_generation_rows])),
                "final_unique_assignments_mean": float(
                    np.mean([float(row["unique_assignments"]) for row in final_generation_rows])
                ),
                "final_robust_feasible_ratio_mean": float(
                    np.mean([float(row["robust_feasible_ratio"]) for row in final_generation_rows])
                ),
                "final_boundary_CVR_mean": float(
                    np.mean([float(row["boundary_CVR"]) for row in final_generation_rows])
                ),
                "final_avg_robust_penalty_mean": float(
                    np.mean([float(row["avg_robust_penalty"]) for row in final_generation_rows])
                ),
                "avg_online_time_s": float(np.mean([float(row["online_time_s"]) for row in final_generation_rows])),
                "avg_physical_eval_count": float(
                    np.mean([float(row["physical_eval_count"]) for row in final_generation_rows])
                ),
                "avg_proxy_prescreen_count": float(
                    np.mean([float(row["proxy_prescreen_count"]) for row in final_generation_rows])
                ),
            }
        )
    return summary_rows, final_rows


def save_hv_igd_bar(path: Path, final_rows: list[dict]) -> None:
    labels = [row["variant"] for row in final_rows]
    hv = [float(row["final_HV_mean"]) for row in final_rows]
    igd_values = [float(row["final_IGD_mean"]) for row in final_rows]
    x = np.arange(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.bar(x - width / 2, hv, width, label="HV")
    ax.bar(x + width / 2, igd_values, width, label="IGD")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_title("Exp-13 Ablation HV/IGD")
    ax.set_ylabel("Metric value")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_single_metric_bar(path: Path, final_rows: list[dict], field: str, title: str, ylabel: str) -> None:
    labels = [row["variant"] for row in final_rows]
    values = [float(row[field]) for row in final_rows]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    bars = ax.bar(labels, values)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", rotation=25)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value:.3f}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def run_exp13(
    runs: int = 5,
    population_size: int = 40,
    generations: int = 30,
    task_count: int = 20,
    seed: int = 42,
    lambda_T: float = 1.0,
    lambda_E: float = 1.0,
    boundary_samples: int = 8,
    proxy_candidates_per_parent: int = 3,
    archive_size: int = 60,
    raw_path: str | Path = "outputs/tables/exp13_ablation_raw.csv",
    summary_path: str | Path = "outputs/tables/exp13_ablation_summary.csv",
    final_path: str | Path = "outputs/tables/exp13_ablation_final_comparison.csv",
    figure_dir: str | Path = "outputs/figures",
) -> list[dict]:
    problem = SchedulingProblem.random(task_count, np.random.default_rng(seed))
    robust_context = {
        "lambda_T": lambda_T,
        "lambda_E": lambda_E,
        "boundary_xi": boundary_vectors(
            task_count,
            boundary_samples,
            np.random.default_rng(seed + 7000),
            problem.perturbation_bound,
        ),
    }
    exp11_elites = load_exp11_elites(task_count)
    all_fronts: dict[tuple[str, int, int], list[tuple[float, float, float]]] = {}
    diagnostics_by_key: dict[tuple[str, int, int], dict] = {}
    final_points = []

    for variant_index, variant in enumerate(VARIANTS):
        for run_index in range(runs):
            fronts, diagnostics = run_variant(
                variant,
                problem,
                run_index,
                population_size,
                generations,
                seed + 1000 * variant_index + run_index,
                robust_context,
                exp11_elites,
                proxy_candidates_per_parent,
                archive_size,
            )
            for generation, front in enumerate(fronts):
                all_fronts[(variant, run_index, generation)] = front
            for row in diagnostics:
                diagnostics_by_key[(variant, run_index, int(row["generation"]))] = row
            final_points.extend(fronts[-1])

    final_array = np.array(final_points, dtype=float)
    reference_front = final_array[non_dominated_indices([tuple(point) for point in final_array])]
    all_points = np.array([point for front in all_fronts.values() for point in front], dtype=float)
    low = all_points.min(axis=0)
    high = all_points.max(axis=0)
    reference_point = high + 0.15 * np.maximum(high - low, 1.0)

    raw_rows = []
    for variant in VARIANTS:
        for run_index in range(runs):
            for generation in range(generations + 1):
                front = np.array(all_fronts[(variant, run_index, generation)], dtype=float)
                diagnostics = diagnostics_by_key[(variant, run_index, generation)]
                raw_rows.append(
                    {
                        "variant": variant,
                        "run": run_index,
                        "generation": generation,
                        "HV": approximate_hv(front, reference_point, low),
                        "IGD": igd(front, reference_front, low, reference_point),
                        "unique_assignments": diagnostics["unique_assignments"],
                        "robust_feasible_ratio": diagnostics["robust_feasible_ratio"],
                        "boundary_CVR": diagnostics["boundary_CVR"],
                        "avg_robust_penalty": diagnostics["avg_robust_penalty"],
                        "online_time_s": diagnostics["online_time_s"],
                        "physical_eval_count": diagnostics["physical_eval_count"],
                        "proxy_prescreen_count": diagnostics["proxy_prescreen_count"],
                    }
                )

    summary_rows, final_rows = compute_summary(raw_rows, generations)
    write_rows(raw_path, raw_rows, RAW_FIELDS)
    write_rows(summary_path, summary_rows, SUMMARY_FIELDS)
    write_rows(final_path, final_rows, FINAL_FIELDS)

    figure_output = Path(figure_dir)
    figure_output.mkdir(parents=True, exist_ok=True)
    save_hv_igd_bar(figure_output / "exp13_ablation_hv_igd_bar.png", final_rows)
    save_single_metric_bar(
        figure_output / "exp13_ablation_cvr_bar.png",
        final_rows,
        "final_boundary_CVR_mean",
        "Exp-13 Boundary CVR by Ablation Variant",
        "Boundary CVR",
    )
    save_single_metric_bar(
        figure_output / "exp13_ablation_runtime_bar.png",
        final_rows,
        "avg_online_time_s",
        "Exp-13 Online Runtime by Ablation Variant",
        "Online time (s)",
    )
    return final_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Exp-13 ablation study")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--population", type=int, default=40)
    parser.add_argument("--generations", type=int, default=30)
    parser.add_argument("--tasks", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--raw-output", default="outputs/tables/exp13_ablation_raw.csv")
    parser.add_argument("--summary-output", default="outputs/tables/exp13_ablation_summary.csv")
    parser.add_argument("--final-output", default="outputs/tables/exp13_ablation_final_comparison.csv")
    parser.add_argument("--figure-dir", default="outputs/figures")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = run_exp13(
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
            f"{row['variant']}: final_HV={float(row['final_HV_mean']):.4f}, "
            f"final_IGD={float(row['final_IGD_mean']):.4f}, "
            f"boundary_CVR={float(row['final_boundary_CVR_mean']):.4f}"
        )


if __name__ == "__main__":
    main()
