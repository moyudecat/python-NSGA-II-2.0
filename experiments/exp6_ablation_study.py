"""Exp-6: ablation study and online overhead analysis for SA-BLEA-Lite."""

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

from experiments.belhs_sampling import generate_formal_ordinary_lhs_samples, generate_perturbation_samples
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
    make_child,
    non_dominated_front,
    non_dominated_indices,
    proposed_proxy_offspring,
    robust_archive_select,
    select_by_algorithm,
    select_diverse_population,
    write_rows,
)
from src.problem import SchedulingProblem


VARIANTS = ["SA-BLEA", "w/o Surrogate", "w/o Adaptive Inner-GA", "w/o Robust QoS", "w/o LHS Stratification"]
SEEDS = [0, 1, 2, 3, 4]
RAW_FIELDS = [
    "variant",
    "seed",
    "generation",
    "HV",
    "IGD",
    "CVR",
    "best_delay",
    "best_energy",
    "online_runtime_s",
    "physical_evaluations",
    "dnn_evaluations",
]
SUMMARY_FIELDS = [
    "variant",
    "generation",
    "HV_mean",
    "HV_std",
    "IGD_mean",
    "IGD_std",
    "CVR_mean",
    "CVR_std",
    "online_runtime_s_mean",
    "online_runtime_s_std",
    "physical_evaluations_mean",
    "physical_evaluations_std",
    "dnn_evaluations_mean",
    "dnn_evaluations_std",
]
FIGURE_NAMES = ["exp6_ablation_hv_igd.png", "exp6_runtime_comparison.png"]


@dataclass(frozen=True)
class VariantConfig:
    use_surrogate: bool = True
    use_adaptive_gin: bool = True
    use_robust_qos: bool = True
    use_belhs: bool = True


VARIANT_CONFIGS = {
    "SA-BLEA": VariantConfig(),
    "w/o Surrogate": VariantConfig(use_surrogate=False),
    "w/o Adaptive Inner-GA": VariantConfig(use_adaptive_gin=False),
    "w/o Robust QoS": VariantConfig(use_robust_qos=False),
    "w/o LHS Stratification": VariantConfig(use_belhs=False),
}


def random_boundary_vectors(task_count: int, sample_count: int, rng: np.random.Generator, bound: float) -> list[np.ndarray]:
    return [rng.uniform(-bound, bound, task_count) for _ in range(sample_count)]


def ordinary_lhs_boundary_vectors(task_count: int, sample_count: int, seed: int, bound: float) -> list[np.ndarray]:
    return [
        np.asarray(row, dtype=float)
        for row in generate_formal_ordinary_lhs_samples(sample_count, task_count, -bound, bound, seed)
    ]


def iid_uniform_boundary_vectors(task_count: int, sample_count: int, seed: int, bound: float) -> list[np.ndarray]:
    return [
        np.asarray(row, dtype=float)
        for row in generate_perturbation_samples("iid_uniform_random", sample_count, task_count, -bound, bound, seed)
    ]


def build_boundary_enhanced_sample_pool(
    task_count: int,
    sample_count: int,
    rng: np.random.Generator,
    bound: float,
) -> list[dict]:
    """Build paired ordinary/enhanced samples for boundary-enhanced perturbation sampling.

    This is not a Latin Hypercube, cosine mapping, or Chebyshev mapping
    implementation. Each ordinary sample has one paired enhanced version where a
    single dimension is forced to +/- bound. A fixed order makes ratio sweeps
    nested and comparable.
    """
    pool = []
    for sample_id in range(sample_count):
        ordinary = rng.uniform(-bound, bound, task_count)
        enhanced_dimension = int(rng.integers(0, task_count))
        enhanced_sign = 1 if rng.random() < 0.5 else -1
        enhanced = ordinary.copy()
        enhanced[enhanced_dimension] = enhanced_sign * bound
        pool.append(
            {
                "sample_id": sample_id,
                "enhanced_dimension": enhanced_dimension,
                "enhanced_sign": enhanced_sign,
                "ordinary_vector": ordinary,
                "enhanced_vector": enhanced,
            }
        )
    fixed_order = rng.permutation(sample_count)
    for order, sample_index in enumerate(fixed_order):
        pool[int(sample_index)]["fixed_order"] = int(order)
    return sorted(pool, key=lambda item: item["fixed_order"])


def boundary_enhanced_vectors_from_pool(
    sample_pool: list[dict],
    boundary_enhanced_ratio: float = 1.0,
) -> list[np.ndarray]:
    if not 0.0 <= boundary_enhanced_ratio <= 1.0:
        raise ValueError("boundary_enhanced_ratio must be in [0, 1]")
    sample_count = len(sample_pool)
    enhanced_count = int(round(boundary_enhanced_ratio * sample_count))
    if not np.isclose(enhanced_count / max(sample_count, 1), boundary_enhanced_ratio):
        raise ValueError(
            "boundary_enhanced_ratio must map to an integer sample count for the current boundary_samples"
        )
    vectors = []
    for order, item in enumerate(sorted(sample_pool, key=lambda row: row["fixed_order"])):
        key = "enhanced_vector" if order < enhanced_count else "ordinary_vector"
        vectors.append(np.array(item[key], dtype=float))
    return vectors


def boundary_enhanced_vectors(
    task_count: int,
    sample_count: int,
    rng: np.random.Generator,
    bound: float,
    boundary_enhanced_ratio: float = 1.0,
) -> list[np.ndarray]:
    sample_pool = build_boundary_enhanced_sample_pool(task_count, sample_count, rng, bound)
    return boundary_enhanced_vectors_from_pool(sample_pool, boundary_enhanced_ratio)


def robust_report_population(
    problem: SchedulingProblem,
    population: list[Individual],
    robust_context: dict,
) -> list[Individual]:
    return [
        Individual(item.assignment[:], evaluate_assignment(problem, item.assignment, robust_context))
        for item in population
    ]


def plain_children(
    population: list[Individual],
    population_size: int,
    task_count: int,
    rng: np.random.Generator,
    mutation_rate: float,
) -> list[Individual]:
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
    return children


def run_variant(
    variant: str,
    problem: SchedulingProblem,
    seed: int,
    population_size: int,
    generations: int,
    robust_context: dict,
    exp11_elites: list[list[int]],
    proxy_candidates_per_parent: int,
    archive_size: int,
) -> tuple[list[list[tuple[float, float, float]]], list[dict]]:
    config = VARIANT_CONFIGS[variant]
    rng = np.random.default_rng(seed)
    start = time.perf_counter()
    active_context = robust_context if config.use_robust_qos else None
    population = initial_population(
        "Proposed-SA-BLEA-Lite",
        problem,
        population_size,
        rng,
        enhanced=True,
        exp11_elites=exp11_elites,
    )
    physical_evaluations = evaluate_population(problem, population, active_context)
    dnn_evaluations = 0
    proxy_metrics = build_proxy_task_metrics(problem, active_context)
    archive: list[Individual] = []
    fronts_by_generation = []
    diagnostics = []

    for generation in range(generations + 1):
        archive = robust_archive_select([*archive, *population], archive_size)
        report_population = robust_report_population(problem, archive if archive else population, robust_context)
        report_diversity_population = robust_report_population(problem, population, robust_context)
        front = non_dominated_front(report_population)
        fronts_by_generation.append([item.objectives for item in front if item.objectives is not None])
        metrics = generation_metrics(front, report_diversity_population)
        diagnostics.append(
            {
                "variant": variant,
                "seed": seed,
                "generation": generation,
                "CVR": metrics["boundary_CVR_estimate"],
                "best_delay": metrics["best_delay"],
                "best_energy": metrics["best_energy"],
                "online_runtime_s": time.perf_counter() - start,
                "physical_evaluations": physical_evaluations,
                "dnn_evaluations": dnn_evaluations,
            }
        )
        if generation == generations:
            break

        mutation_rate = 1.0 / problem.dimension * 1.5 * 1.25
        if config.use_adaptive_gin:
            unique_assignments = len({tuple(item.assignment) for item in population})
            if unique_assignments < max(3, population_size // 4):
                mutation_rate *= 2.5
        if config.use_surrogate:
            children, proxy_count = proposed_proxy_offspring(
                population,
                population_size,
                problem.dimension,
                rng,
                proxy_metrics,
                mutation_rate,
                proxy_candidates_per_parent,
            )
            dnn_evaluations += proxy_count
        else:
            children = plain_children(population, population_size, problem.dimension, rng, mutation_rate)
        if config.use_adaptive_gin and generation > 0 and generation % 5 == 0:
            injection_count = max(2, population_size // 10)
            children[:injection_count] = [
                Individual(boundary_aware_assignment(proxy_metrics, rng))
                for _ in range(injection_count)
            ]

        physical_evaluations += evaluate_population(problem, children, active_context)
        combined = population + children
        archive = robust_archive_select([*archive, *combined], archive_size)
        if config.use_adaptive_gin:
            population = select_diverse_population(archive, population_size, rng)
        else:
            population = select_by_algorithm("Proposed-SA-BLEA-Lite", [*combined, *archive], population_size, rng, True)
    return fronts_by_generation, diagnostics


def summarize(raw_rows: list[dict], generations: int) -> list[dict]:
    summary_rows = []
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
                    "CVR_mean": float(np.mean([float(row["CVR"]) for row in rows])),
                    "CVR_std": float(np.std([float(row["CVR"]) for row in rows])),
                    "online_runtime_s_mean": float(np.mean([float(row["online_runtime_s"]) for row in rows])),
                    "online_runtime_s_std": float(np.std([float(row["online_runtime_s"]) for row in rows])),
                    "physical_evaluations_mean": float(
                        np.mean([float(row["physical_evaluations"]) for row in rows])
                    ),
                    "physical_evaluations_std": float(
                        np.std([float(row["physical_evaluations"]) for row in rows])
                    ),
                    "dnn_evaluations_mean": float(np.mean([float(row["dnn_evaluations"]) for row in rows])),
                    "dnn_evaluations_std": float(np.std([float(row["dnn_evaluations"]) for row in rows])),
                }
            )
    return summary_rows


def save_hv_igd(path: Path, summary_rows: list[dict]) -> None:
    final_generation = max(int(row["generation"]) for row in summary_rows)
    rows = [row for row in summary_rows if int(row["generation"]) == final_generation]
    labels = [row["variant"] for row in rows]
    hv = [float(row["HV_mean"]) for row in rows]
    igd_values = [float(row["IGD_mean"]) for row in rows]
    x = np.arange(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.bar(x - width / 2, hv, width, label="HV")
    ax.bar(x + width / 2, igd_values, width, label="IGD")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_title("Exp-6 Ablation HV/IGD")
    ax.set_ylabel("Metric value")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_runtime(path: Path, summary_rows: list[dict]) -> None:
    final_generation = max(int(row["generation"]) for row in summary_rows)
    rows = [row for row in summary_rows if int(row["generation"]) == final_generation]
    labels = [row["variant"] for row in rows]
    runtime = [float(row["online_runtime_s_mean"]) for row in rows]
    physical = [float(row["physical_evaluations_mean"]) for row in rows]
    dnn = [float(row["dnn_evaluations_mean"]) for row in rows]
    x = np.arange(len(labels))
    fig, ax1 = plt.subplots(figsize=(9, 4.8))
    ax1.bar(x - 0.2, runtime, 0.4, label="online_runtime_s")
    ax1.set_ylabel("Runtime (s)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=20, ha="right")
    ax2 = ax1.twinx()
    ax2.plot(x, physical, marker="o", color="tab:orange", label="physical_evaluations")
    ax2.plot(x, dnn, marker="s", color="tab:green", label="dnn_evaluations")
    ax2.set_ylabel("Evaluation count")
    lines, names = ax1.get_legend_handles_labels()
    lines2, names2 = ax2.get_legend_handles_labels()
    ax1.legend(lines + lines2, names + names2, loc="best")
    ax1.set_title("Exp-6 Runtime and Evaluation Counts")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def run_exp6_ablation(
    seeds: list[int] | None = None,
    population_size: int = 40,
    generations: int = 30,
    task_count: int = 20,
    boundary_samples: int = 8,
    boundary_enhanced_ratio: float = 1.0,
    raw_path: str | Path = "outputs/tables/exp6_ablation_raw.csv",
    summary_path: str | Path = "outputs/tables/exp6_ablation_summary.csv",
    figure_dir: str | Path = "outputs/figures",
) -> list[dict]:
    seeds = SEEDS if seeds is None else seeds
    problem = SchedulingProblem.random(task_count, np.random.default_rng(42))
    formal_lhs_context = {
        "lambda_T": 1.0,
        "lambda_E": 1.0,
        "boundary_xi": ordinary_lhs_boundary_vectors(
            task_count,
            boundary_samples,
            2042,
            problem.perturbation_bound,
        ),
        "sampling_method": "ordinary_lhs",
        "belhs_strength": 0.0,
        "formal_boundary_enhancement_enabled": False,
    }
    iid_context = {
        "lambda_T": 1.0,
        "lambda_E": 1.0,
        "boundary_xi": iid_uniform_boundary_vectors(
            task_count,
            boundary_samples,
            2042,
            problem.perturbation_bound,
        ),
        "sampling_method": "iid_uniform_random",
    }
    exp11_elites = load_exp11_elites(task_count)
    all_fronts: dict[tuple[str, int, int], list[tuple[float, float, float]]] = {}
    diagnostics_by_key: dict[tuple[str, int, int], dict] = {}
    final_points = []

    for variant_index, variant in enumerate(VARIANTS):
        robust_context = iid_context if variant == "w/o LHS Stratification" else formal_lhs_context
        for seed in seeds:
            fronts, diagnostics = run_variant(
                variant,
                problem,
                10000 * variant_index + seed,
                population_size,
                generations,
                robust_context,
                exp11_elites,
                proxy_candidates_per_parent=3,
                archive_size=max(60, population_size),
            )
            for generation, front in enumerate(fronts):
                all_fronts[(variant, seed, generation)] = front
            for row in diagnostics:
                diagnostics_by_key[(variant, seed, int(row["generation"]))] = row
            final_points.extend(fronts[-1])

    final_array = np.array(final_points, dtype=float)
    reference_front = final_array[non_dominated_indices([tuple(point) for point in final_array])]
    all_points = np.array([point for front in all_fronts.values() for point in front], dtype=float)
    low = all_points.min(axis=0)
    high = all_points.max(axis=0)
    reference_point = high + 0.15 * np.maximum(high - low, 1.0)

    raw_rows = []
    for variant in VARIANTS:
        for seed in seeds:
            for generation in range(generations + 1):
                front = np.array(all_fronts[(variant, seed, generation)], dtype=float)
                diagnostic = diagnostics_by_key[(variant, seed, generation)]
                raw_rows.append(
                    {
                        **diagnostic,
                        "HV": approximate_hv(front, reference_point, low),
                        "IGD": igd(front, reference_front, low, reference_point),
                    }
                )

    summary_rows = summarize(raw_rows, generations)
    write_rows(raw_path, raw_rows, RAW_FIELDS)
    write_rows(summary_path, summary_rows, SUMMARY_FIELDS)
    figure_output = Path(figure_dir)
    figure_output.mkdir(parents=True, exist_ok=True)
    save_hv_igd(figure_output / "exp6_ablation_hv_igd.png", summary_rows)
    save_runtime(figure_output / "exp6_runtime_comparison.png", summary_rows)
    return summary_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Exp-6 SA-BLEA-Lite ablation study")
    parser.add_argument("--population", type=int, default=40)
    parser.add_argument("--generations", type=int, default=30)
    parser.add_argument("--tasks", type=int, default=20)
    parser.add_argument("--boundary-samples", type=int, default=8)
    parser.add_argument("--boundary-enhanced-ratio", type=float, default=1.0)
    parser.add_argument("--raw-output", default="outputs/tables/exp6_ablation_raw.csv")
    parser.add_argument("--summary-output", default="outputs/tables/exp6_ablation_summary.csv")
    parser.add_argument("--figure-dir", default="outputs/figures")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary_rows = run_exp6_ablation(
        population_size=args.population,
        generations=args.generations,
        task_count=args.tasks,
        boundary_samples=args.boundary_samples,
        boundary_enhanced_ratio=args.boundary_enhanced_ratio,
        raw_path=args.raw_output,
        summary_path=args.summary_output,
        figure_dir=args.figure_dir,
    )
    final_generation = max(int(row["generation"]) for row in summary_rows)
    for row in summary_rows:
        if int(row["generation"]) == final_generation:
            print(
                f"{row['variant']}: HV={float(row['HV_mean']):.4f} +/- {float(row['HV_std']):.4f}, "
                f"IGD={float(row['IGD_mean']):.4f} +/- {float(row['IGD_std']):.4f}, "
                f"CVR={float(row['CVR_mean']):.4f} +/- {float(row['CVR_std']):.4f}, "
                f"runtime={float(row['online_runtime_s_mean']):.4f} +/- {float(row['online_runtime_s_std']):.4f}"
            )


if __name__ == "__main__":
    main()
