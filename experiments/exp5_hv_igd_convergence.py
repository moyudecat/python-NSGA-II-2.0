"""Exp-5: multi-algorithm HV/IGD convergence comparison.

Algorithms that are not fully implemented are exposed through a common Lite
interface and marked in method_note. MC-NSGA-II is used only to build an
approximate reference front for IGD.
"""

from __future__ import annotations

import argparse
import os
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
    boundary_vectors,
    evaluate_assignment,
    igd,
    load_exp11_elites,
    non_dominated_indices,
    run_algorithm,
    write_rows,
)
from src.problem import SchedulingProblem


METHODS = ["NSGA-II", "MOEA/D", "AGE-MOEA-II", "C-TAEA", "SA-BLEA"]
METHOD_IMPL = {
    "NSGA-II": "NSGA-II",
    "MOEA/D": "MOEA/D-Lite",
    "AGE-MOEA-II": "AGE-MOEA-II-Lite",
    "C-TAEA": "C-TAEA-Lite",
    "SA-BLEA": "Proposed-SA-BLEA-Lite",
}
METHOD_NOTES = {
    "NSGA-II": "implemented NSGA-II baseline",
    "MOEA/D": "Lite version via unified decomposition-style selector",
    "AGE-MOEA-II": "Lite version via geometry-aware selector",
    "C-TAEA": "Lite version via constraint-aware selector",
    "SA-BLEA": "Lite version with proxy pre-screening and robust archive",
}
SEEDS = [0, 1, 2, 3, 4]
RAW_FIELDS = [
    "method",
    "method_note",
    "seed",
    "generation",
    "HV",
    "IGD",
    "best_delay",
    "best_energy",
    "feasible_ratio",
]
SUMMARY_FIELDS = [
    "method",
    "method_note",
    "generation",
    "HV_mean",
    "HV_std",
    "IGD_mean",
    "IGD_std",
    "best_delay_mean",
    "best_delay_std",
    "best_energy_mean",
    "best_energy_std",
    "feasible_ratio_mean",
    "feasible_ratio_std",
]
FIGURE_NAMES = ["exp5_hv_curve.png", "exp5_igd_curve.png"]


def front_metrics(front: list[tuple[float, float, float]]) -> dict[str, float]:
    values = np.array(front, dtype=float)
    return {
        "best_delay": float(values[:, 0].min()),
        "best_energy": float(values[:, 1].min()),
        "feasible_ratio": float(np.mean(values[:, 2] <= 1e-12)),
    }


def monte_carlo_reference_front(
    problem: SchedulingProblem,
    robust_context: dict,
    sample_count: int,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    points = []
    for _ in range(sample_count):
        assignment = rng.integers(0, 2, problem.dimension).tolist()
        points.append(evaluate_assignment(problem, assignment, robust_context))
    points_array = np.array(points, dtype=float)
    reference_indices = non_dominated_indices([tuple(point) for point in points_array])
    return points_array[reference_indices]


def summarize(raw_rows: list[dict], generations: int) -> list[dict]:
    summary_rows = []
    for method in METHODS:
        method_rows = [row for row in raw_rows if row["method"] == method]
        for generation in range(generations + 1):
            rows = [row for row in method_rows if int(row["generation"]) == generation]
            summary_rows.append(
                {
                    "method": method,
                    "method_note": METHOD_NOTES[method],
                    "generation": generation,
                    "HV_mean": float(np.mean([float(row["HV"]) for row in rows])),
                    "HV_std": float(np.std([float(row["HV"]) for row in rows])),
                    "IGD_mean": float(np.mean([float(row["IGD"]) for row in rows])),
                    "IGD_std": float(np.std([float(row["IGD"]) for row in rows])),
                    "best_delay_mean": float(np.mean([float(row["best_delay"]) for row in rows])),
                    "best_delay_std": float(np.std([float(row["best_delay"]) for row in rows])),
                    "best_energy_mean": float(np.mean([float(row["best_energy"]) for row in rows])),
                    "best_energy_std": float(np.std([float(row["best_energy"]) for row in rows])),
                    "feasible_ratio_mean": float(np.mean([float(row["feasible_ratio"]) for row in rows])),
                    "feasible_ratio_std": float(np.std([float(row["feasible_ratio"]) for row in rows])),
                }
            )
    return summary_rows


def save_curve(path: Path, summary_rows: list[dict], metric: str, title: str, ylabel: str) -> None:
    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    for method in METHODS:
        rows = [row for row in summary_rows if row["method"] == method]
        generations = np.array([int(row["generation"]) for row in rows])
        mean = np.array([float(row[f"{metric}_mean"]) for row in rows])
        std = np.array([float(row[f"{metric}_std"]) for row in rows])
        ax.plot(generations, mean, marker="o", markersize=3, label=method)
        ax.fill_between(generations, mean - std, mean + std, alpha=0.12)
    ax.set_title(title)
    ax.set_xlabel("generation")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def run_exp5_hv_igd(
    seeds: list[int] | None = None,
    population_size: int = 30,
    generations: int = 20,
    task_count: int = 20,
    boundary_samples: int = 8,
    mc_reference_samples: int = 500,
    raw_path: str | Path = "outputs/tables/exp5_hv_igd_raw.csv",
    summary_path: str | Path = "outputs/tables/exp5_hv_igd_summary.csv",
    figure_dir: str | Path = "outputs/figures",
) -> list[dict]:
    seeds = SEEDS if seeds is None else seeds
    problem = SchedulingProblem.random(task_count, np.random.default_rng(42))
    robust_context = {
        "lambda_T": 1.0,
        "lambda_E": 1.0,
        "boundary_xi": boundary_vectors(
            task_count,
            boundary_samples,
            np.random.default_rng(7042),
            problem.perturbation_bound,
        ),
    }
    exp11_elites = load_exp11_elites(task_count)
    all_fronts: dict[tuple[str, int, int], list[tuple[float, float, float]]] = {}
    final_points = []

    for method_index, method in enumerate(METHODS):
        algorithm = METHOD_IMPL[method]
        for seed in seeds:
            fronts, _, _ = run_algorithm(
                algorithm,
                problem,
                seed,
                population_size,
                generations,
                10_000 * method_index + seed,
                robust_context,
                enhanced=(method == "SA-BLEA"),
                exp11_elites=exp11_elites if method == "SA-BLEA" else None,
                proxy_candidates_per_parent=3,
                archive_size=max(60, population_size),
            )
            for generation, front in enumerate(fronts):
                all_fronts[(method, seed, generation)] = front
            final_points.extend(fronts[-1])

    mc_front = monte_carlo_reference_front(problem, robust_context, mc_reference_samples, seed=99_001)
    final_array = np.array([*final_points, *[tuple(point) for point in mc_front]], dtype=float)
    reference_front = final_array[non_dominated_indices([tuple(point) for point in final_array])]
    all_points = np.array([point for front in all_fronts.values() for point in front] + [tuple(p) for p in mc_front])
    low = all_points.min(axis=0)
    high = all_points.max(axis=0)
    reference_point = high + 0.15 * np.maximum(high - low, 1.0)

    raw_rows = []
    for method in METHODS:
        for seed in seeds:
            for generation in range(generations + 1):
                front = all_fronts[(method, seed, generation)]
                front_array = np.array(front, dtype=float)
                metrics = front_metrics(front)
                raw_rows.append(
                    {
                        "method": method,
                        "method_note": METHOD_NOTES[method],
                        "seed": seed,
                        "generation": generation,
                        "HV": approximate_hv(front_array, reference_point, low),
                        "IGD": igd(front_array, reference_front, low, reference_point),
                        **metrics,
                    }
                )

    summary_rows = summarize(raw_rows, generations)
    write_rows(raw_path, raw_rows, RAW_FIELDS)
    write_rows(summary_path, summary_rows, SUMMARY_FIELDS)
    figure_output = Path(figure_dir)
    figure_output.mkdir(parents=True, exist_ok=True)
    save_curve(figure_output / "exp5_hv_curve.png", summary_rows, "HV", "Exp-5 HV Convergence", "HV")
    save_curve(figure_output / "exp5_igd_curve.png", summary_rows, "IGD", "Exp-5 IGD Convergence", "IGD")
    return summary_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Exp-5 HV/IGD convergence comparison")
    parser.add_argument("--population", type=int, default=30)
    parser.add_argument("--generations", type=int, default=20)
    parser.add_argument("--tasks", type=int, default=20)
    parser.add_argument("--boundary-samples", type=int, default=8)
    parser.add_argument("--mc-reference-samples", type=int, default=500)
    parser.add_argument("--raw-output", default="outputs/tables/exp5_hv_igd_raw.csv")
    parser.add_argument("--summary-output", default="outputs/tables/exp5_hv_igd_summary.csv")
    parser.add_argument("--figure-dir", default="outputs/figures")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary_rows = run_exp5_hv_igd(
        population_size=args.population,
        generations=args.generations,
        task_count=args.tasks,
        boundary_samples=args.boundary_samples,
        mc_reference_samples=args.mc_reference_samples,
        raw_path=args.raw_output,
        summary_path=args.summary_output,
        figure_dir=args.figure_dir,
    )
    final_generation = max(int(row["generation"]) for row in summary_rows)
    for row in summary_rows:
        if int(row["generation"]) == final_generation:
            print(
                f"{row['method']}: HV={float(row['HV_mean']):.4f} +/- {float(row['HV_std']):.4f}, "
                f"IGD={float(row['IGD_mean']):.4f} +/- {float(row['IGD_std']):.4f}"
            )


if __name__ == "__main__":
    main()
