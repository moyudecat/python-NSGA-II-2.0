"""Exp-8: edge resource scaling engineering interpretation.

This experiment keeps the existing paper experiments untouched and runs a
lightweight SA-BLEA-Lite resource-scaling study. The current MEC evaluator has
explicit local/edge assignments; cloud_ratio is therefore reported as 0.0 for
forward compatibility with three-place offloading experiments.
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
    boundary_aware_assignment,
    boundary_vectors,
    build_proxy_task_metrics,
    evaluate_population,
    initial_population,
    load_exp11_elites,
    proposed_proxy_offspring,
    robust_archive_select,
    select_diverse_population,
    write_rows,
)
from src.problem import SchedulingProblem


EDGE_RESOURCE_SCALES = [0.4, 0.6, 0.8, 1.0, 1.2]
RAW_FIELDS = [
    "edge_resource_scale",
    "seed",
    "total_delay",
    "total_energy",
    "qos_rate",
    "local_ratio",
    "edge_ratio",
    "cloud_ratio",
    "online_runtime_s",
]
SUMMARY_FIELDS = [
    "edge_resource_scale",
    "total_delay_mean",
    "total_delay_std",
    "total_energy_mean",
    "total_energy_std",
    "qos_rate_mean",
    "qos_rate_std",
    "local_ratio_mean",
    "local_ratio_std",
    "edge_ratio_mean",
    "edge_ratio_std",
    "cloud_ratio_mean",
    "cloud_ratio_std",
    "online_runtime_s_mean",
    "online_runtime_s_std",
]
FIGURE_NAMES = [
    "exp8_delay_energy_scaling.png",
    "exp8_offloading_ratio_scaling.png",
    "exp8_qos_scaling.png",
]
PAPER_TABLE_FIELDS = [
    "edge_resource_scale",
    "total_delay_mean_std",
    "total_energy_mean_std",
    "qos_rate_mean_std",
    "local_ratio_mean_std",
    "edge_ratio_mean_std",
    "cloud_ratio_mean_std",
    "online_runtime_s_mean_std",
    "main_conclusion",
]


@contextmanager
def scaled_edge_resource(scale: float):
    """Scale edge compute and cache-related transfer capacity temporarily."""
    baseline = {
        "EDGE_CPU_GHZ": SchedulingProblem.EDGE_CPU_GHZ,
        "EDGE_UPLINK_MBPS": SchedulingProblem.EDGE_UPLINK_MBPS,
        "EDGE_DOWNLINK_MBPS": SchedulingProblem.EDGE_DOWNLINK_MBPS,
    }
    cache_transfer_factor = 0.65 + 0.35 * scale
    SchedulingProblem.EDGE_CPU_GHZ = baseline["EDGE_CPU_GHZ"] * scale
    SchedulingProblem.EDGE_UPLINK_MBPS = baseline["EDGE_UPLINK_MBPS"] * cache_transfer_factor
    SchedulingProblem.EDGE_DOWNLINK_MBPS = baseline["EDGE_DOWNLINK_MBPS"] * cache_transfer_factor
    try:
        yield
    finally:
        for name, value in baseline.items():
            setattr(SchedulingProblem, name, value)


def offloading_ratios(assignment: list[int]) -> tuple[float, float, float]:
    decisions = np.array(assignment, dtype=int)
    if decisions.size == 0:
        return 0.0, 0.0, 0.0
    local_ratio = float(np.mean(decisions == 0))
    edge_ratio = float(np.mean(decisions == 1))
    cloud_ratio = float(np.mean(decisions == 2))
    return local_ratio, edge_ratio, cloud_ratio


def balanced_solution(candidates: list[Individual]) -> Individual:
    valid = [candidate for candidate in candidates if candidate.objectives is not None]
    if not valid:
        raise ValueError("at least one evaluated candidate is required")
    values = np.array([candidate.objectives for candidate in valid], dtype=float)
    ideal = values.min(axis=0)
    ranges = np.maximum(values.max(axis=0) - ideal, 1e-12)
    normalized = (values - ideal) / ranges
    scores = np.linalg.norm(normalized[:, :2], axis=1) + 0.25 * normalized[:, 2]
    return valid[int(np.argmin(scores))]


def run_sablea_lite_once(
    problem: SchedulingProblem,
    seed: int,
    population_size: int,
    generations: int,
    lambda_T: float,
    lambda_E: float,
    boundary_samples: int,
    proxy_candidates_per_parent: int,
    archive_size: int,
    exp11_elites: list[list[int]],
) -> dict:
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
    evaluate_population(problem, population, robust_context)
    proxy_metrics = build_proxy_task_metrics(problem, robust_context)
    archive: list[Individual] = []

    for generation in range(generations):
        archive = robust_archive_select([*archive, *population], archive_size)
        unique_assignments = len({tuple(individual.assignment) for individual in population})
        mutation_rate = 1.0 / problem.dimension * 1.5 * 1.25
        if unique_assignments < max(3, population_size // 4):
            mutation_rate *= 2.5
        children, _proxy_count = proposed_proxy_offspring(
            population,
            population_size,
            problem.dimension,
            rng,
            proxy_metrics,
            mutation_rate,
            proxy_candidates_per_parent,
        )
        if generation > 0 and generation % 5 == 0:
            injection_count = max(2, population_size // 10)
            children[:injection_count] = [
                Individual(boundary_aware_assignment(proxy_metrics, rng))
                for _ in range(injection_count)
            ]
        evaluate_population(problem, children, robust_context)
        archive = robust_archive_select([*archive, *population, *children], archive_size)
        population = select_diverse_population(archive, population_size, rng)

    final_pool = robust_archive_select([*archive, *population], archive_size)
    selected = balanced_solution(final_pool)
    _task_rows, summary = problem.evaluate_mec_solution(selected.assignment)
    local_ratio, edge_ratio, cloud_ratio = offloading_ratios(selected.assignment)
    return {
        "seed": seed,
        "total_delay": float(summary["total_delay_s"]),
        "total_energy": float(summary["total_energy_j"]),
        "qos_rate": float(summary["qos_satisfaction_rate"]),
        "local_ratio": local_ratio,
        "edge_ratio": edge_ratio,
        "cloud_ratio": cloud_ratio,
        "online_runtime_s": time.perf_counter() - start,
    }


def summarize(raw_rows: list[dict]) -> list[dict]:
    rows = []
    for scale in sorted({float(row["edge_resource_scale"]) for row in raw_rows}):
        scale_rows = [row for row in raw_rows if float(row["edge_resource_scale"]) == scale]
        summary = {"edge_resource_scale": scale}
        for field in (
            "total_delay",
            "total_energy",
            "qos_rate",
            "local_ratio",
            "edge_ratio",
            "cloud_ratio",
            "online_runtime_s",
        ):
            values = np.array([float(row[field]) for row in scale_rows], dtype=float)
            summary[f"{field}_mean"] = float(values.mean())
            summary[f"{field}_std"] = float(values.std())
        rows.append(summary)
    return rows


def mean_std(row: dict, field: str, digits: int = 4) -> str:
    return f"{float(row[f'{field}_mean']):.{digits}f} +/- {float(row[f'{field}_std']):.{digits}f}"


def conclusion_for_scale(row: dict) -> str:
    scale = float(row["edge_resource_scale"])
    edge_ratio = float(row["edge_ratio_mean"])
    if scale < 0.7:
        resource_state = "limited edge resources"
    elif scale < 1.0:
        resource_state = "moderate edge resources"
    else:
        resource_state = "abundant edge resources"
    if edge_ratio < 0.33:
        trend = "mostly local execution"
    elif edge_ratio < 0.40:
        trend = "mixed local-edge offloading"
    else:
        trend = "stronger edge offloading tendency"
    return f"{resource_state}; {trend}"


def build_paper_table(summary_rows: list[dict]) -> list[dict]:
    rows = []
    for row in summary_rows:
        rows.append(
            {
                "edge_resource_scale": row["edge_resource_scale"],
                "total_delay_mean_std": mean_std(row, "total_delay"),
                "total_energy_mean_std": mean_std(row, "total_energy"),
                "qos_rate_mean_std": mean_std(row, "qos_rate"),
                "local_ratio_mean_std": mean_std(row, "local_ratio"),
                "edge_ratio_mean_std": mean_std(row, "edge_ratio"),
                "cloud_ratio_mean_std": mean_std(row, "cloud_ratio"),
                "online_runtime_s_mean_std": mean_std(row, "online_runtime_s"),
                "main_conclusion": conclusion_for_scale(row),
            }
        )
    return rows


def save_delay_energy_plot(path: Path, summary_rows: list[dict]) -> None:
    x = np.array([float(row["edge_resource_scale"]) for row in summary_rows])
    delay_mean = np.array([float(row["total_delay_mean"]) for row in summary_rows])
    delay_std = np.array([float(row.get("total_delay_std", 0.0)) for row in summary_rows])
    energy_mean = np.array([float(row["total_energy_mean"]) for row in summary_rows])
    energy_std = np.array([float(row.get("total_energy_std", 0.0)) for row in summary_rows])
    fig, axes = plt.subplots(2, 1, figsize=(7.5, 6.0), sharex=True)
    axes[0].errorbar(x, delay_mean, yerr=delay_std, marker="o", capsize=4, linewidth=1.8)
    axes[0].set_ylabel("Total delay (s)")
    axes[0].set_title("Exp-8 Delay under Edge Resource Scaling")
    axes[0].grid(True, alpha=0.25)
    axes[1].errorbar(
        x,
        energy_mean,
        yerr=energy_std,
        marker="s",
        capsize=4,
        linewidth=1.8,
        color="tab:orange",
    )
    axes[1].set_xlabel("Edge resource scale")
    axes[1].set_ylabel("Total energy (J)")
    axes[1].set_title("Exp-8 Energy under Edge Resource Scaling")
    axes[1].grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_ratio_plot(path: Path, summary_rows: list[dict]) -> None:
    x = np.array([float(row["edge_resource_scale"]) for row in summary_rows])
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for field, label in (
        ("local_ratio", "local_ratio"),
        ("edge_ratio", "edge_ratio"),
    ):
        mean = np.array([float(row[f"{field}_mean"]) for row in summary_rows])
        std = np.array([float(row.get(f"{field}_std", 0.0)) for row in summary_rows])
        ax.errorbar(x, mean, yerr=std, marker="o", capsize=4, linewidth=1.8, label=label)
    ax.set_title("Exp-8 Local/Edge Offloading Ratio")
    ax.set_xlabel("Edge resource scale")
    ax.set_ylabel("Ratio")
    ax.set_ylim(0.0, 1.0)
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_qos_plot(path: Path, summary_rows: list[dict]) -> None:
    x = np.array([float(row["edge_resource_scale"]) for row in summary_rows])
    qos_mean = np.array([float(row["qos_rate_mean"]) for row in summary_rows])
    qos_std = np.array([float(row.get("qos_rate_std", 0.0)) for row in summary_rows])
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.errorbar(x, qos_mean, yerr=qos_std, marker="o", capsize=4, linewidth=1.8)
    ax.set_title("Exp-8 QoS Rate under Edge Resource Scaling")
    ax.set_xlabel("Edge resource scale")
    ax.set_ylabel("QoS rate")
    ax.set_ylim(0.90, 1.00)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def run_exp8(
    edge_resource_scales: list[float] | None = None,
    seeds: list[int] | None = None,
    task_count: int = 20,
    population_size: int = 40,
    generations: int = 30,
    base_seed: int = 42,
    lambda_T: float = 1.0,
    lambda_E: float = 1.0,
    boundary_samples: int = 8,
    proxy_candidates_per_parent: int = 3,
    archive_size: int = 60,
    raw_path: str | Path = "outputs/tables/exp8_resource_scaling_raw.csv",
    summary_path: str | Path = "outputs/tables/exp8_resource_scaling_summary.csv",
    paper_table_path: str | Path = "outputs/tables/table_exp8_resource_scaling_summary.csv",
    figure_dir: str | Path = "outputs/figures",
) -> list[dict]:
    scales = EDGE_RESOURCE_SCALES if edge_resource_scales is None else edge_resource_scales
    run_seeds = [0, 1, 2, 3, 4] if seeds is None else seeds
    problem = SchedulingProblem.random(task_count, np.random.default_rng(base_seed))
    exp11_elites = load_exp11_elites(task_count)
    raw_rows = []
    for scale in scales:
        with scaled_edge_resource(float(scale)):
            for seed in run_seeds:
                row = run_sablea_lite_once(
                    problem,
                    base_seed + int(seed) + int(float(scale) * 1000),
                    population_size,
                    generations,
                    lambda_T,
                    lambda_E,
                    boundary_samples,
                    proxy_candidates_per_parent,
                    archive_size,
                    exp11_elites,
                )
                raw_rows.append({"edge_resource_scale": float(scale), **row, "seed": seed})

    summary_rows = summarize(raw_rows)
    write_rows(raw_path, raw_rows, RAW_FIELDS)
    write_rows(summary_path, summary_rows, SUMMARY_FIELDS)
    write_rows(paper_table_path, build_paper_table(summary_rows), PAPER_TABLE_FIELDS)

    figure_output = Path(figure_dir)
    figure_output.mkdir(parents=True, exist_ok=True)
    save_delay_energy_plot(figure_output / "exp8_delay_energy_scaling.png", summary_rows)
    save_ratio_plot(figure_output / "exp8_offloading_ratio_scaling.png", summary_rows)
    save_qos_plot(figure_output / "exp8_qos_scaling.png", summary_rows)
    return summary_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Exp-8 edge resource scaling experiment")
    parser.add_argument("--tasks", type=int, default=20)
    parser.add_argument("--population", type=int, default=40)
    parser.add_argument("--generations", type=int, default=30)
    parser.add_argument("--base-seed", type=int, default=42)
    parser.add_argument("--raw-output", default="outputs/tables/exp8_resource_scaling_raw.csv")
    parser.add_argument("--summary-output", default="outputs/tables/exp8_resource_scaling_summary.csv")
    parser.add_argument("--paper-table-output", default="outputs/tables/table_exp8_resource_scaling_summary.csv")
    parser.add_argument("--figure-dir", default="outputs/figures")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = run_exp8(
        task_count=args.tasks,
        population_size=args.population,
        generations=args.generations,
        base_seed=args.base_seed,
        raw_path=args.raw_output,
        summary_path=args.summary_output,
        paper_table_path=args.paper_table_output,
        figure_dir=args.figure_dir,
    )
    for row in rows:
        print(
            f"scale={float(row['edge_resource_scale']):.1f}: "
            f"delay={float(row['total_delay_mean']):.4f}, "
            f"energy={float(row['total_energy_mean']):.4f}, "
            f"qos={float(row['qos_rate_mean']):.4f}, "
            f"local={float(row['local_ratio_mean']):.4f}, "
            f"edge={float(row['edge_ratio_mean']):.4f}, "
            f"cloud={float(row['cloud_ratio_mean']):.4f}"
        )


if __name__ == "__main__":
    main()
