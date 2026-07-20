"""Exp-6: visualize and diagnose Exp-5 MEC NSGA-II results."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

Path("outputs/.matplotlib").mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(Path("outputs/.matplotlib").resolve()))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


FIGURE_NAMES = [
    "exp6_convergence_delay.png",
    "exp6_convergence_energy.png",
    "exp6_convergence_penalty.png",
    "exp6_pareto_delay_energy.png",
    "exp6_assignment_heatmap.png",
    "exp6_pareto_metrics_bar.png",
]
SUMMARY_FIELDS = [
    "num_pareto_solutions",
    "unique_assignments",
    "best_delay",
    "best_energy",
    "best_penalty",
    "best_qos_satisfaction_rate",
    "final_unique_assignments",
]


def read_csv_rows(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def as_float(rows: list[dict[str, str]], field: str) -> np.ndarray:
    return np.array([float(row[field]) for row in rows], dtype=float)


def parse_assignment(value: str) -> list[int]:
    return [int(item) for item in json.loads(value)]


def save_line_plot(path: Path, x: np.ndarray, y: np.ndarray, title: str, ylabel: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(x, y, marker="o", linewidth=1.8)
    ax.set_title(title)
    ax.set_xlabel("Generation")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_penalty_plot(path: Path, convergence: list[dict[str, str]]) -> None:
    x = as_float(convergence, "generation")
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(x, as_float(convergence, "best_penalty"), marker="o", label="best")
    ax.plot(x, as_float(convergence, "avg_penalty"), marker="s", label="avg")
    ax.set_title("Penalty Convergence")
    ax.set_xlabel("Generation")
    ax.set_ylabel("QoS Penalty")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_pareto_scatter(path: Path, pareto: list[dict[str, str]]) -> None:
    delay = as_float(pareto, "objective_delay")
    energy = as_float(pareto, "objective_energy")
    penalty = as_float(pareto, "objective_penalty")
    fig, ax = plt.subplots(figsize=(6, 4))
    scatter = ax.scatter(delay, energy, c=penalty, cmap="viridis", s=70, edgecolors="black")
    ax.set_title("Pareto Delay-Energy")
    ax.set_xlabel("Objective Delay")
    ax.set_ylabel("Objective Energy")
    ax.grid(True, alpha=0.3)
    fig.colorbar(scatter, ax=ax, label="Penalty")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_assignment_heatmap(path: Path, pareto: list[dict[str, str]]) -> None:
    assignments = np.array([parse_assignment(row["assignment"]) for row in pareto], dtype=float)
    fig, ax = plt.subplots(figsize=(7, max(3, 0.35 * len(assignments))))
    image = ax.imshow(assignments, aspect="auto", cmap="Blues", vmin=0, vmax=1)
    ax.set_title("Pareto Assignment Heatmap")
    ax.set_xlabel("Task ID")
    ax.set_ylabel("Solution ID")
    ax.set_xticks(range(assignments.shape[1]))
    ax.set_yticks(range(assignments.shape[0]))
    fig.colorbar(image, ax=ax, label="0=local, 1=edge")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_metrics_bar(path: Path, pareto: list[dict[str, str]]) -> None:
    labels = [row["solution_id"] for row in pareto]
    delay = as_float(pareto, "objective_delay")
    energy = as_float(pareto, "objective_energy")
    penalty = as_float(pareto, "objective_penalty")
    series = [delay, energy, penalty]
    normalized = [values / max(values.max(), 1e-12) for values in series]
    x = np.arange(len(labels))
    width = 0.25

    fig, ax = plt.subplots(figsize=(max(6, 0.7 * len(labels)), 4))
    ax.bar(x - width, normalized[0], width, label="delay")
    ax.bar(x, normalized[1], width, label="energy")
    ax.bar(x + width, normalized[2], width, label="penalty")
    ax.set_title("Normalized Pareto Metrics")
    ax.set_xlabel("Solution ID")
    ax.set_ylabel("Normalized value")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def build_summary(pareto: list[dict[str, str]], convergence: list[dict[str, str]]) -> dict[str, float | int]:
    assignments = {row["assignment"] for row in pareto}
    return {
        "num_pareto_solutions": len(pareto),
        "unique_assignments": len(assignments),
        "best_delay": float(min(as_float(pareto, "objective_delay"))),
        "best_energy": float(min(as_float(pareto, "objective_energy"))),
        "best_penalty": float(min(as_float(pareto, "objective_penalty"))),
        "best_qos_satisfaction_rate": float(max(as_float(pareto, "qos_satisfaction_rate"))),
        "final_unique_assignments": int(convergence[-1]["unique_assignments"]),
    }


def run_exp6(
    population_path: str | Path = "outputs/tables/exp5_nsga2_mec_population.csv",
    pareto_path: str | Path = "outputs/tables/exp5_nsga2_mec_pareto.csv",
    summary_path: str | Path = "outputs/tables/exp5_nsga2_mec_summary.csv",
    convergence_path: str | Path = "outputs/tables/exp5_nsga2_mec_convergence.csv",
    figure_dir: str | Path = "outputs/figures",
    visualization_summary_path: str | Path = "outputs/tables/exp6_visualization_summary.csv",
) -> dict[str, float | int]:
    read_csv_rows(population_path)
    read_csv_rows(summary_path)
    pareto = read_csv_rows(pareto_path)
    convergence = read_csv_rows(convergence_path)
    if not pareto:
        raise ValueError("pareto input must contain at least one solution")
    if not convergence:
        raise ValueError("convergence input must contain at least one generation")

    figure_output = Path(figure_dir)
    figure_output.mkdir(parents=True, exist_ok=True)
    generations = as_float(convergence, "generation")
    save_line_plot(
        figure_output / "exp6_convergence_delay.png",
        generations,
        as_float(convergence, "best_delay"),
        "Delay Convergence",
        "Best Delay",
    )
    save_line_plot(
        figure_output / "exp6_convergence_energy.png",
        generations,
        as_float(convergence, "best_energy"),
        "Energy Convergence",
        "Best Energy",
    )
    save_penalty_plot(figure_output / "exp6_convergence_penalty.png", convergence)
    save_pareto_scatter(figure_output / "exp6_pareto_delay_energy.png", pareto)
    save_assignment_heatmap(figure_output / "exp6_assignment_heatmap.png", pareto)
    save_metrics_bar(figure_output / "exp6_pareto_metrics_bar.png", pareto)

    summary = build_summary(pareto, convergence)
    summary_output = Path(visualization_summary_path)
    summary_output.parent.mkdir(parents=True, exist_ok=True)
    with summary_output.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerow(summary)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Exp-6 visualize NSGA-II MEC results")
    parser.add_argument("--population", default="outputs/tables/exp5_nsga2_mec_population.csv")
    parser.add_argument("--pareto", default="outputs/tables/exp5_nsga2_mec_pareto.csv")
    parser.add_argument("--summary", default="outputs/tables/exp5_nsga2_mec_summary.csv")
    parser.add_argument("--convergence", default="outputs/tables/exp5_nsga2_mec_convergence.csv")
    parser.add_argument("--figure-dir", default="outputs/figures")
    parser.add_argument("--visualization-summary", default="outputs/tables/exp6_visualization_summary.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = run_exp6(
        population_path=args.population,
        pareto_path=args.pareto,
        summary_path=args.summary,
        convergence_path=args.convergence,
        figure_dir=args.figure_dir,
        visualization_summary_path=args.visualization_summary,
    )
    print(f"Generated {len(FIGURE_NAMES)} Exp-6 figures")
    print(f"Pareto solutions: {summary['num_pareto_solutions']}")
    print(f"Unique assignments: {summary['unique_assignments']}")


if __name__ == "__main__":
    main()
