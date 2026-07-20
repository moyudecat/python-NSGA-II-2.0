"""Exp-7: compare MEC assignment baselines with NSGA-II representatives."""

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

from src.problem import SchedulingProblem


COMPARISON_FIELDS = [
    "method",
    "total_delay_s",
    "total_energy_j",
    "total_qos_violation_s",
    "qos_satisfaction_rate",
    "is_feasible",
]
FIGURE_NAMES = [
    "exp7_baseline_delay_energy.png",
    "exp7_baseline_qos.png",
]


def read_csv_rows(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def evaluate_assignment(problem: SchedulingProblem, assignment: list[int], xi: np.ndarray, method: str) -> dict:
    _, summary = problem.evaluate_mec_solution(assignment, xi)
    return {
        "method": method,
        "total_delay_s": summary["total_delay_s"],
        "total_energy_j": summary["total_energy_j"],
        "total_qos_violation_s": summary["total_qos_violation_s"],
        "qos_satisfaction_rate": summary["qos_satisfaction_rate"],
        "is_feasible": summary["total_qos_violation_s"] == 0,
    }


def greedy_assignment(problem: SchedulingProblem, xi: np.ndarray) -> list[int]:
    assignment = []
    for task in problem.tasks:
        local = problem.evaluate_mec_task(task.task_id, 0, float(xi[task.task_id]))
        edge = problem.evaluate_mec_task(task.task_id, 1, float(xi[task.task_id]))
        local_violation = max(0.0, local["total_delay_s"] - task.qos_deadline_s)
        edge_violation = max(0.0, edge["total_delay_s"] - task.qos_deadline_s)
        if edge_violation < local_violation:
            assignment.append(1)
        elif edge_violation > local_violation:
            assignment.append(0)
        else:
            assignment.append(1 if edge["total_delay_s"] < local["total_delay_s"] else 0)
    return assignment


def random_representative(problem: SchedulingProblem, xi: np.ndarray, rng: np.random.Generator, samples: int) -> list[int]:
    candidates = []
    for _ in range(samples):
        assignment = rng.integers(0, 2, problem.dimension).tolist()
        _, summary = problem.evaluate_mec_solution(assignment, xi)
        candidates.append((assignment, summary))

    delay_scale = max(summary["total_delay_s"] for _, summary in candidates)
    energy_scale = max(summary["total_energy_j"] for _, summary in candidates)
    penalty_scale = max(max(summary["total_qos_violation_s"] for _, summary in candidates), 1e-12)

    def score(item: tuple[list[int], dict]) -> float:
        _, summary = item
        return (
            summary["total_delay_s"] / delay_scale
            + summary["total_energy_j"] / energy_scale
            + summary["total_qos_violation_s"] / penalty_scale
        )

    return min(candidates, key=score)[0]


def nsga2_representatives(pareto_path: str | Path) -> list[dict]:
    pareto = read_csv_rows(pareto_path)
    if not pareto:
        return []
    best_delay = min(pareto, key=lambda row: float(row["objective_delay"]))
    best_energy = min(pareto, key=lambda row: float(row["objective_energy"]))

    delay_scale = max(float(row["objective_delay"]) for row in pareto)
    energy_scale = max(float(row["objective_energy"]) for row in pareto)
    penalty_scale = max(max(float(row["objective_penalty"]) for row in pareto), 1e-12)

    def balanced_score(row: dict[str, str]) -> float:
        return (
            float(row["objective_delay"]) / delay_scale
            + float(row["objective_energy"]) / energy_scale
            + float(row["objective_penalty"]) / penalty_scale
        )

    best_balanced = min(pareto, key=balanced_score)
    selected = [
        ("NSGA-II-best-delay", best_delay),
        ("NSGA-II-best-energy", best_energy),
        ("NSGA-II-best-balanced", best_balanced),
    ]
    rows = []
    seen = set()
    for method, row in selected:
        key = (method, row["assignment"])
        if key in seen:
            continue
        seen.add(key)
        rows.append(
            {
                "method": method,
                "total_delay_s": float(row["total_delay_s"]),
                "total_energy_j": float(row["total_energy_j"]),
                "total_qos_violation_s": float(row["total_qos_violation_s"]),
                "qos_satisfaction_rate": float(row["qos_satisfaction_rate"]),
                "is_feasible": float(row["total_qos_violation_s"]) == 0.0,
            }
        )
    return rows


def build_comparison_rows(
    task_count: int,
    seed: int,
    random_samples: int,
    pareto_path: str | Path,
) -> list[dict]:
    rng = np.random.default_rng(seed)
    problem = SchedulingProblem.random(task_count, rng)
    xi = problem.sample_perturbation(rng)
    rows = [
        evaluate_assignment(problem, [0] * problem.dimension, xi, "All-local"),
        evaluate_assignment(problem, [1] * problem.dimension, xi, "All-edge"),
        evaluate_assignment(
            problem,
            random_representative(problem, xi, rng, random_samples),
            xi,
            "Random",
        ),
        evaluate_assignment(problem, greedy_assignment(problem, xi), xi, "Greedy"),
    ]
    rows.extend(nsga2_representatives(pareto_path))
    return rows


def write_comparison(path: str | Path, rows: list[dict]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=COMPARISON_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def save_delay_energy_plot(path: Path, rows: list[dict]) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = [float(row["total_delay_s"]) for row in rows]
    y = [float(row["total_energy_j"]) for row in rows]
    labels = [row["method"] for row in rows]
    ax.scatter(x, y, s=70)
    for delay, energy, label in zip(x, y, labels):
        ax.annotate(label, (delay, energy), fontsize=8, xytext=(4, 4), textcoords="offset points")
    ax.set_title("Baseline Delay-Energy Comparison")
    ax.set_xlabel("Total delay (s)")
    ax.set_ylabel("Total energy (J)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_qos_plot(path: Path, rows: list[dict]) -> None:
    labels = [row["method"] for row in rows]
    values = [float(row["qos_satisfaction_rate"]) for row in rows]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(range(len(labels)), values)
    ax.set_title("QoS Satisfaction Rate")
    ax.set_ylabel("Rate")
    ax.set_ylim(0, 1.05)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=25, ha="right")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def run_exp7(
    task_count: int = 8,
    seed: int = 42,
    random_samples: int = 50,
    pareto_path: str | Path = "outputs/tables/exp5_nsga2_mec_pareto.csv",
    comparison_path: str | Path = "outputs/tables/exp7_baseline_comparison.csv",
    figure_dir: str | Path = "outputs/figures",
) -> list[dict]:
    rows = build_comparison_rows(task_count, seed, random_samples, pareto_path)
    write_comparison(comparison_path, rows)
    figure_output = Path(figure_dir)
    figure_output.mkdir(parents=True, exist_ok=True)
    save_delay_energy_plot(figure_output / "exp7_baseline_delay_energy.png", rows)
    save_qos_plot(figure_output / "exp7_baseline_qos.png", rows)
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Exp-7 baseline comparison")
    parser.add_argument("--tasks", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--random-samples", type=int, default=50)
    parser.add_argument("--pareto", default="outputs/tables/exp5_nsga2_mec_pareto.csv")
    parser.add_argument("--comparison-output", default="outputs/tables/exp7_baseline_comparison.csv")
    parser.add_argument("--figure-dir", default="outputs/figures")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = run_exp7(
        task_count=args.tasks,
        seed=args.seed,
        random_samples=args.random_samples,
        pareto_path=args.pareto,
        comparison_path=args.comparison_output,
        figure_dir=args.figure_dir,
    )
    print(f"Compared {len(rows)} MEC methods")
    for row in rows:
        print(
            f"{row['method']}: delay={float(row['total_delay_s']):.6f}, "
            f"energy={float(row['total_energy_j']):.6f}, "
            f"qos={float(row['qos_satisfaction_rate']):.3f}"
        )


if __name__ == "__main__":
    main()
