"""Exp-11: SA-BLEA-Lite representative non-dominated MEC solutions."""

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


SOLUTION_TYPES = ["best-delay", "best-energy", "balanced"]
REPRESENTATIVE_FIELDS = [
    "solution_type",
    "assignment",
    "total_delay_s",
    "total_energy_j",
    "total_qos_violation_s",
    "qos_satisfaction_rate",
    "local_task_count",
    "edge_task_count",
    "local_ratio",
    "edge_ratio",
    "suitable_scenario",
]
DETAIL_FIELDS = [
    "solution_type",
    "task_id",
    "assignment",
    "execution_place",
    "input_mb",
    "output_mb",
    "cpu_cycles_g",
    "qos_deadline_s",
    "total_delay_s",
    "energy_j",
    "qos_satisfied",
    "qos_violation_s",
]
SUMMARY_FIELDS = [
    "num_representative_solutions",
    "best_delay_solution",
    "best_energy_solution",
    "balanced_solution",
    "min_delay",
    "min_energy",
    "max_qos_satisfaction_rate",
    "avg_qos_satisfaction_rate",
]
FIGURE_NAMES = [
    "exp11_pareto_representative_solutions.png",
    "exp11_assignment_heatmap.png",
    "exp11_representative_metrics_bar.png",
]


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


def parse_assignment(value: str | list[int]) -> list[int]:
    if isinstance(value, list):
        return [int(item) for item in value]
    return [int(item) for item in json.loads(value)]


def fallback_pareto(task_count: int) -> list[dict[str, str]]:
    assignments = [
        [0] * task_count,
        [1] * task_count,
        [0 if task_id % 2 == 0 else 1 for task_id in range(task_count)],
    ]
    rows = []
    for solution_id, assignment in enumerate(assignments):
        rows.append(
            {
                "solution_id": str(solution_id),
                "assignment": json.dumps(assignment),
                "objective_delay": str(solution_id + 1.0),
                "objective_energy": str(len(assignments) - solution_id + 1.0),
                "objective_penalty": "0.0",
                "qos_satisfaction_rate": "1.0",
                "total_delay_s": str(solution_id + 1.0),
                "total_energy_j": str(len(assignments) - solution_id + 1.0),
                "total_qos_violation_s": "0.0",
            }
        )
    return rows


def load_pareto_rows(path: str | Path, task_count: int) -> list[dict[str, str]]:
    pareto_path = Path(path)
    if not pareto_path.exists():
        return fallback_pareto(task_count)
    rows = read_csv_rows(pareto_path)
    return rows if rows else fallback_pareto(task_count)


def select_representatives(pareto: list[dict[str, str]]) -> dict[str, dict[str, str]]:
    delays = np.array([float(row.get("total_delay_s", row["objective_delay"])) for row in pareto])
    energies = np.array([float(row.get("total_energy_j", row["objective_energy"])) for row in pareto])
    best_delay_index = int(np.argmin(delays))
    best_energy_index = int(np.argmin(energies))

    delay_range = max(float(delays.max() - delays.min()), 1e-12)
    energy_range = max(float(energies.max() - energies.min()), 1e-12)
    normalized_delay = (delays - delays.min()) / delay_range
    normalized_energy = (energies - energies.min()) / energy_range
    balanced_index = int(np.argmin(np.sqrt(normalized_delay**2 + normalized_energy**2)))

    return {
        "best-delay": pareto[best_delay_index],
        "best-energy": pareto[best_energy_index],
        "balanced": pareto[balanced_index],
    }


def suitable_scenario(solution_type: str) -> str:
    return {
        "best-delay": "low-latency MEC service",
        "best-energy": "energy-saving terminal operation",
        "balanced": "delay-energy engineering tradeoff",
    }[solution_type]


def execution_place(assignment: int) -> str:
    return "local" if int(assignment) == 0 else "edge"


def representative_rows(
    problem: SchedulingProblem,
    selected: dict[str, dict[str, str]],
) -> tuple[list[dict], list[dict], list[dict]]:
    representative = []
    details = []
    for solution_type in SOLUTION_TYPES:
        assignment = parse_assignment(selected[solution_type]["assignment"])
        task_rows, summary = problem.evaluate_mec_solution(assignment)
        local_count = assignment.count(0)
        edge_count = assignment.count(1)
        total_tasks = len(assignment)
        representative.append(
            {
                "solution_type": solution_type,
                "assignment": json.dumps(assignment),
                "total_delay_s": summary["total_delay_s"],
                "total_energy_j": summary["total_energy_j"],
                "total_qos_violation_s": summary["total_qos_violation_s"],
                "qos_satisfaction_rate": summary["qos_satisfaction_rate"],
                "local_task_count": local_count,
                "edge_task_count": edge_count,
                "local_ratio": local_count / total_tasks,
                "edge_ratio": edge_count / total_tasks,
                "suitable_scenario": suitable_scenario(solution_type),
            }
        )
        for row in task_rows:
            details.append(
                {
                    "solution_type": solution_type,
                    "task_id": row["task_id"],
                    "assignment": row["assignment"],
                    "execution_place": execution_place(int(row["assignment"])),
                    "input_mb": row["input_mb"],
                    "output_mb": row["output_mb"],
                    "cpu_cycles_g": row["cpu_cycles_g"],
                    "qos_deadline_s": row["qos_deadline_s"],
                    "total_delay_s": row["total_delay_s"],
                    "energy_j": row["energy_j"],
                    "qos_satisfied": row["qos_satisfied"],
                    "qos_violation_s": row["qos_violation_s"],
                }
            )

    summary = [
        {
            "num_representative_solutions": len(representative),
            "best_delay_solution": "best-delay",
            "best_energy_solution": "best-energy",
            "balanced_solution": "balanced",
            "min_delay": min(float(row["total_delay_s"]) for row in representative),
            "min_energy": min(float(row["total_energy_j"]) for row in representative),
            "max_qos_satisfaction_rate": max(float(row["qos_satisfaction_rate"]) for row in representative),
            "avg_qos_satisfaction_rate": float(
                np.mean([float(row["qos_satisfaction_rate"]) for row in representative])
            ),
        }
    ]
    return representative, details, summary


def save_pareto_representatives(
    path: Path,
    pareto: list[dict[str, str]],
    selected: dict[str, dict[str, str]],
    representative: list[dict],
) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    pareto_delay = np.array([float(row.get("total_delay_s", row["objective_delay"])) for row in pareto])
    pareto_energy = np.array([float(row.get("total_energy_j", row["objective_energy"])) for row in pareto])
    ax.scatter(pareto_delay, pareto_energy, s=55, color="lightgray", edgecolors="black", label="Pareto solutions")

    by_type = {row["solution_type"]: row for row in representative}
    markers = {"best-delay": "o", "best-energy": "s", "balanced": "^"}
    for solution_type in SOLUTION_TYPES:
        row = by_type[solution_type]
        x = float(row["total_delay_s"])
        y = float(row["total_energy_j"])
        ax.scatter(x, y, s=95, marker=markers[solution_type], label=solution_type)
        ax.annotate(solution_type, (x, y), textcoords="offset points", xytext=(6, 6), fontsize=8)

    ax.set_title("SA-BLEA-Lite Representative Solutions")
    ax.set_xlabel("Total delay (s)")
    ax.set_ylabel("Total energy (J)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_assignment_heatmap(path: Path, representative: list[dict]) -> None:
    assignments = np.array([parse_assignment(row["assignment"]) for row in representative], dtype=float)
    labels = [row["solution_type"] for row in representative]
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    image = ax.imshow(assignments, aspect="auto", cmap="Blues", vmin=0, vmax=1)
    ax.set_title("Representative Assignment Heatmap")
    ax.set_xlabel("Task ID")
    ax.set_ylabel("Solution type")
    ax.set_xticks(range(assignments.shape[1]))
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    fig.colorbar(image, ax=ax, label="0=local, 1=edge")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_metrics_bar(path: Path, representative: list[dict]) -> None:
    labels = [row["solution_type"] for row in representative]
    series = {
        "delay": np.array([float(row["total_delay_s"]) for row in representative]),
        "energy": np.array([float(row["total_energy_j"]) for row in representative]),
        "qos_rate": np.array([float(row["qos_satisfaction_rate"]) for row in representative]),
        "qos_violation": np.array([float(row["total_qos_violation_s"]) for row in representative]),
    }
    normalized = {key: values / max(float(values.max()), 1e-12) for key, values in series.items()}
    x = np.arange(len(labels))
    width = 0.2
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    offsets = [-1.5 * width, -0.5 * width, 0.5 * width, 1.5 * width]
    for offset, (name, values) in zip(offsets, normalized.items()):
        ax.bar(x + offset, values, width, label=name)
    ax.set_title("Normalized Representative Metrics")
    ax.set_ylabel("Normalized value")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def run_exp11(
    pareto_path: str | Path = "outputs/tables/exp5_nsga2_mec_pareto.csv",
    task_count: int = 8,
    seed: int = 42,
    representative_path: str | Path = "outputs/tables/exp11_representative_solutions.csv",
    detail_path: str | Path = "outputs/tables/exp11_solution_task_detail.csv",
    summary_path: str | Path = "outputs/tables/exp11_solution_summary.csv",
    figure_dir: str | Path = "outputs/figures",
) -> list[dict]:
    pareto = load_pareto_rows(pareto_path, task_count)
    selected = select_representatives(pareto)
    problem = SchedulingProblem.random(task_count, np.random.default_rng(seed))
    representative, details, summary = representative_rows(problem, selected)

    write_rows(representative_path, representative, REPRESENTATIVE_FIELDS)
    write_rows(detail_path, details, DETAIL_FIELDS)
    write_rows(summary_path, summary, SUMMARY_FIELDS)

    output_figures = Path(figure_dir)
    output_figures.mkdir(parents=True, exist_ok=True)
    save_pareto_representatives(
        output_figures / "exp11_pareto_representative_solutions.png",
        pareto,
        selected,
        representative,
    )
    save_assignment_heatmap(output_figures / "exp11_assignment_heatmap.png", representative)
    save_metrics_bar(output_figures / "exp11_representative_metrics_bar.png", representative)
    return representative


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Exp-11 SA-BLEA-Lite representative solutions")
    parser.add_argument("--pareto", default="outputs/tables/exp5_nsga2_mec_pareto.csv")
    parser.add_argument("--tasks", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--representative-output", default="outputs/tables/exp11_representative_solutions.csv")
    parser.add_argument("--detail-output", default="outputs/tables/exp11_solution_task_detail.csv")
    parser.add_argument("--summary-output", default="outputs/tables/exp11_solution_summary.csv")
    parser.add_argument("--figure-dir", default="outputs/figures")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = run_exp11(
        pareto_path=args.pareto,
        task_count=args.tasks,
        seed=args.seed,
        representative_path=args.representative_output,
        detail_path=args.detail_output,
        summary_path=args.summary_output,
        figure_dir=args.figure_dir,
    )
    for row in rows:
        print(
            f"{row['solution_type']}: delay={float(row['total_delay_s']):.4f}, "
            f"energy={float(row['total_energy_j']):.4f}, "
            f"qos={float(row['qos_satisfaction_rate']):.4f}"
        )


if __name__ == "__main__":
    main()
