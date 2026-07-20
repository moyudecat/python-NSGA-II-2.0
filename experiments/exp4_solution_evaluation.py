"""Exp-4: solution-level evaluation for binary MEC assignments."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from src.problem import SchedulingProblem


DETAIL_FIELDS = [
    "solution_id",
    "task_id",
    "assignment",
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
    "solution_id",
    "total_tasks",
    "total_delay_s",
    "avg_delay_s",
    "total_energy_j",
    "avg_energy_j",
    "qos_satisfied_count",
    "qos_violation_count",
    "qos_satisfaction_rate",
    "total_qos_violation_s",
    "max_qos_violation_s",
    "objective_delay",
    "objective_energy",
    "objective_penalty",
]


def generate_solution_rows(solution_count: int, task_count: int, seed: int) -> tuple[list[dict], list[dict]]:
    if solution_count < 1:
        raise ValueError("solution_count must be positive")
    if task_count < 2:
        raise ValueError("task_count must be at least 2")

    rng = np.random.default_rng(seed)
    problem = SchedulingProblem.random(task_count, rng)
    detail_rows = []
    summary_rows = []
    for solution_id in range(solution_count):
        assignment = rng.integers(0, 2, problem.dimension).tolist()
        xi = problem.sample_perturbation(rng)
        task_rows, summary = problem.evaluate_mec_solution(assignment, xi)
        for row in task_rows:
            detail_rows.append({"solution_id": solution_id, **row})
        summary_rows.append({"solution_id": solution_id, **summary})
    return detail_rows, summary_rows


def run_exp4(
    solution_count: int = 30,
    task_count: int = 8,
    seed: int = 42,
    detail_path: str | Path = "outputs/tables/exp4_solution_evaluation_detail.csv",
    summary_path: str | Path = "outputs/tables/exp4_solution_evaluation_summary.csv",
) -> list[dict]:
    detail_rows, summary_rows = generate_solution_rows(solution_count, task_count, seed)

    detail_output = Path(detail_path)
    summary_output = Path(summary_path)
    detail_output.parent.mkdir(parents=True, exist_ok=True)
    summary_output.parent.mkdir(parents=True, exist_ok=True)

    with detail_output.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=DETAIL_FIELDS)
        writer.writeheader()
        writer.writerows(detail_rows)

    with summary_output.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(summary_rows)

    return summary_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Exp-4 MEC solution-level evaluation")
    parser.add_argument("--solutions", type=int, default=30)
    parser.add_argument("--tasks", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--detail-output", default="outputs/tables/exp4_solution_evaluation_detail.csv")
    parser.add_argument("--summary-output", default="outputs/tables/exp4_solution_evaluation_summary.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summaries = run_exp4(
        solution_count=args.solutions,
        task_count=args.tasks,
        seed=args.seed,
        detail_path=args.detail_output,
        summary_path=args.summary_output,
    )
    best_delay = min(summaries, key=lambda row: row["objective_delay"])
    best_energy = min(summaries, key=lambda row: row["objective_energy"])
    print(f"Evaluated {len(summaries)} MEC assignment solutions")
    print(f"Best delay solution: {best_delay['solution_id']}")
    print(f"Best energy solution: {best_energy['solution_id']}")
    print(f"Detail: {args.detail_output}")
    print(f"Summary: {args.summary_output}")


if __name__ == "__main__":
    main()
