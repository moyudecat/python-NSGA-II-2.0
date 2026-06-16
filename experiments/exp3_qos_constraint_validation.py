"""Exp-3: validate MEC QoS constraints using the physical model."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from src.problem import SchedulingProblem


DETAIL_FIELDS = [
    "sample_id",
    "task_id",
    "decision",
    "execution_location",
    "input_mb",
    "output_mb",
    "cpu_cycles_g",
    "qos_deadline_s",
    "local_cpu_ghz",
    "upload_time_s",
    "edge_compute_time_s",
    "local_compute_time_s",
    "total_delay_s",
    "energy_j",
    "qos_satisfied",
    "qos_violation_s",
    "qos_violation_ratio",
]
SUMMARY_FIELDS = [
    "total_tasks",
    "qos_satisfied_count",
    "qos_violation_count",
    "qos_satisfaction_rate",
    "avg_total_delay_s",
    "avg_qos_deadline_s",
    "avg_qos_violation_s",
    "max_qos_violation_s",
    "avg_energy_j",
]


def generate_rows(sample_count: int, task_count: int, seed: int) -> list[dict]:
    if sample_count < 1:
        raise ValueError("sample_count must be positive")
    if task_count < 2:
        raise ValueError("task_count must be at least 2")

    rng = np.random.default_rng(seed)
    rows = []
    for sample_id in range(sample_count):
        problem = SchedulingProblem.random(task_count, rng)
        xi = problem.sample_perturbation(rng)
        decisions = rng.integers(0, 3, problem.dimension)
        for task, decision in zip(problem.tasks, decisions):
            metrics = problem.evaluate_mec_task(task.task_id, int(decision), float(xi[task.task_id]))
            violation_s = max(0.0, metrics["total_delay_s"] - task.qos_deadline_s)
            violation_ratio = violation_s / max(task.qos_deadline_s, 1e-12)
            rows.append(
                {
                    "sample_id": sample_id,
                    "task_id": task.task_id,
                    "decision": int(decision),
                    "input_mb": task.input_mb,
                    "output_mb": task.output_mb,
                    "cpu_cycles_g": task.cpu_cycles_g,
                    "qos_deadline_s": task.qos_deadline_s,
                    "local_cpu_ghz": task.local_cpu_ghz,
                    **metrics,
                    "qos_violation_s": violation_s,
                    "qos_violation_ratio": violation_ratio,
                }
            )
    return rows


def summarize_rows(rows: list[dict]) -> dict[str, float | int]:
    total_tasks = len(rows)
    satisfied = sum(1 for row in rows if row["qos_satisfied"])
    violations = total_tasks - satisfied
    delays = np.array([row["total_delay_s"] for row in rows], dtype=float)
    deadlines = np.array([row["qos_deadline_s"] for row in rows], dtype=float)
    violation_values = np.array([row["qos_violation_s"] for row in rows], dtype=float)
    energies = np.array([row["energy_j"] for row in rows], dtype=float)
    return {
        "total_tasks": total_tasks,
        "qos_satisfied_count": satisfied,
        "qos_violation_count": violations,
        "qos_satisfaction_rate": satisfied / total_tasks if total_tasks else 0.0,
        "avg_total_delay_s": float(delays.mean()),
        "avg_qos_deadline_s": float(deadlines.mean()),
        "avg_qos_violation_s": float(violation_values.mean()),
        "max_qos_violation_s": float(violation_values.max()),
        "avg_energy_j": float(energies.mean()),
    }


def run_exp3(
    sample_count: int = 100,
    task_count: int = 8,
    seed: int = 42,
    detail_path: str | Path = "outputs/tables/exp3_qos_constraint_detail.csv",
    summary_path: str | Path = "outputs/tables/exp3_qos_constraint_summary.csv",
) -> dict[str, float | int]:
    rows = generate_rows(sample_count, task_count, seed)
    summary = summarize_rows(rows)

    detail_output = Path(detail_path)
    summary_output = Path(summary_path)
    detail_output.parent.mkdir(parents=True, exist_ok=True)
    summary_output.parent.mkdir(parents=True, exist_ok=True)

    with detail_output.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=DETAIL_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    with summary_output.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerow(summary)

    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Exp-3 MEC QoS constraint validation")
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--tasks", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--detail-output", default="outputs/tables/exp3_qos_constraint_detail.csv")
    parser.add_argument("--summary-output", default="outputs/tables/exp3_qos_constraint_summary.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = run_exp3(
        sample_count=args.samples,
        task_count=args.tasks,
        seed=args.seed,
        detail_path=args.detail_output,
        summary_path=args.summary_output,
    )
    print(f"Validated {summary['total_tasks']} MEC task QoS constraints")
    print(f"QoS satisfaction rate: {summary['qos_satisfaction_rate']:.6f}")
    print(f"Average QoS violation: {summary['avg_qos_violation_s']:.6f} s")
    print(f"Max QoS violation: {summary['max_qos_violation_s']:.6f} s")
    print(f"Detail: {args.detail_output}")
    print(f"Summary: {args.summary_output}")


if __name__ == "__main__":
    main()
