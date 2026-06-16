"""Exp-2: physical evaluation for generated MEC tasks."""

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
    "service_size_mb",
    "qos_deadline_s",
    "local_cpu_ghz",
    "upload_time_s",
    "edge_compute_time_s",
    "local_compute_time_s",
    "total_delay_s",
    "energy_j",
    "qos_satisfied",
]
SUMMARY_FIELDS = [
    "sample_count",
    "task_count",
    "row_count",
    "avg_total_delay_s",
    "avg_energy_j",
    "qos_satisfaction_rate",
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
            rows.append(
                {
                    "sample_id": sample_id,
                    "task_id": task.task_id,
                    "decision": int(decision),
                    "input_mb": task.input_mb,
                    "output_mb": task.output_mb,
                    "cpu_cycles_g": task.cpu_cycles_g,
                    "service_size_mb": task.service_size_mb,
                    "qos_deadline_s": task.qos_deadline_s,
                    "local_cpu_ghz": task.local_cpu_ghz,
                    **metrics,
                }
            )
    return rows


def summarize_rows(rows: list[dict], sample_count: int, task_count: int) -> dict[str, float | int]:
    delays = np.array([row["total_delay_s"] for row in rows], dtype=float)
    energies = np.array([row["energy_j"] for row in rows], dtype=float)
    qos_values = np.array([1.0 if row["qos_satisfied"] else 0.0 for row in rows], dtype=float)
    return {
        "sample_count": sample_count,
        "task_count": task_count,
        "row_count": len(rows),
        "avg_total_delay_s": float(delays.mean()),
        "avg_energy_j": float(energies.mean()),
        "qos_satisfaction_rate": float(qos_values.mean()),
    }


def run_exp2(
    sample_count: int = 100,
    task_count: int = 8,
    seed: int = 42,
    details_path: str | Path = "outputs/tables/exp2_mec_physical_evaluation.csv",
    summary_path: str | Path = "outputs/tables/exp2_mec_summary.csv",
) -> dict[str, float | int]:
    rows = generate_rows(sample_count, task_count, seed)
    summary = summarize_rows(rows, sample_count, task_count)

    details_output = Path(details_path)
    summary_output = Path(summary_path)
    details_output.parent.mkdir(parents=True, exist_ok=True)
    summary_output.parent.mkdir(parents=True, exist_ok=True)

    with details_output.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=DETAIL_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    with summary_output.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerow(summary)

    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Exp-2 MEC physical evaluation")
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--tasks", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--details-output", default="outputs/tables/exp2_mec_physical_evaluation.csv")
    parser.add_argument("--summary-output", default="outputs/tables/exp2_mec_summary.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = run_exp2(
        sample_count=args.samples,
        task_count=args.tasks,
        seed=args.seed,
        details_path=args.details_output,
        summary_path=args.summary_output,
    )
    print(f"Generated {summary['row_count']} MEC physical evaluation rows")
    print(f"Average delay: {summary['avg_total_delay_s']:.6f} s")
    print(f"Average energy: {summary['avg_energy_j']:.6f} J")
    print(f"QoS satisfaction rate: {summary['qos_satisfaction_rate']:.6f}")
    print(f"Details: {args.details_output}")
    print(f"Summary: {args.summary_output}")


if __name__ == "__main__":
    main()
