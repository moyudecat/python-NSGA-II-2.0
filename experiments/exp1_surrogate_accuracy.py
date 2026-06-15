"""Exp-1: evaluate global prediction accuracy of BaselineSurrogate."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from src.evaluator import BaselineSurrogate
from src.problem import SchedulingProblem


ERROR_FIELDS = [
    "sample_id",
    "task_count",
    "xi",
    "schedule",
    "physical_makespan",
    "surrogate_makespan",
    "makespan_absolute_error",
    "physical_energy",
    "surrogate_energy",
    "energy_absolute_error",
]
METRIC_FIELDS = ["objective", "mae", "rmse", "r2", "wmape"]


def calculate_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    errors = actual - predicted
    absolute_errors = np.abs(errors)
    squared_errors = errors**2
    total_variance = float(np.sum((actual - actual.mean()) ** 2))
    r2 = 1.0 - float(squared_errors.sum()) / total_variance if total_variance > 0 else 0.0
    denominator = float(np.abs(actual).sum())
    wmape = float(absolute_errors.sum()) / denominator if denominator > 0 else 0.0
    return {
        "mae": float(absolute_errors.mean()),
        "rmse": float(np.sqrt(squared_errors.mean())),
        "r2": r2,
        "wmape": wmape,
    }


def generate_samples(sample_count: int, task_count: int, seed: int) -> list[dict]:
    if sample_count < 1:
        raise ValueError("sample_count must be positive")
    if task_count < 2:
        raise ValueError("task_count must be at least 2")

    rng = np.random.default_rng(seed)
    rows = []
    for sample_id in range(sample_count):
        problem = SchedulingProblem.random(task_count, rng)
        xi = problem.sample_perturbation(rng)
        schedule = rng.permutation(problem.dimension).tolist()
        physical = problem.physical_evaluate(schedule, xi)
        surrogate = BaselineSurrogate(problem).predict(schedule, xi)
        rows.append(
            {
                "sample_id": sample_id,
                "task_count": task_count,
                "xi": json.dumps(xi.tolist()),
                "schedule": json.dumps(schedule),
                "physical_makespan": physical["makespan"],
                "surrogate_makespan": surrogate["makespan"],
                "makespan_absolute_error": abs(physical["makespan"] - surrogate["makespan"]),
                "physical_energy": physical["energy"],
                "surrogate_energy": surrogate["energy"],
                "energy_absolute_error": abs(physical["energy"] - surrogate["energy"]),
            }
        )
    return rows


def run_exp1(
    sample_count: int = 100,
    task_count: int = 8,
    seed: int = 42,
    errors_path: str | Path = "outputs/tables/exp1_prediction_errors.csv",
    metrics_path: str | Path = "outputs/tables/exp1_surrogate_metrics.csv",
) -> list[dict[str, float | str]]:
    rows = generate_samples(sample_count, task_count, seed)
    errors_output = Path(errors_path)
    metrics_output = Path(metrics_path)
    errors_output.parent.mkdir(parents=True, exist_ok=True)
    metrics_output.parent.mkdir(parents=True, exist_ok=True)

    with errors_output.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=ERROR_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    metrics = []
    for objective in ("makespan", "energy"):
        actual = np.array([row[f"physical_{objective}"] for row in rows], dtype=float)
        predicted = np.array([row[f"surrogate_{objective}"] for row in rows], dtype=float)
        metrics.append({"objective": objective, **calculate_metrics(actual, predicted)})

    with metrics_output.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=METRIC_FIELDS)
        writer.writeheader()
        writer.writerows(metrics)
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Exp-1 surrogate accuracy evaluation")
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--tasks", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--errors-output", default="outputs/tables/exp1_prediction_errors.csv")
    parser.add_argument("--metrics-output", default="outputs/tables/exp1_surrogate_metrics.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metrics = run_exp1(
        sample_count=args.samples,
        task_count=args.tasks,
        seed=args.seed,
        errors_path=args.errors_output,
        metrics_path=args.metrics_output,
    )
    print(f"Generated {args.samples} prediction samples")
    for row in metrics:
        print(
            f"{row['objective']}: MAE={row['mae']:.6f}, RMSE={row['rmse']:.6f}, "
            f"R2={row['r2']:.6f}, WMAPE={row['wmape']:.6f}"
        )
    print(f"Prediction errors: {args.errors_output}")
    print(f"Metric summary: {args.metrics_output}")


if __name__ == "__main__":
    main()
