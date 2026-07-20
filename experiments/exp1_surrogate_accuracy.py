"""Exp-1: trained surrogate global prediction accuracy for MEC tasks."""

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

from src.evaluator import MLPSurrogate
from src.problem import SchedulingProblem


ERROR_FIELDS = [
    "sample_id",
    "offloading",
    "xi",
    "physical_total_delay",
    "surrogate_total_delay",
    "total_delay_absolute_error",
    "physical_total_energy",
    "surrogate_total_energy",
    "total_energy_absolute_error",
]
METRIC_FIELDS = ["target", "MAE", "RMSE", "R2", "WMAPE"]
PERCENTILE_FIELDS = ["target", "P50", "P75", "P90", "P95", "max"]
FIGURE_NAMES = ["exp1_delay_error_cdf.png", "exp1_energy_error_cdf.png"]


def calculate_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    errors = actual - predicted
    absolute_errors = np.abs(errors)
    squared_errors = errors**2
    total_variance = float(np.sum((actual - actual.mean()) ** 2))
    r2 = 1.0 - float(squared_errors.sum()) / total_variance if total_variance > 0 else 0.0
    denominator = float(np.abs(actual).sum())
    wmape = float(absolute_errors.sum()) / denominator if denominator > 0 else 0.0
    return {
        "MAE": float(absolute_errors.mean()),
        "RMSE": float(np.sqrt(squared_errors.mean())),
        "R2": r2,
        "WMAPE": wmape,
    }


def generate_dataset(
    problem: SchedulingProblem,
    sample_count: int,
    rng: np.random.Generator,
) -> tuple[list[list[int]], list[np.ndarray], np.ndarray]:
    offloadings = []
    perturbations = []
    targets = []
    for _ in range(sample_count):
        offloading = rng.integers(0, 3, problem.dimension).tolist()
        xi = problem.sample_perturbation(rng)
        physical = problem.mec_physical_evaluate(offloading, xi)
        offloadings.append(offloading)
        perturbations.append(xi)
        targets.append([physical["total_delay"], physical["total_energy"]])
    return offloadings, perturbations, np.array(targets, dtype=float)


def save_cdf(path: str | Path, errors: np.ndarray, title: str, xlabel: str) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    sorted_errors = np.sort(np.asarray(errors, dtype=float))
    cdf = np.arange(1, len(sorted_errors) + 1) / max(len(sorted_errors), 1)
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.plot(sorted_errors, cdf, linewidth=2)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("CDF")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def write_rows(path: str | Path, rows: list[dict], fields: list[str]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_rows(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def generate_error_percentiles(
    errors_path: str | Path = "outputs/tables/exp1_prediction_errors.csv",
    output_path: str | Path = "outputs/tables/exp1_error_percentiles.csv",
) -> list[dict[str, float | str]]:
    rows = read_rows(errors_path)
    if not rows:
        raise ValueError("prediction error CSV is empty")

    percentile_rows = []
    for target, field in (
        ("total_delay", "total_delay_absolute_error"),
        ("total_energy", "total_energy_absolute_error"),
    ):
        values = np.array([float(row[field]) for row in rows], dtype=float)
        percentile_rows.append(
            {
                "target": target,
                "P50": float(np.percentile(values, 50)),
                "P75": float(np.percentile(values, 75)),
                "P90": float(np.percentile(values, 90)),
                "P95": float(np.percentile(values, 95)),
                "max": float(values.max()),
            }
        )
    write_rows(output_path, percentile_rows, PERCENTILE_FIELDS)
    return percentile_rows


def run_exp1(
    train_samples: int = 1000,
    test_samples: int = 300,
    task_count: int = 8,
    seed: int = 42,
    errors_path: str | Path = "outputs/tables/exp1_prediction_errors.csv",
    metrics_path: str | Path = "outputs/tables/exp1_surrogate_metrics.csv",
    percentiles_path: str | Path = "outputs/tables/exp1_error_percentiles.csv",
    figure_dir: str | Path = "outputs/figures",
    mlp_max_iter: int = 300,
) -> list[dict[str, float | str]]:
    if train_samples < 1 or test_samples < 1:
        raise ValueError("train_samples and test_samples must be positive")
    if task_count < 2:
        raise ValueError("task_count must be at least 2")

    rng = np.random.default_rng(seed)
    problem = SchedulingProblem.random(task_count, rng)
    train_offloadings, train_xi, train_targets = generate_dataset(problem, train_samples, rng)
    test_offloadings, test_xi, test_targets = generate_dataset(problem, test_samples, rng)

    surrogate = MLPSurrogate(problem, max_iter=mlp_max_iter, random_state=seed)
    surrogate.fit(train_offloadings, train_xi, train_targets)

    error_rows = []
    predictions = []
    for sample_id, (offloading, xi, physical) in enumerate(zip(test_offloadings, test_xi, test_targets)):
        predicted = surrogate.predict(offloading, xi)
        prediction = np.array([predicted["total_delay"], predicted["total_energy"]], dtype=float)
        predictions.append(prediction)
        error_rows.append(
            {
                "sample_id": sample_id,
                "offloading": json.dumps(offloading),
                "xi": json.dumps(xi.tolist()),
                "physical_total_delay": float(physical[0]),
                "surrogate_total_delay": float(prediction[0]),
                "total_delay_absolute_error": abs(float(physical[0]) - float(prediction[0])),
                "physical_total_energy": float(physical[1]),
                "surrogate_total_energy": float(prediction[1]),
                "total_energy_absolute_error": abs(float(physical[1]) - float(prediction[1])),
            }
        )
    prediction_array = np.array(predictions, dtype=float)

    metrics = []
    for index, target in enumerate(("total_delay", "total_energy")):
        metrics.append(
            {
                "target": target,
                **calculate_metrics(test_targets[:, index], prediction_array[:, index]),
            }
        )

    write_rows(errors_path, error_rows, ERROR_FIELDS)
    write_rows(metrics_path, metrics, METRIC_FIELDS)
    generate_error_percentiles(errors_path, percentiles_path)

    figure_output = Path(figure_dir)
    save_cdf(
        figure_output / "exp1_delay_error_cdf.png",
        np.abs(test_targets[:, 0] - prediction_array[:, 0]),
        "Exp-1 Total Delay Absolute Error CDF",
        "Absolute error of total_delay",
    )
    save_cdf(
        figure_output / "exp1_energy_error_cdf.png",
        np.abs(test_targets[:, 1] - prediction_array[:, 1]),
        "Exp-1 Total Energy Absolute Error CDF",
        "Absolute error of total_energy",
    )
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Exp-1 trained MEC surrogate accuracy evaluation")
    parser.add_argument("--train-samples", type=int, default=1000)
    parser.add_argument("--test-samples", type=int, default=300)
    parser.add_argument("--tasks", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mlp-max-iter", type=int, default=300)
    parser.add_argument("--errors-output", default="outputs/tables/exp1_prediction_errors.csv")
    parser.add_argument("--metrics-output", default="outputs/tables/exp1_surrogate_metrics.csv")
    parser.add_argument("--percentiles-output", default="outputs/tables/exp1_error_percentiles.csv")
    parser.add_argument("--figure-dir", default="outputs/figures")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metrics = run_exp1(
        train_samples=args.train_samples,
        test_samples=args.test_samples,
        task_count=args.tasks,
        seed=args.seed,
        errors_path=args.errors_output,
        metrics_path=args.metrics_output,
        percentiles_path=args.percentiles_output,
        figure_dir=args.figure_dir,
        mlp_max_iter=args.mlp_max_iter,
    )
    print(f"Generated train={args.train_samples}, test={args.test_samples} MEC surrogate samples")
    for row in metrics:
        print(
            f"{row['target']}: MAE={row['MAE']:.6f}, RMSE={row['RMSE']:.6f}, "
            f"R2={row['R2']:.6f}, WMAPE={row['WMAPE']:.6f}"
        )
    print(f"Prediction errors: {args.errors_output}")
    print(f"Metric summary: {args.metrics_output}")
    print(f"Error percentiles: {args.percentiles_output}")


if __name__ == "__main__":
    main()
