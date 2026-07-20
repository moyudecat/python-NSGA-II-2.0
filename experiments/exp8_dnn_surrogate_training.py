"""Exp-8: train an sklearn MLP surrogate for MEC solution objectives."""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
from typing import Any

Path("outputs/.matplotlib").mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(Path("outputs/.matplotlib").resolve()))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from src.problem import SchedulingProblem


TARGETS = [
    "total_delay_s",
    "total_energy_j",
    "total_qos_violation_s",
    "qos_satisfaction_rate",
]
METRIC_FIELDS = ["target", "MAE", "RMSE", "R2", "WMAPE"]
TUNING_FIELDS = [
    "num_samples",
    "num_features",
    "train_size",
    "test_size",
    "model_type",
    "model_mode",
    "hidden_layer_sizes",
    "scaler_for_X",
    "scaler_for_y",
    "whether_log1p_penalty",
    "whether_clip_qos_rate",
]
FIGURE_NAMES = [
    "exp8_pred_vs_true_delay.png",
    "exp8_pred_vs_true_energy.png",
    "exp8_pred_vs_true_penalty.png",
    "exp8_prediction_error_cdf.png",
]
DERIVED_FIELDS = [
    "edge_task_count",
    "local_task_count",
    "edge_input_sum",
    "local_input_sum",
    "edge_cpu_cycles_sum",
    "local_cpu_cycles_sum",
    "edge_output_sum",
    "local_output_sum",
    "avg_qos_deadline",
    "min_qos_deadline",
    "estimated_local_delay_sum",
    "estimated_edge_delay_sum",
    "estimated_local_energy_sum",
    "estimated_edge_energy_sum",
]


def feature_fields(task_count: int) -> list[str]:
    fields = [f"assignment_{i}" for i in range(task_count)]
    task_fields = ["input_mb", "output_mb", "cpu_cycles_g", "qos_deadline_s", "local_cpu_ghz"]
    for i in range(task_count):
        fields.extend(f"task_{i}_{field}" for field in task_fields)
    fields.extend(DERIVED_FIELDS)
    return fields


def derived_features(problem: SchedulingProblem, assignment: list[int]) -> dict[str, float | int]:
    edge_tasks = [task for task, decision in zip(problem.tasks, assignment) if decision == 1]
    local_tasks = [task for task, decision in zip(problem.tasks, assignment) if decision == 0]
    all_deadlines = [task.qos_deadline_s for task in problem.tasks]
    local_metrics = [problem.evaluate_mec_task(task.task_id, 0) for task in problem.tasks]
    edge_metrics = [problem.evaluate_mec_task(task.task_id, 1) for task in problem.tasks]
    return {
        "edge_task_count": len(edge_tasks),
        "local_task_count": len(local_tasks),
        "edge_input_sum": sum(task.input_mb for task in edge_tasks),
        "local_input_sum": sum(task.input_mb for task in local_tasks),
        "edge_cpu_cycles_sum": sum(task.cpu_cycles_g for task in edge_tasks),
        "local_cpu_cycles_sum": sum(task.cpu_cycles_g for task in local_tasks),
        "edge_output_sum": sum(task.output_mb for task in edge_tasks),
        "local_output_sum": sum(task.output_mb for task in local_tasks),
        "avg_qos_deadline": float(np.mean(all_deadlines)),
        "min_qos_deadline": min(all_deadlines),
        "estimated_local_delay_sum": sum(metric["total_delay_s"] for metric in local_metrics),
        "estimated_edge_delay_sum": sum(metric["total_delay_s"] for metric in edge_metrics),
        "estimated_local_energy_sum": sum(metric["energy_j"] for metric in local_metrics),
        "estimated_edge_energy_sum": sum(metric["energy_j"] for metric in edge_metrics),
    }


def generate_dataset(sample_count: int, task_count: int, seed: int) -> tuple[list[dict], list[str]]:
    if sample_count < 10:
        raise ValueError("sample_count must be at least 10")
    if task_count < 2:
        raise ValueError("task_count must be at least 2")

    rng = np.random.default_rng(seed)
    fields = ["sample_id", *feature_fields(task_count), *TARGETS]
    rows = []
    for sample_id in range(sample_count):
        problem = SchedulingProblem.random(task_count, rng)
        assignment = rng.integers(0, 2, problem.dimension).tolist()
        _, summary = problem.evaluate_mec_solution(assignment)

        row = {"sample_id": sample_id}
        for i, value in enumerate(assignment):
            row[f"assignment_{i}"] = value
        for task in problem.tasks:
            prefix = f"task_{task.task_id}"
            row[f"{prefix}_input_mb"] = task.input_mb
            row[f"{prefix}_output_mb"] = task.output_mb
            row[f"{prefix}_cpu_cycles_g"] = task.cpu_cycles_g
            row[f"{prefix}_qos_deadline_s"] = task.qos_deadline_s
            row[f"{prefix}_local_cpu_ghz"] = task.local_cpu_ghz
        row.update(derived_features(problem, assignment))
        for target in TARGETS:
            row[target] = summary[target]
        rows.append(row)
    return rows, fields


def write_rows(path: str | Path, rows: list[dict], fields: list[str]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def metrics_for_target(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    errors = actual - predicted
    absolute_errors = np.abs(errors)
    squared_errors = errors**2
    variance = float(np.sum((actual - actual.mean()) ** 2))
    denominator = float(np.abs(actual).sum())
    return {
        "MAE": float(absolute_errors.mean()),
        "RMSE": float(np.sqrt(squared_errors.mean())),
        "R2": 1.0 - float(squared_errors.sum()) / variance if variance > 0 else 0.0,
        "WMAPE": float(absolute_errors.sum()) / denominator if denominator > 0 else 0.0,
    }


def train_and_predict(
    rows: list[dict],
    task_count: int,
    seed: int,
    hidden_layer_sizes: tuple[int, ...] = (256, 128, 64),
    max_iter: int = 2500,
) -> tuple[list[dict], list[dict], dict[str, Any]]:
    x_fields = feature_fields(task_count)
    x = np.array([[float(row[field]) for field in x_fields] for row in rows], dtype=float)
    y = np.array([[float(row[target]) for target in TARGETS] for row in rows], dtype=float)
    indices = np.arange(len(rows))
    x_train, x_test, y_train, y_test, _, test_indices = train_test_split(
        x,
        y,
        indices,
        test_size=0.25,
        random_state=seed,
    )

    x_scaler = StandardScaler()
    y_scaler = StandardScaler()
    x_train_scaled = x_scaler.fit_transform(x_train)
    x_test_scaled = x_scaler.transform(x_test)
    predictions = np.zeros_like(y_test)
    for target_id, target in enumerate(TARGETS):
        y_train_target = y_train[:, target_id].reshape(-1, 1)
        if target == "total_qos_violation_s":
            y_train_target = np.log1p(y_train_target)
        y_scaler = StandardScaler()
        y_train_scaled = y_scaler.fit_transform(y_train_target).ravel()
        model = MLPRegressor(
            hidden_layer_sizes=hidden_layer_sizes,
            activation="relu",
            solver="adam",
            max_iter=max_iter,
            early_stopping=True,
            validation_fraction=0.15,
            random_state=seed + target_id,
        )
        model.fit(x_train_scaled, y_train_scaled)
        predicted_scaled = model.predict(x_test_scaled).reshape(-1, 1)
        predicted = y_scaler.inverse_transform(predicted_scaled).ravel()
        if target == "total_qos_violation_s":
            predicted = np.maximum(0.0, np.expm1(predicted))
        elif target == "qos_satisfaction_rate":
            predicted = np.clip(predicted, 0.0, 1.0)
        predictions[:, target_id] = predicted

    error_rows = []
    for row_id, sample_id in enumerate(test_indices):
        output = {"sample_id": int(sample_id)}
        for target_id, target in enumerate(TARGETS):
            actual = float(y_test[row_id, target_id])
            predicted = float(predictions[row_id, target_id])
            output[f"true_{target}"] = actual
            output[f"pred_{target}"] = predicted
            output[f"abs_error_{target}"] = abs(actual - predicted)
        error_rows.append(output)

    metric_rows = []
    for target_id, target in enumerate(TARGETS):
        metric_rows.append(
            {
                "target": target,
                **metrics_for_target(y_test[:, target_id], predictions[:, target_id]),
            }
        )
    tuning_summary = {
        "num_samples": len(rows),
        "num_features": len(x_fields),
        "train_size": len(x_train),
        "test_size": len(x_test),
        "model_type": "sklearn.neural_network.MLPRegressor",
        "model_mode": "single_target_mlp",
        "hidden_layer_sizes": str(hidden_layer_sizes),
        "scaler_for_X": "StandardScaler",
        "scaler_for_y": "StandardScaler",
        "whether_log1p_penalty": True,
        "whether_clip_qos_rate": True,
    }
    return error_rows, metric_rows, tuning_summary


def save_pred_vs_true(path: Path, error_rows: list[dict], target: str, title: str) -> None:
    actual = np.array([row[f"true_{target}"] for row in error_rows], dtype=float)
    predicted = np.array([row[f"pred_{target}"] for row in error_rows], dtype=float)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(actual, predicted, alpha=0.75, edgecolors="black")
    low = min(actual.min(), predicted.min())
    high = max(actual.max(), predicted.max())
    ax.plot([low, high], [low, high], "r--", linewidth=1.2)
    ax.set_title(title)
    ax.set_xlabel("True")
    ax.set_ylabel("Predicted")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_error_cdf(path: Path, error_rows: list[dict]) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    for target in TARGETS:
        errors = np.sort(np.array([row[f"abs_error_{target}"] for row in error_rows], dtype=float))
        cdf = np.arange(1, len(errors) + 1) / len(errors)
        ax.plot(errors, cdf, label=target)
    ax.set_title("Prediction Error CDF")
    ax.set_xlabel("Absolute error")
    ax.set_ylabel("CDF")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_figures(figure_dir: str | Path, error_rows: list[dict]) -> None:
    output = Path(figure_dir)
    output.mkdir(parents=True, exist_ok=True)
    save_pred_vs_true(
        output / "exp8_pred_vs_true_delay.png",
        error_rows,
        "total_delay_s",
        "Delay: Predicted vs True",
    )
    save_pred_vs_true(
        output / "exp8_pred_vs_true_energy.png",
        error_rows,
        "total_energy_j",
        "Energy: Predicted vs True",
    )
    save_pred_vs_true(
        output / "exp8_pred_vs_true_penalty.png",
        error_rows,
        "total_qos_violation_s",
        "QoS Penalty: Predicted vs True",
    )
    save_error_cdf(output / "exp8_prediction_error_cdf.png", error_rows)


def run_exp8(
    sample_count: int = 8000,
    task_count: int = 8,
    seed: int = 42,
    dataset_path: str | Path = "outputs/tables/exp8_dnn_training_dataset.csv",
    prediction_errors_path: str | Path = "outputs/tables/exp8_dnn_prediction_errors.csv",
    metrics_path: str | Path = "outputs/tables/exp8_dnn_metrics.csv",
    main_metrics_path: str | Path = "outputs/tables/exp8_dnn_main_metrics.csv",
    tuning_summary_path: str | Path = "outputs/tables/exp8_dnn_tuning_summary.csv",
    figure_dir: str | Path = "outputs/figures",
    hidden_layer_sizes: tuple[int, ...] = (256, 128, 64),
    max_iter: int = 2500,
) -> list[dict]:
    rows, fields = generate_dataset(sample_count, task_count, seed)
    write_rows(dataset_path, rows, fields)
    error_rows, metric_rows, tuning_summary = train_and_predict(
        rows,
        task_count,
        seed,
        hidden_layer_sizes=hidden_layer_sizes,
        max_iter=max_iter,
    )
    error_fields = ["sample_id"]
    for target in TARGETS:
        error_fields.extend([f"true_{target}", f"pred_{target}", f"abs_error_{target}"])
    write_rows(prediction_errors_path, error_rows, error_fields)
    write_rows(metrics_path, metric_rows, METRIC_FIELDS)
    main_metrics = [row for row in metric_rows if row["target"] in {"total_delay_s", "total_energy_j"}]
    write_rows(main_metrics_path, main_metrics, METRIC_FIELDS)
    write_rows(tuning_summary_path, [tuning_summary], TUNING_FIELDS)
    save_figures(figure_dir, error_rows)
    return metric_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Exp-8 DNN surrogate training with sklearn MLP")
    parser.add_argument("--samples", type=int, default=8000)
    parser.add_argument("--tasks", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dataset-output", default="outputs/tables/exp8_dnn_training_dataset.csv")
    parser.add_argument("--errors-output", default="outputs/tables/exp8_dnn_prediction_errors.csv")
    parser.add_argument("--metrics-output", default="outputs/tables/exp8_dnn_metrics.csv")
    parser.add_argument("--main-metrics-output", default="outputs/tables/exp8_dnn_main_metrics.csv")
    parser.add_argument("--tuning-summary-output", default="outputs/tables/exp8_dnn_tuning_summary.csv")
    parser.add_argument("--figure-dir", default="outputs/figures")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metrics = run_exp8(
        sample_count=args.samples,
        task_count=args.tasks,
        seed=args.seed,
        dataset_path=args.dataset_output,
        prediction_errors_path=args.errors_output,
        metrics_path=args.metrics_output,
        main_metrics_path=args.main_metrics_output,
        tuning_summary_path=args.tuning_summary_output,
        figure_dir=args.figure_dir,
    )
    print(f"Trained sklearn MLP surrogate on {args.samples} generated MEC solutions")
    for row in metrics:
        print(
            f"{row['target']}: MAE={row['MAE']:.6f}, RMSE={row['RMSE']:.6f}, "
            f"R2={row['R2']:.6f}, WMAPE={row['WMAPE']:.6f}"
        )


if __name__ == "__main__":
    main()
