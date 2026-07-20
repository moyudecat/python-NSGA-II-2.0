"""Exp-9: compare Random, LHS, and BELHS sampling for DNN surrogate training."""

from __future__ import annotations

import argparse
import csv
import os
from dataclasses import replace
from pathlib import Path

Path("outputs/.matplotlib").mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(Path("outputs/.matplotlib").resolve()))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from experiments.exp8_dnn_surrogate_training import (
    METRIC_FIELDS,
    TARGETS,
    feature_fields,
    metrics_for_target,
    write_rows,
)
from src.problem import SchedulingProblem


SAMPLING_METHODS = ["Random", "LHS", "BELHS"]
REGIONS = ["global", "boundary"]
FIGURE_NAMES = [
    "exp9_global_wmape_comparison.png",
    "exp9_boundary_wmape_comparison.png",
    "exp9_boundary_error_cdf.png",
]
METRIC_OUTPUT_FIELDS = ["sampling_method", "test_region", *METRIC_FIELDS]
BY_SEED_FIELDS = ["seed", *METRIC_OUTPUT_FIELDS]
SUMMARY_FIELDS = [
    "sampling_method",
    "test_region",
    "target",
    "WMAPE_mean",
    "WMAPE_std",
    "MAE_mean",
    "RMSE_mean",
    "R2_mean",
]


def lhs_sample(sample_count: int, dimension: int, rng: np.random.Generator) -> np.ndarray:
    cut_points = np.linspace(0.0, 1.0, sample_count + 1)
    result = np.zeros((sample_count, dimension))
    for dim in range(dimension):
        values = cut_points[:-1] + rng.random(sample_count) / sample_count
        rng.shuffle(values)
        result[:, dim] = values
    return result * 2.0 - 1.0


def random_sample(sample_count: int, dimension: int, rng: np.random.Generator) -> np.ndarray:
    return rng.uniform(-1.0, 1.0, size=(sample_count, dimension))


def belhs_sample(sample_count: int, dimension: int, rng: np.random.Generator) -> np.ndarray:
    boundary_count = max(1, int(sample_count * 0.5))
    interior_count = sample_count - boundary_count
    interior = lhs_sample(interior_count, dimension, rng) if interior_count else np.empty((0, dimension))
    boundary = lhs_sample(boundary_count, dimension, rng)
    for row in boundary:
        dim = int(rng.integers(0, dimension))
        row[dim] = rng.uniform(0.8, 1.0) * (1 if rng.random() < 0.5 else -1)
    return np.vstack([interior, boundary])


def sample_xi(method: str, sample_count: int, dimension: int, rng: np.random.Generator) -> np.ndarray:
    if method == "Random":
        return random_sample(sample_count, dimension, rng)
    if method == "LHS":
        return lhs_sample(sample_count, dimension, rng)
    if method == "BELHS":
        return belhs_sample(sample_count, dimension, rng)
    raise ValueError(f"Unknown sampling method: {method}")


def perturb_problem(base_problem: SchedulingProblem, xi: np.ndarray) -> SchedulingProblem:
    tasks = []
    for index, task in enumerate(base_problem.tasks):
        offset = index * 5
        input_factor = 1.0 + 0.35 * xi[offset]
        output_factor = 1.0 + 0.35 * xi[offset + 1]
        cpu_factor = 1.0 + 0.35 * xi[offset + 2]
        cpu_speed_factor = 1.0 + 0.25 * xi[offset + 3]
        deadline_factor = 1.0 + 0.30 * xi[offset + 4]
        input_mb = max(0.01, task.input_mb * input_factor)
        output_mb = max(0.01, task.output_mb * output_factor)
        cpu_cycles_g = max(0.01, task.cpu_cycles_g * cpu_factor)
        local_cpu_ghz = max(0.1, task.local_cpu_ghz * cpu_speed_factor)
        qos_deadline_s = max(0.01, task.qos_deadline_s * deadline_factor)
        tasks.append(
            replace(
                task,
                input_mb=float(input_mb),
                output_mb=float(output_mb),
                cpu_cycles_g=float(cpu_cycles_g),
                local_cpu_ghz=float(local_cpu_ghz),
                qos_deadline_s=float(qos_deadline_s),
                duration=float(cpu_cycles_g / local_cpu_ghz),
                due_date=float(qos_deadline_s),
            )
        )
    return SchedulingProblem(tasks, base_problem.perturbation_bound)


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


def rows_from_xi(
    base_problem: SchedulingProblem,
    xi_values: np.ndarray,
    rng: np.random.Generator,
) -> list[dict]:
    rows = []
    for sample_id, xi in enumerate(xi_values):
        problem = perturb_problem(base_problem, xi)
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
    return rows


def boundary_xi(sample_count: int, dimension: int, rng: np.random.Generator) -> np.ndarray:
    rows = []
    while len(rows) < sample_count:
        candidates = random_sample(sample_count * 2, dimension, rng)
        rows.extend(candidate for candidate in candidates if np.max(np.abs(candidate)) > 0.8)
    return np.array(rows[:sample_count])


def train_single_target_models(
    train_rows: list[dict],
    test_rows: list[dict],
    task_count: int,
    seed: int,
    hidden_layer_sizes: tuple[int, ...],
    max_iter: int,
) -> tuple[list[dict], list[dict]]:
    x_fields = feature_fields(task_count)
    x_train = np.array([[float(row[field]) for field in x_fields] for row in train_rows], dtype=float)
    x_test = np.array([[float(row[field]) for field in x_fields] for row in test_rows], dtype=float)
    y_train = np.array([[float(row[target]) for target in TARGETS] for row in train_rows], dtype=float)
    y_test = np.array([[float(row[target]) for target in TARGETS] for row in test_rows], dtype=float)
    x_scaler = StandardScaler()
    x_train_scaled = x_scaler.fit_transform(x_train)
    x_test_scaled = x_scaler.transform(x_test)
    predictions = np.zeros_like(y_test)

    for target_id, target in enumerate(TARGETS):
        target_train = y_train[:, target_id].reshape(-1, 1)
        if target == "total_qos_violation_s":
            target_train = np.log1p(target_train)
        y_scaler = StandardScaler()
        target_train_scaled = y_scaler.fit_transform(target_train).ravel()
        model = MLPRegressor(
            hidden_layer_sizes=hidden_layer_sizes,
            activation="relu",
            solver="adam",
            max_iter=max_iter,
            early_stopping=True,
            validation_fraction=0.15,
            random_state=seed + target_id,
        )
        model.fit(x_train_scaled, target_train_scaled)
        predicted = y_scaler.inverse_transform(model.predict(x_test_scaled).reshape(-1, 1)).ravel()
        if target == "total_qos_violation_s":
            predicted = np.maximum(0.0, np.expm1(predicted))
        elif target == "qos_satisfaction_rate":
            predicted = np.clip(predicted, 0.0, 1.0)
        predictions[:, target_id] = predicted

    error_rows = []
    for row_id, row in enumerate(test_rows):
        output = {"sample_id": row["sample_id"]}
        for target_id, target in enumerate(TARGETS):
            actual = float(y_test[row_id, target_id])
            predicted = float(predictions[row_id, target_id])
            output[f"true_{target}"] = actual
            output[f"pred_{target}"] = predicted
            output[f"abs_error_{target}"] = abs(actual - predicted)
        error_rows.append(output)

    metric_rows = []
    for target_id, target in enumerate(TARGETS):
        metric_rows.append({"target": target, **metrics_for_target(y_test[:, target_id], predictions[:, target_id])})
    return error_rows, metric_rows


def save_wmape_plot(path: Path, metric_rows: list[dict], region: str) -> None:
    rows = [
        row
        for row in metric_rows
        if row["test_region"] == region and row["target"] in {"total_delay_s", "total_energy_j"}
    ]
    targets = ["total_delay_s", "total_energy_j"]
    x = np.arange(len(targets))
    width = 0.25
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for i, method in enumerate(SAMPLING_METHODS):
        values = [
            next(float(row["WMAPE"]) for row in rows if row["sampling_method"] == method and row["target"] == target)
            for target in targets
        ]
        ax.bar(x + (i - 1) * width, values, width, label=method)
    ax.set_title(f"{region.title()} Test WMAPE")
    ax.set_ylabel("WMAPE")
    ax.set_xticks(x)
    ax.set_xticklabels(["delay", "energy"])
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_boundary_error_cdf(path: Path, boundary_error_rows: list[dict]) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    for method in SAMPLING_METHODS:
        method_rows = [row for row in boundary_error_rows if row["sampling_method"] == method]
        errors = np.sort(np.array([float(row["abs_error_total_delay_s"]) for row in method_rows], dtype=float))
        cdf = np.arange(1, len(errors) + 1) / len(errors)
        ax.plot(errors, cdf, label=method)
    ax.set_title("Boundary Delay Error CDF")
    ax.set_xlabel("Absolute error")
    ax.set_ylabel("CDF")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def evaluate_sampling_methods(
    train_samples: int,
    test_samples: int,
    task_count: int,
    seed: int,
    hidden_layer_sizes: tuple[int, ...],
    max_iter: int,
) -> tuple[list[dict], list[dict], list[dict]]:
    rng = np.random.default_rng(seed)
    base_problem = SchedulingProblem.random(task_count, rng)
    dimension = task_count * 5
    global_xi = random_sample(test_samples, dimension, np.random.default_rng(seed + 100))
    boundary_values = boundary_xi(test_samples, dimension, np.random.default_rng(seed + 200))
    global_rows = rows_from_xi(base_problem, global_xi, np.random.default_rng(seed + 300))
    boundary_rows = rows_from_xi(base_problem, boundary_values, np.random.default_rng(seed + 400))

    metric_rows = []
    global_error_rows = []
    boundary_error_rows = []
    for method_id, method in enumerate(SAMPLING_METHODS):
        train_xi = sample_xi(method, train_samples, dimension, np.random.default_rng(seed + method_id))
        train_rows = rows_from_xi(base_problem, train_xi, np.random.default_rng(seed + 10 + method_id))
        for region, test_rows, collector in (
            ("global", global_rows, global_error_rows),
            ("boundary", boundary_rows, boundary_error_rows),
        ):
            errors, metrics = train_single_target_models(
                train_rows,
                test_rows,
                task_count,
                seed + method_id,
                hidden_layer_sizes,
                max_iter,
            )
            for row in errors:
                collector.append({"sampling_method": method, "test_region": region, **row})
            for row in metrics:
                metric_rows.append({"sampling_method": method, "test_region": region, **row})
    return metric_rows, global_error_rows, boundary_error_rows


def run_exp9(
    train_samples: int = 900,
    test_samples: int = 300,
    task_count: int = 8,
    seed: int = 42,
    metrics_path: str | Path = "outputs/tables/exp9_sampling_metrics.csv",
    global_errors_path: str | Path = "outputs/tables/exp9_global_test_errors.csv",
    boundary_errors_path: str | Path = "outputs/tables/exp9_boundary_test_errors.csv",
    figure_dir: str | Path = "outputs/figures",
    hidden_layer_sizes: tuple[int, ...] = (128, 64, 32),
    max_iter: int = 900,
) -> list[dict]:
    metric_rows, global_error_rows, boundary_error_rows = evaluate_sampling_methods(
        train_samples,
        test_samples,
        task_count,
        seed,
        hidden_layer_sizes,
        max_iter,
    )

    metric_output = Path(metrics_path)
    global_output = Path(global_errors_path)
    boundary_output = Path(boundary_errors_path)
    for output in (metric_output, global_output, boundary_output):
        output.parent.mkdir(parents=True, exist_ok=True)
    write_rows(metric_output, metric_rows, METRIC_OUTPUT_FIELDS)
    error_fields = ["sampling_method", "test_region", "sample_id"]
    for target in TARGETS:
        error_fields.extend([f"true_{target}", f"pred_{target}", f"abs_error_{target}"])
    write_rows(global_output, global_error_rows, error_fields)
    write_rows(boundary_output, boundary_error_rows, error_fields)

    figure_output = Path(figure_dir)
    figure_output.mkdir(parents=True, exist_ok=True)
    save_wmape_plot(figure_output / "exp9_global_wmape_comparison.png", metric_rows, "global")
    save_wmape_plot(figure_output / "exp9_boundary_wmape_comparison.png", metric_rows, "boundary")
    save_boundary_error_cdf(figure_output / "exp9_boundary_error_cdf.png", boundary_error_rows)
    return metric_rows


def summarize_by_seed(by_seed_rows: list[dict]) -> list[dict]:
    summary_rows = []
    for method in SAMPLING_METHODS:
        for region in REGIONS:
            for target in TARGETS:
                rows = [
                    row
                    for row in by_seed_rows
                    if row["sampling_method"] == method
                    and row["test_region"] == region
                    and row["target"] == target
                ]
                wmape = np.array([float(row["WMAPE"]) for row in rows], dtype=float)
                mae = np.array([float(row["MAE"]) for row in rows], dtype=float)
                rmse = np.array([float(row["RMSE"]) for row in rows], dtype=float)
                r2 = np.array([float(row["R2"]) for row in rows], dtype=float)
                summary_rows.append(
                    {
                        "sampling_method": method,
                        "test_region": region,
                        "target": target,
                        "WMAPE_mean": float(wmape.mean()),
                        "WMAPE_std": float(wmape.std(ddof=0)),
                        "MAE_mean": float(mae.mean()),
                        "RMSE_mean": float(rmse.mean()),
                        "R2_mean": float(r2.mean()),
                    }
                )
    return summary_rows


def save_boundary_mean_std_plot(path: Path, summary_rows: list[dict]) -> None:
    rows = [
        row
        for row in summary_rows
        if row["test_region"] == "boundary" and row["target"] in {"total_delay_s", "total_energy_j"}
    ]
    targets = ["total_delay_s", "total_energy_j"]
    x = np.arange(len(targets))
    width = 0.25
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for i, method in enumerate(SAMPLING_METHODS):
        means = [
            next(float(row["WMAPE_mean"]) for row in rows if row["sampling_method"] == method and row["target"] == target)
            for target in targets
        ]
        stds = [
            next(float(row["WMAPE_std"]) for row in rows if row["sampling_method"] == method and row["target"] == target)
            for target in targets
        ]
        ax.bar(x + (i - 1) * width, means, width, yerr=stds, capsize=4, label=method)
    ax.set_title("Boundary WMAPE Mean and Std")
    ax.set_ylabel("WMAPE")
    ax.set_xticks(x)
    ax.set_xticklabels(["delay", "energy"])
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def run_exp9_multiseed(
    seeds: list[int] | None = None,
    train_samples: int = 900,
    test_samples: int = 300,
    task_count: int = 8,
    by_seed_path: str | Path = "outputs/tables/exp9_sampling_metrics_by_seed.csv",
    summary_path: str | Path = "outputs/tables/exp9_sampling_metrics_summary.csv",
    figure_dir: str | Path = "outputs/figures",
    hidden_layer_sizes: tuple[int, ...] = (128, 64, 32),
    max_iter: int = 900,
) -> list[dict]:
    seeds = [0, 1, 2, 3, 4] if seeds is None else seeds
    by_seed_rows = []
    for seed in seeds:
        metric_rows, _, _ = evaluate_sampling_methods(
            train_samples,
            test_samples,
            task_count,
            seed,
            hidden_layer_sizes,
            max_iter,
        )
        for row in metric_rows:
            by_seed_rows.append({"seed": seed, **row})
    summary_rows = summarize_by_seed(by_seed_rows)

    by_seed_output = Path(by_seed_path)
    summary_output = Path(summary_path)
    by_seed_output.parent.mkdir(parents=True, exist_ok=True)
    summary_output.parent.mkdir(parents=True, exist_ok=True)
    write_rows(by_seed_output, by_seed_rows, BY_SEED_FIELDS)
    write_rows(summary_output, summary_rows, SUMMARY_FIELDS)

    figure_output = Path(figure_dir)
    figure_output.mkdir(parents=True, exist_ok=True)
    save_boundary_mean_std_plot(figure_output / "exp9_boundary_wmape_mean_std.png", summary_rows)
    return summary_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Exp-9 BELHS sampling effectiveness")
    parser.add_argument("--train-samples", type=int, default=900)
    parser.add_argument("--test-samples", type=int, default=300)
    parser.add_argument("--tasks", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--metrics-output", default="outputs/tables/exp9_sampling_metrics.csv")
    parser.add_argument("--global-errors-output", default="outputs/tables/exp9_global_test_errors.csv")
    parser.add_argument("--boundary-errors-output", default="outputs/tables/exp9_boundary_test_errors.csv")
    parser.add_argument("--run-multiseed", action="store_true")
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--by-seed-output", default="outputs/tables/exp9_sampling_metrics_by_seed.csv")
    parser.add_argument("--summary-output", default="outputs/tables/exp9_sampling_metrics_summary.csv")
    parser.add_argument("--figure-dir", default="outputs/figures")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.run_multiseed:
        seeds = [int(value) for value in args.seeds.split(",") if value.strip()]
        summary = run_exp9_multiseed(
            seeds=seeds,
            train_samples=args.train_samples,
            test_samples=args.test_samples,
            task_count=args.tasks,
            by_seed_path=args.by_seed_output,
            summary_path=args.summary_output,
            figure_dir=args.figure_dir,
        )
        for method in SAMPLING_METHODS:
            values = [
                row
                for row in summary
                if row["sampling_method"] == method
                and row["test_region"] == "boundary"
                and row["target"] in {"total_delay_s", "total_energy_j"}
            ]
            joined = ", ".join(
                f"{row['target']}={row['WMAPE_mean']:.6f}±{row['WMAPE_std']:.6f}"
                for row in values
            )
            print(f"{method} boundary WMAPE: {joined}")
        return

    metrics = run_exp9(
        train_samples=args.train_samples,
        test_samples=args.test_samples,
        task_count=args.tasks,
        seed=args.seed,
        metrics_path=args.metrics_output,
        global_errors_path=args.global_errors_output,
        boundary_errors_path=args.boundary_errors_output,
        figure_dir=args.figure_dir,
    )
    for region in REGIONS:
        print(f"{region.title()} WMAPE:")
        for method in SAMPLING_METHODS:
            values = [
                row
                for row in metrics
                if row["sampling_method"] == method
                and row["test_region"] == region
                and row["target"] in {"total_delay_s", "total_energy_j"}
            ]
            joined = ", ".join(f"{row['target']}={row['WMAPE']:.6f}" for row in values)
            print(f"  {method}: {joined}")


if __name__ == "__main__":
    main()
