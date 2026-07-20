"""Exp-10: interval boundary search under MEC uncertainty."""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path

Path("outputs/.matplotlib").mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(Path("outputs/.matplotlib").resolve()))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from experiments.exp9_belhs_sampling_effectiveness import lhs_sample, perturb_problem, random_sample
from src.problem import SchedulingProblem


METHODS = ["Dense-MC", "LHS-Boundary", "Inner-GA-Physical", "Inner-GA-DNN"]
RESULT_FIELDS = [
    "solution_type",
    "method",
    "delay_lower",
    "delay_upper",
    "energy_lower",
    "energy_upper",
    "offline_training_s",
    "online_search_s",
    "total_runtime_s",
    "physical_evaluations",
    "dnn_evaluations",
    "final_physical_reevaluations",
]
ERROR_FIELDS = [
    "solution_type",
    "method",
    "delay_lower_error",
    "delay_upper_error",
    "energy_lower_error",
    "energy_upper_error",
    "mean_boundary_error",
    "offline_training_s",
    "online_search_s",
    "total_runtime_s",
    "physical_evaluations",
    "dnn_evaluations",
    "final_physical_reevaluations",
]
SUMMARY_FIELDS = [
    "method",
    "avg_delay_lower_error",
    "avg_delay_upper_error",
    "avg_energy_lower_error",
    "avg_energy_upper_error",
    "avg_mean_boundary_error",
    "avg_offline_training_s",
    "avg_online_search_s",
    "avg_total_runtime_s",
    "avg_physical_evaluations",
    "avg_dnn_evaluations",
    "avg_final_physical_reevaluations",
]
MULTISEED_FIELDS = [
    "method",
    "avg_error_mean",
    "avg_error_std",
    "online_search_s_mean",
    "online_search_s_std",
    "total_runtime_s_mean",
    "total_runtime_s_std",
    "physical_evaluations_mean",
    "physical_evaluations_std",
    "dnn_evaluations_mean",
    "dnn_evaluations_std",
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


def load_representative_assignments(
    pareto_path: str | Path,
    task_count: int,
) -> dict[str, list[int]]:
    path = Path(pareto_path)
    if not path.exists():
        return fallback_assignments(task_count)

    rows = read_csv_rows(path)
    if not rows:
        return fallback_assignments(task_count)

    best_delay = min(rows, key=lambda row: float(row["objective_delay"]))
    best_energy = min(rows, key=lambda row: float(row["objective_energy"]))
    max_delay = max(float(row["objective_delay"]) for row in rows)
    max_energy = max(float(row["objective_energy"]) for row in rows)

    def balanced_score(row: dict[str, str]) -> float:
        delay = float(row["objective_delay"]) / max(max_delay, 1e-12)
        energy = float(row["objective_energy"]) / max(max_energy, 1e-12)
        return delay**2 + energy**2

    balanced = min(rows, key=balanced_score)
    return {
        "best-delay": json.loads(best_delay["assignment"]),
        "best-energy": json.loads(best_energy["assignment"]),
        "balanced": json.loads(balanced["assignment"]),
    }


def fallback_assignments(task_count: int) -> dict[str, list[int]]:
    return {
        "best-delay": [0] * task_count,
        "best-energy": [1] * task_count,
        "balanced": [i % 2 for i in range(task_count)],
    }


def evaluate_solution(base_problem: SchedulingProblem, assignment: list[int], xi: np.ndarray) -> tuple[float, float]:
    problem = perturb_problem(base_problem, xi)
    _, summary = problem.evaluate_mec_solution(assignment)
    return float(summary["total_delay_s"]), float(summary["total_energy_j"])


def boundaries_from_samples(
    base_problem: SchedulingProblem,
    assignment: list[int],
    samples: np.ndarray,
) -> dict[str, float]:
    values = np.array([evaluate_solution(base_problem, assignment, xi) for xi in samples], dtype=float)
    return {
        "delay_lower": float(values[:, 0].min()),
        "delay_upper": float(values[:, 0].max()),
        "energy_lower": float(values[:, 1].min()),
        "energy_upper": float(values[:, 1].max()),
    }


def lhs_boundary_sample(sample_count: int, dimension: int, rng: np.random.Generator) -> np.ndarray:
    rows = []
    while len(rows) < sample_count:
        candidates = lhs_sample(sample_count * 2, dimension, rng)
        rows.extend(candidate for candidate in candidates if np.max(np.abs(candidate)) > 0.8)
    return np.array(rows[:sample_count])


def genetic_search(
    fitness,
    dimension: int,
    rng: np.random.Generator,
    minimize: bool,
    population_size: int,
    generations: int,
) -> np.ndarray:
    population = rng.uniform(-1.0, 1.0, size=(population_size, dimension))
    scores = np.array([fitness(individual) for individual in population], dtype=float)
    for _ in range(generations):
        order = np.argsort(scores if minimize else -scores)
        elites = population[order[: max(2, population_size // 5)]]
        children = [elite.copy() for elite in elites]
        while len(children) < population_size:
            a, b = elites[rng.integers(0, len(elites))], elites[rng.integers(0, len(elites))]
            alpha = rng.random(dimension)
            child = alpha * a + (1.0 - alpha) * b
            child += rng.normal(0.0, 0.12, dimension)
            children.append(np.clip(child, -1.0, 1.0))
        population = np.array(children)
        scores = np.array([fitness(individual) for individual in population], dtype=float)
    best = int(np.argmin(scores if minimize else -scores))
    return population[best], int(len(scores) * (generations + 1))


def batch_genetic_search(
    batch_fitness,
    dimension: int,
    rng: np.random.Generator,
    minimize: bool,
    population_size: int,
    generations: int,
) -> tuple[np.ndarray, int]:
    population = rng.uniform(-1.0, 1.0, size=(population_size, dimension))
    scores = np.array(batch_fitness(population), dtype=float)
    evaluations = len(scores)
    for _ in range(generations):
        order = np.argsort(scores if minimize else -scores)
        elites = population[order[: max(2, population_size // 5)]]
        children = [elite.copy() for elite in elites]
        while len(children) < population_size:
            a, b = elites[rng.integers(0, len(elites))], elites[rng.integers(0, len(elites))]
            alpha = rng.random(dimension)
            child = alpha * a + (1.0 - alpha) * b
            child += rng.normal(0.0, 0.12, dimension)
            children.append(np.clip(child, -1.0, 1.0))
        population = np.array(children)
        scores = np.array(batch_fitness(population), dtype=float)
        evaluations += len(scores)
    best = int(np.argmin(scores if minimize else -scores))
    return population[best], evaluations


def inner_ga_physical(
    base_problem: SchedulingProblem,
    assignment: list[int],
    dimension: int,
    rng: np.random.Generator,
    population_size: int,
    generations: int,
) -> dict[str, float]:
    candidates = {}
    physical_evaluations = 0
    for target in ("delay", "energy"):
        for minimize in (True, False):
            def fitness(xi, target=target):
                delay, energy = evaluate_solution(base_problem, assignment, xi)
                return delay if target == "delay" else energy

            key = f"{target}_{'lower' if minimize else 'upper'}"
            candidates[key], count = genetic_search(fitness, dimension, rng, minimize, population_size, generations)
            physical_evaluations += count
    delay_lower, _ = evaluate_solution(base_problem, assignment, candidates["delay_lower"])
    delay_upper, _ = evaluate_solution(base_problem, assignment, candidates["delay_upper"])
    _, energy_lower = evaluate_solution(base_problem, assignment, candidates["energy_lower"])
    _, energy_upper = evaluate_solution(base_problem, assignment, candidates["energy_upper"])
    physical_evaluations += 4
    return {
        "delay_lower": delay_lower,
        "delay_upper": delay_upper,
        "energy_lower": energy_lower,
        "energy_upper": energy_upper,
        "physical_evaluations": physical_evaluations,
    }


def train_dnn_boundary_proxy(
    base_problem: SchedulingProblem,
    assignment: list[int],
    dimension: int,
    rng: np.random.Generator,
    sample_count: int,
    hidden_layer_sizes: tuple[int, ...],
    max_iter: int,
):
    samples = random_sample(sample_count, dimension, rng)
    y = np.array([evaluate_solution(base_problem, assignment, xi) for xi in samples], dtype=float)
    x_scaler = StandardScaler()
    y_scaler = StandardScaler()
    x_scaled = x_scaler.fit_transform(samples)
    y_scaled = y_scaler.fit_transform(y)
    model = MLPRegressor(
        hidden_layer_sizes=hidden_layer_sizes,
        activation="relu",
        solver="adam",
        early_stopping=True,
        max_iter=max_iter,
        random_state=int(rng.integers(0, 1_000_000)),
    )
    model.fit(x_scaled, y_scaled)
    return model, x_scaler, y_scaler


def inner_ga_dnn(
    dimension: int,
    rng: np.random.Generator,
    population_size: int,
    generations: int,
    model,
    x_scaler,
    y_scaler,
) -> dict[str, float]:
    def batch_predict(xi_batch: np.ndarray) -> np.ndarray:
        scaled = x_scaler.transform(xi_batch)
        return y_scaler.inverse_transform(model.predict(scaled))

    candidates = {}
    dnn_evaluations = 0
    for target_index, target in enumerate(("delay", "energy")):
        for minimize in (True, False):
            def fitness(batch_xi, target_index=target_index):
                return batch_predict(batch_xi)[:, target_index]

            key = f"{target}_{'lower' if minimize else 'upper'}"
            candidates[key], count = batch_genetic_search(fitness, dimension, rng, minimize, population_size, generations)
            dnn_evaluations += count

    return {
        "delay_lower_xi": candidates["delay_lower"],
        "delay_upper_xi": candidates["delay_upper"],
        "energy_lower_xi": candidates["energy_lower"],
        "energy_upper_xi": candidates["energy_upper"],
        "dnn_evaluations": dnn_evaluations,
    }


def reevaluate_boundary_candidates(
    base_problem: SchedulingProblem,
    assignment: list[int],
    candidates: dict[str, np.ndarray],
) -> dict[str, float]:
    delay_lower, _ = evaluate_solution(base_problem, assignment, candidates["delay_lower_xi"])
    delay_upper, _ = evaluate_solution(base_problem, assignment, candidates["delay_upper_xi"])
    _, energy_lower = evaluate_solution(base_problem, assignment, candidates["energy_lower_xi"])
    _, energy_upper = evaluate_solution(base_problem, assignment, candidates["energy_upper_xi"])
    return {
        "delay_lower": delay_lower,
        "delay_upper": delay_upper,
        "energy_lower": energy_lower,
        "energy_upper": energy_upper,
        "final_physical_reevaluations": 4,
    }


def result_row(
    solution_type: str,
    method: str,
    boundaries: dict[str, float],
    offline_training_s: float,
    online_search_s: float,
    physical_evaluations: int,
    dnn_evaluations: int,
    final_physical_reevaluations: int,
) -> dict:
    delay_lower, delay_upper = sorted((boundaries["delay_lower"], boundaries["delay_upper"]))
    energy_lower, energy_upper = sorted((boundaries["energy_lower"], boundaries["energy_upper"]))
    return {
        "solution_type": solution_type,
        "method": method,
        "delay_lower": delay_lower,
        "delay_upper": delay_upper,
        "energy_lower": energy_lower,
        "energy_upper": energy_upper,
        "offline_training_s": offline_training_s,
        "online_search_s": online_search_s,
        "total_runtime_s": offline_training_s + online_search_s,
        "physical_evaluations": physical_evaluations,
        "dnn_evaluations": dnn_evaluations,
        "final_physical_reevaluations": final_physical_reevaluations,
    }


def boundary_error(value: float, reference: float) -> float:
    return abs(value - reference) / max(abs(reference), 1e-8)


def build_error_rows(results: list[dict]) -> list[dict]:
    refs = {
        row["solution_type"]: row
        for row in results
        if row["method"] == "Dense-MC"
    }
    rows = []
    for row in results:
        ref = refs[row["solution_type"]]
        errors = {
            "delay_lower_error": boundary_error(row["delay_lower"], ref["delay_lower"]),
            "delay_upper_error": boundary_error(row["delay_upper"], ref["delay_upper"]),
            "energy_lower_error": boundary_error(row["energy_lower"], ref["energy_lower"]),
            "energy_upper_error": boundary_error(row["energy_upper"], ref["energy_upper"]),
        }
        rows.append(
            {
                "solution_type": row["solution_type"],
                "method": row["method"],
                **errors,
                "mean_boundary_error": float(np.mean(list(errors.values()))),
                "offline_training_s": row["offline_training_s"],
                "online_search_s": row["online_search_s"],
                "total_runtime_s": row["total_runtime_s"],
                "physical_evaluations": row["physical_evaluations"],
                "dnn_evaluations": row["dnn_evaluations"],
                "final_physical_reevaluations": row["final_physical_reevaluations"],
            }
        )
    return rows


def build_summary_rows(error_rows: list[dict]) -> list[dict]:
    summary = []
    for method in METHODS:
        rows = [row for row in error_rows if row["method"] == method]
        summary.append(
            {
                "method": method,
                "avg_delay_lower_error": float(np.mean([row["delay_lower_error"] for row in rows])),
                "avg_delay_upper_error": float(np.mean([row["delay_upper_error"] for row in rows])),
                "avg_energy_lower_error": float(np.mean([row["energy_lower_error"] for row in rows])),
                "avg_energy_upper_error": float(np.mean([row["energy_upper_error"] for row in rows])),
                "avg_mean_boundary_error": float(np.mean([row["mean_boundary_error"] for row in rows])),
                "avg_offline_training_s": float(np.mean([row["offline_training_s"] for row in rows])),
                "avg_online_search_s": float(np.mean([row["online_search_s"] for row in rows])),
                "avg_total_runtime_s": float(np.mean([row["total_runtime_s"] for row in rows])),
                "avg_physical_evaluations": float(np.mean([row["physical_evaluations"] for row in rows])),
                "avg_dnn_evaluations": float(np.mean([row["dnn_evaluations"] for row in rows])),
                "avg_final_physical_reevaluations": float(np.mean([row["final_physical_reevaluations"] for row in rows])),
            }
        )
    return summary


def save_bar_plot(path: Path, rows: list[dict], field: str, title: str, ylabel: str) -> None:
    labels = [row["method"] for row in rows]
    values = [float(row[field]) for row in rows]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(range(len(labels)), values)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=20, ha="right")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def run_exp10(
    task_count: int = 8,
    seed: int = 42,
    dense_samples: int = 1600,
    lhs_samples: int = 360,
    ga_population: int = 30,
    ga_generations: int = 30,
    dnn_train_samples: int = 500,
    dnn_hidden_layer_sizes: tuple[int, ...] = (48, 24),
    dnn_max_iter: int = 500,
    pareto_path: str | Path = "outputs/tables/exp5_nsga2_mec_pareto.csv",
    results_path: str | Path = "outputs/tables/exp10_interval_boundary_results.csv",
    errors_path: str | Path = "outputs/tables/exp10_interval_boundary_errors.csv",
    summary_path: str | Path = "outputs/tables/exp10_interval_boundary_summary.csv",
    figure_dir: str | Path = "outputs/figures",
) -> list[dict]:
    rng = np.random.default_rng(seed)
    base_problem = SchedulingProblem.random(task_count, rng)
    assignments = load_representative_assignments(pareto_path, task_count)
    dimension = task_count * 5
    results = []

    for index, (solution_type, assignment) in enumerate(assignments.items()):
        dense_xi = random_sample(dense_samples, dimension, np.random.default_rng(seed + 100 + index))
        start = time.perf_counter()
        dense = boundaries_from_samples(base_problem, assignment, dense_xi)
        results.append(result_row(solution_type, "Dense-MC", dense, 0.0, time.perf_counter() - start, dense_samples, 0, 0))

        lhs_xi = lhs_boundary_sample(lhs_samples, dimension, np.random.default_rng(seed + 200 + index))
        start = time.perf_counter()
        lhs = boundaries_from_samples(base_problem, assignment, lhs_xi)
        results.append(result_row(solution_type, "LHS-Boundary", lhs, 0.0, time.perf_counter() - start, lhs_samples, 0, 0))

        start = time.perf_counter()
        physical = inner_ga_physical(
            base_problem,
            assignment,
            dimension,
            np.random.default_rng(seed + 300 + index),
            ga_population,
            ga_generations,
        )
        results.append(
            result_row(
                solution_type,
                "Inner-GA-Physical",
                physical,
                0.0,
                time.perf_counter() - start,
                int(physical["physical_evaluations"]),
                0,
                0,
            )
        )

        start = time.perf_counter()
        model, x_scaler, y_scaler = train_dnn_boundary_proxy(
            base_problem,
            assignment,
            dimension,
            np.random.default_rng(seed + 400 + index),
            dnn_train_samples,
            dnn_hidden_layer_sizes,
            dnn_max_iter,
        )
        offline_training_s = time.perf_counter() - start
        start = time.perf_counter()
        dnn_candidates = inner_ga_dnn(
            dimension,
            np.random.default_rng(seed + 500 + index),
            ga_population,
            ga_generations,
            model,
            x_scaler,
            y_scaler,
        )
        dnn = reevaluate_boundary_candidates(base_problem, assignment, dnn_candidates)
        online_search_s = time.perf_counter() - start
        results.append(
            result_row(
                solution_type,
                "Inner-GA-DNN",
                dnn,
                offline_training_s,
                online_search_s,
                int(dnn["final_physical_reevaluations"]),
                int(dnn_candidates["dnn_evaluations"]),
                int(dnn["final_physical_reevaluations"]),
            )
        )

    error_rows = build_error_rows(results)
    summary_rows = build_summary_rows(error_rows)

    write_rows(results_path, results, RESULT_FIELDS)
    write_rows(errors_path, error_rows, ERROR_FIELDS)
    write_rows(summary_path, summary_rows, SUMMARY_FIELDS)

    figure_output = Path(figure_dir)
    figure_output.mkdir(parents=True, exist_ok=True)
    save_bar_plot(
        figure_output / "exp10_boundary_error_comparison.png",
        summary_rows,
        "avg_mean_boundary_error",
        "Boundary Error Comparison",
        "Average relative boundary error",
    )
    save_bar_plot(
        figure_output / "exp10_runtime_comparison.png",
        summary_rows,
        "avg_online_search_s",
        "Online Runtime Comparison",
        "Average online search time (s)",
    )
    return summary_rows


def run_exp10_multiseed(
    seeds: list[int] | None = None,
    task_count: int = 8,
    dense_samples: int = 1600,
    lhs_samples: int = 360,
    ga_population: int = 30,
    ga_generations: int = 30,
    dnn_train_samples: int = 500,
    dnn_hidden_layer_sizes: tuple[int, ...] = (48, 24),
    dnn_max_iter: int = 500,
    pareto_path: str | Path = "outputs/tables/exp5_nsga2_mec_pareto.csv",
    multiseed_summary_path: str | Path = "outputs/tables/exp10_interval_boundary_multiseed_summary.csv",
) -> list[dict]:
    seeds = [0, 1, 2, 3, 4] if seeds is None else seeds
    by_seed_rows = []
    sink_dir = Path(multiseed_summary_path).parent / "_exp10_multiseed_runs"
    sink_dir.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        rows = run_exp10(
            task_count=task_count,
            seed=seed,
            dense_samples=dense_samples,
            lhs_samples=lhs_samples,
            ga_population=ga_population,
            ga_generations=ga_generations,
            dnn_train_samples=dnn_train_samples,
            dnn_hidden_layer_sizes=dnn_hidden_layer_sizes,
            dnn_max_iter=dnn_max_iter,
            pareto_path=pareto_path,
            results_path=sink_dir / f"seed_{seed}_results.csv",
            errors_path=sink_dir / f"seed_{seed}_errors.csv",
            summary_path=sink_dir / f"seed_{seed}_summary.csv",
            figure_dir=sink_dir / f"seed_{seed}_figures",
        )
        for row in rows:
            by_seed_rows.append({"seed": seed, **row})

    summary_rows = []
    for method in METHODS:
        rows = [row for row in by_seed_rows if row["method"] == method]

        def mean_std(field: str) -> tuple[float, float]:
            values = np.array([float(row[field]) for row in rows], dtype=float)
            return float(values.mean()), float(values.std(ddof=0))

        error_mean, error_std = mean_std("avg_mean_boundary_error")
        online_mean, online_std = mean_std("avg_online_search_s")
        total_mean, total_std = mean_std("avg_total_runtime_s")
        physical_mean, physical_std = mean_std("avg_physical_evaluations")
        dnn_mean, dnn_std = mean_std("avg_dnn_evaluations")
        summary_rows.append(
            {
                "method": method,
                "avg_error_mean": error_mean,
                "avg_error_std": error_std,
                "online_search_s_mean": online_mean,
                "online_search_s_std": online_std,
                "total_runtime_s_mean": total_mean,
                "total_runtime_s_std": total_std,
                "physical_evaluations_mean": physical_mean,
                "physical_evaluations_std": physical_std,
                "dnn_evaluations_mean": dnn_mean,
                "dnn_evaluations_std": dnn_std,
            }
        )
    write_rows(multiseed_summary_path, summary_rows, MULTISEED_FIELDS)
    return summary_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Exp-10 interval boundary search")
    parser.add_argument("--tasks", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dense-samples", type=int, default=1600)
    parser.add_argument("--lhs-samples", type=int, default=360)
    parser.add_argument("--ga-population", type=int, default=30)
    parser.add_argument("--ga-generations", type=int, default=30)
    parser.add_argument("--dnn-train-samples", type=int, default=500)
    parser.add_argument("--pareto", default="outputs/tables/exp5_nsga2_mec_pareto.csv")
    parser.add_argument("--results-output", default="outputs/tables/exp10_interval_boundary_results.csv")
    parser.add_argument("--errors-output", default="outputs/tables/exp10_interval_boundary_errors.csv")
    parser.add_argument("--summary-output", default="outputs/tables/exp10_interval_boundary_summary.csv")
    parser.add_argument("--run-multiseed", action="store_true")
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument(
        "--multiseed-summary-output",
        default="outputs/tables/exp10_interval_boundary_multiseed_summary.csv",
    )
    parser.add_argument("--figure-dir", default="outputs/figures")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.run_multiseed:
        seeds = [int(value) for value in args.seeds.split(",") if value.strip()]
        summary = run_exp10_multiseed(
            seeds=seeds,
            task_count=args.tasks,
            dense_samples=args.dense_samples,
            lhs_samples=args.lhs_samples,
            ga_population=args.ga_population,
            ga_generations=args.ga_generations,
            dnn_train_samples=args.dnn_train_samples,
            pareto_path=args.pareto,
            multiseed_summary_path=args.multiseed_summary_output,
        )
        for row in summary:
            print(
                f"{row['method']}: error={row['avg_error_mean']:.6f}±{row['avg_error_std']:.6f}, "
                f"online={row['online_search_s_mean']:.6f}±{row['online_search_s_std']:.6f}s"
            )
        return

    summary = run_exp10(
        task_count=args.tasks,
        seed=args.seed,
        dense_samples=args.dense_samples,
        lhs_samples=args.lhs_samples,
        ga_population=args.ga_population,
        ga_generations=args.ga_generations,
        dnn_train_samples=args.dnn_train_samples,
        pareto_path=args.pareto,
        results_path=args.results_output,
        errors_path=args.errors_output,
        summary_path=args.summary_output,
        figure_dir=args.figure_dir,
    )
    for row in summary:
        print(
            f"{row['method']}: avg_error={row['avg_mean_boundary_error']:.6f}, "
            f"avg_online={row['avg_online_search_s']:.6f}s, "
            f"avg_total={row['avg_total_runtime_s']:.6f}s"
        )


if __name__ == "__main__":
    main()
