"""Exp-12: HV/IGD convergence statistics for MEC assignment algorithms.

This is a lightweight group-meeting version of the paper Exp-5. The proposed
method is intentionally named Proposed-SA-BLEA-Lite because the full SA-BLEA
algorithm is not implemented in this project yet.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

Path("outputs/.matplotlib").mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(Path("outputs/.matplotlib").resolve()))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.problem import SchedulingProblem


ALGORITHMS = [
    "NSGA-II",
    "MOEA/D-Lite",
    "AGE-MOEA-II-Lite",
    "C-TAEA-Lite",
    "Proposed-SA-BLEA-Lite",
]
RAW_FIELDS = [
    "algorithm",
    "run",
    "generation",
    "HV",
    "IGD",
    "feasible_ratio",
    "robust_feasible_ratio",
    "avg_robust_penalty",
    "boundary_CVR_estimate",
    "unique_assignments",
    "best_delay",
    "best_energy",
    "best_penalty",
    "proxy_prescreen_count",
    "physical_eval_count",
]
SUMMARY_FIELDS = [
    "algorithm",
    "generation",
    "HV_mean",
    "HV_std",
    "IGD_mean",
    "IGD_std",
    "feasible_ratio_mean",
    "feasible_ratio_std",
    "robust_feasible_ratio_mean",
    "robust_feasible_ratio_std",
    "avg_robust_penalty_mean",
    "avg_robust_penalty_std",
    "boundary_CVR_estimate_mean",
    "boundary_CVR_estimate_std",
    "unique_assignments_mean",
    "unique_assignments_std",
]
FINAL_FIELDS = [
    "algorithm",
    "final_HV_mean",
    "final_HV_std",
    "final_IGD_mean",
    "final_IGD_std",
    "final_feasible_ratio_mean",
    "final_best_delay_mean",
    "final_best_energy_mean",
    "final_best_penalty_mean",
    "final_robust_feasible_ratio_mean",
    "final_avg_robust_penalty_mean",
    "final_boundary_CVR_estimate_mean",
    "final_unique_assignments_mean",
    "avg_proxy_prescreen_count",
    "avg_physical_eval_count",
    "avg_runtime_s",
]
STABILITY_FINAL_FIELDS = [
    "algorithm",
    "final_HV_mean",
    "final_HV_std",
    "final_IGD_mean",
    "final_IGD_std",
    "robust_feasible_ratio_mean",
    "boundary_CVR_mean",
    "unique_assignments_mean",
]
FIGURE_NAMES = [
    "exp12_hv_convergence.png",
    "exp12_igd_convergence.png",
    "exp12_final_hv_igd_bar.png",
]
ENHANCED_CONFIG_FIELDS = [
    "enhanced",
    "num_tasks",
    "runs",
    "population_size",
    "generations",
    "lambda_T",
    "lambda_E",
    "boundary_samples",
    "proxy_candidates_per_parent",
    "archive_size",
]
PROPOSED_DIAGNOSTIC_FIELDS = [
    "generation",
    "run",
    "unique_assignments",
    "archive_size",
    "mutation_rate",
    "proxy_prescreen_count",
    "physical_eval_count",
    "robust_feasible_ratio",
    "avg_robust_penalty",
    "boundary_CVR_estimate",
]


@dataclass
class Individual:
    assignment: list[int]
    objectives: tuple[float, float, float] | None = None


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


def boundary_vectors(
    task_count: int,
    sample_count: int,
    rng: np.random.Generator,
    bound: float,
) -> list[np.ndarray]:
    vectors = []
    for _ in range(sample_count):
        xi = rng.uniform(-bound, bound, task_count)
        dim = int(rng.integers(0, task_count))
        xi[dim] = bound if rng.random() < 0.5 else -bound
        vectors.append(xi)
    return vectors


def evaluate_assignment(
    problem: SchedulingProblem,
    assignment: list[int],
    robust_context: dict | None = None,
) -> tuple[float, float, float]:
    _, summary = problem.evaluate_mec_solution(assignment)
    if robust_context is not None:
        boundary_summaries = [
            problem.evaluate_mec_solution(assignment, xi)[1]
            for xi in robust_context["boundary_xi"]
        ]
        delay_values = np.array([float(item["objective_delay"]) for item in boundary_summaries])
        energy_values = np.array([float(item["objective_energy"]) for item in boundary_summaries])
        penalty_values = np.array([float(item["objective_penalty"]) for item in boundary_summaries])
        delay_center = float(summary["objective_delay"])
        energy_center = float(summary["objective_energy"])
        delay_radius = max(0.0, float(delay_values.max()) - delay_center)
        energy_radius = max(0.0, float(energy_values.max()) - energy_center)
        return (
            delay_center + robust_context["lambda_T"] * delay_radius,
            energy_center + robust_context["lambda_E"] * energy_radius,
            float(penalty_values.max()),
        )
    return (
        float(summary["objective_delay"]),
        float(summary["objective_energy"]),
        float(summary["objective_penalty"]),
    )


def evaluate_population(
    problem: SchedulingProblem,
    population: list[Individual],
    robust_context: dict | None = None,
) -> int:
    for individual in population:
        individual.objectives = evaluate_assignment(problem, individual.assignment, robust_context)
    multiplier = 1 + (len(robust_context["boundary_xi"]) if robust_context is not None else 0)
    return len(population) * multiplier


def dominates(a: tuple[float, float, float], b: tuple[float, float, float]) -> bool:
    return all(x <= y for x, y in zip(a, b)) and any(x < y for x, y in zip(a, b))


def non_dominated_indices(objectives: list[tuple[float, float, float]]) -> list[int]:
    indices = []
    for i, candidate in enumerate(objectives):
        if not any(j != i and dominates(other, candidate) for j, other in enumerate(objectives)):
            indices.append(i)
    return indices


def non_dominated_front(population: list[Individual]) -> list[Individual]:
    objectives = [individual.objectives for individual in population]
    assert all(objective is not None for objective in objectives)
    indices = non_dominated_indices([objective for objective in objectives if objective is not None])
    return [population[index] for index in indices]


def crowding_scores(front: list[Individual]) -> list[float]:
    if not front:
        return []
    scores = np.zeros(len(front))
    values = np.array([individual.objectives for individual in front], dtype=float)
    for objective_index in range(values.shape[1]):
        order = np.argsort(values[:, objective_index])
        scores[order[0]] = scores[order[-1]] = np.inf
        low = values[order[0], objective_index]
        high = values[order[-1], objective_index]
        if high == low:
            continue
        for position in range(1, len(order) - 1):
            scores[order[position]] += (
                values[order[position + 1], objective_index]
                - values[order[position - 1], objective_index]
            ) / (high - low)
    return scores.tolist()


def select_nsga2(population: list[Individual], population_size: int) -> list[Individual]:
    selected: list[Individual] = []
    remaining = population[:]
    while remaining and len(selected) < population_size:
        front = non_dominated_front(remaining)
        if len(selected) + len(front) <= population_size:
            selected.extend(front)
        else:
            scores = crowding_scores(front)
            order = np.argsort([-score for score in scores])
            selected.extend([front[index] for index in order[: population_size - len(selected)]])
        front_ids = {id(individual) for individual in front}
        remaining = [individual for individual in remaining if id(individual) not in front_ids]
    return selected


def objective_array(population: list[Individual]) -> np.ndarray:
    return np.array([individual.objectives for individual in population], dtype=float)


def build_proxy_task_metrics(problem: SchedulingProblem, robust_context: dict | None) -> dict[str, np.ndarray]:
    task_count = problem.dimension
    delay = np.zeros((task_count, 2))
    energy = np.zeros((task_count, 2))
    penalty = np.zeros((task_count, 2))
    boundary_xi = [] if robust_context is None else robust_context["boundary_xi"]
    lambda_t = 0.0 if robust_context is None else robust_context["lambda_T"]
    lambda_e = 0.0 if robust_context is None else robust_context["lambda_E"]
    for task in problem.tasks:
        for decision in (0, 1):
            center = problem.evaluate_mec_task(task.task_id, decision)
            center_delay = float(center["total_delay_s"])
            center_energy = float(center["energy_j"])
            boundary_delays = []
            boundary_energies = []
            boundary_penalties = []
            for xi in boundary_xi:
                metric = problem.evaluate_mec_task(task.task_id, decision, float(xi[task.task_id]))
                boundary_delays.append(float(metric["total_delay_s"]))
                boundary_energies.append(float(metric["energy_j"]))
                boundary_penalties.append(max(0.0, float(metric["total_delay_s"]) - task.qos_deadline_s))
            delay_radius = max([0.0, *(value - center_delay for value in boundary_delays)])
            energy_radius = max([0.0, *(value - center_energy for value in boundary_energies)])
            delay[task.task_id, decision] = center_delay + lambda_t * delay_radius
            energy[task.task_id, decision] = center_energy + lambda_e * energy_radius
            penalty[task.task_id, decision] = max(boundary_penalties) if boundary_penalties else 0.0
    return {"delay": delay, "energy": energy, "penalty": penalty}


def proxy_objectives(assignment: list[int], proxy_metrics: dict[str, np.ndarray]) -> tuple[float, float, float]:
    decisions = np.array(assignment, dtype=int)
    task_ids = np.arange(len(assignment))
    return (
        float(proxy_metrics["delay"][task_ids, decisions].sum()),
        float(proxy_metrics["energy"][task_ids, decisions].sum()),
        float(proxy_metrics["penalty"][task_ids, decisions].sum()),
    )


def proxy_score(assignment: list[int], proxy_metrics: dict[str, np.ndarray]) -> float:
    delay, energy, penalty = proxy_objectives(assignment, proxy_metrics)
    return delay + energy + 6.0 * penalty


def select_by_algorithm(
    algorithm: str,
    population: list[Individual],
    population_size: int,
    rng: np.random.Generator,
    enhanced: bool = False,
) -> list[Individual]:
    if algorithm == "NSGA-II":
        return select_nsga2(population, population_size)

    values = objective_array(population)
    ideal = values.min(axis=0)
    ranges = np.maximum(values.max(axis=0) - ideal, 1e-12)
    normalized = (values - ideal) / ranges

    if algorithm == "MOEA/D-Lite":
        weights = rng.dirichlet(np.ones(3), size=len(population))
        scores = np.max(weights * normalized, axis=1)
    elif algorithm == "AGE-MOEA-II-Lite":
        scores = np.linalg.norm(normalized, axis=1) + 0.05 * normalized[:, 2]
    elif algorithm == "C-TAEA-Lite":
        feasible = values[:, 2] <= 1e-12
        scores = np.where(feasible, 0.0, 10.0 + normalized[:, 2])
        scores += 0.25 * normalized[:, 0] + 0.25 * normalized[:, 1]
    elif algorithm == "Proposed-SA-BLEA-Lite":
        penalty_weight = 6.0 if enhanced else 2.5
        scores = normalized[:, 0] + normalized[:, 1] + penalty_weight * normalized[:, 2]
        scores += 0.05 * np.abs(normalized[:, 0] - normalized[:, 1])
    else:
        raise ValueError(f"unknown algorithm: {algorithm}")

    order = np.argsort(scores)
    elites = [population[index] for index in order[: max(1, population_size // 4)]]
    selected = [population[index] for index in order[:population_size]]
    if algorithm in {"MOEA/D-Lite", "AGE-MOEA-II-Lite", "Proposed-SA-BLEA-Lite"}:
        selected = select_nsga2(elites + selected, population_size)
    return selected[:population_size]


def unique_by_assignment(candidates: list[Individual]) -> list[Individual]:
    best_by_assignment: dict[tuple[int, ...], Individual] = {}
    for candidate in candidates:
        key = tuple(candidate.assignment)
        if key not in best_by_assignment:
            best_by_assignment[key] = candidate
            continue
        current = best_by_assignment[key]
        if candidate.objectives is not None and current.objectives is not None:
            if sum(candidate.objectives) < sum(current.objectives):
                best_by_assignment[key] = candidate
    return list(best_by_assignment.values())


def robust_archive_select(candidates: list[Individual], archive_size: int) -> list[Individual]:
    candidates = unique_by_assignment([candidate for candidate in candidates if candidate.objectives is not None])
    if len(candidates) <= archive_size:
        return candidates[:]

    values = objective_array(candidates)
    quota = max(archive_size, archive_size * 2)
    selected_indices = set(np.argsort(values[:, 2])[:quota].tolist())
    selected_indices.update(np.argsort(values[:, 0])[: max(archive_size // 2, 1)].tolist())
    selected_indices.update(np.argsort(values[:, 1])[: max(archive_size // 2, 1)].tolist())
    selected_indices.update(non_dominated_indices([candidate.objectives for candidate in candidates]))
    pool = [candidates[index] for index in selected_indices]

    archive: list[Individual] = []
    remaining = pool[:]
    while remaining and len(archive) < archive_size:
        front = non_dominated_front(remaining)
        if len(archive) + len(front) <= archive_size:
            archive.extend(front)
        else:
            scores = crowding_scores(front)
            order = np.argsort([-score for score in scores])
            archive.extend([front[index] for index in order[: archive_size - len(archive)]])
        front_ids = {id(individual) for individual in front}
        remaining = [individual for individual in remaining if id(individual) not in front_ids]

    if len(archive) < archive_size:
        archive_keys = {tuple(individual.assignment) for individual in archive}
        fallback_order = np.argsort(values[:, 2] + 0.15 * values[:, 0] + 0.15 * values[:, 1])
        for index in fallback_order:
            candidate = candidates[int(index)]
            key = tuple(candidate.assignment)
            if key in archive_keys:
                continue
            archive.append(candidate)
            archive_keys.add(key)
            if len(archive) == archive_size:
                break
    return archive[:archive_size]


def select_diverse_population(candidates: list[Individual], population_size: int, rng: np.random.Generator) -> list[Individual]:
    candidates = unique_by_assignment(candidates)
    if len(candidates) <= population_size:
        return candidates[:]
    values = objective_array(candidates)
    selected_indices = set(non_dominated_indices([candidate.objectives for candidate in candidates]))
    selected_indices.update(np.argsort(values[:, 2])[: max(population_size // 3, 1)].tolist())
    selected_indices.update(np.argsort(values[:, 0])[: max(population_size // 3, 1)].tolist())
    selected_indices.update(np.argsort(values[:, 1])[: max(population_size // 3, 1)].tolist())
    selected = [candidates[index] for index in selected_indices]
    if len(selected) < population_size:
        remaining = [candidate for index, candidate in enumerate(candidates) if index not in selected_indices]
        rng.shuffle(remaining)
        selected.extend(remaining[: population_size - len(selected)])
    return select_nsga2(selected, population_size)[:population_size]


def boundary_aware_assignment(proxy_metrics: dict[str, np.ndarray], rng: np.random.Generator) -> list[int]:
    assignment = []
    for task_id in range(proxy_metrics["delay"].shape[0]):
        local = (
            proxy_metrics["penalty"][task_id, 0],
            proxy_metrics["delay"][task_id, 0] + 0.25 * proxy_metrics["energy"][task_id, 0],
        )
        edge = (
            proxy_metrics["penalty"][task_id, 1],
            proxy_metrics["delay"][task_id, 1] + 0.25 * proxy_metrics["energy"][task_id, 1],
        )
        if local < edge:
            decision = 0
        elif edge < local:
            decision = 1
        else:
            decision = int(rng.integers(0, 2))
        if rng.random() < 0.08:
            decision = 1 - decision
        assignment.append(decision)
    return assignment


def resize_assignment(assignment: list[int], task_count: int) -> list[int]:
    if len(assignment) == task_count:
        return assignment[:]
    repeats = int(np.ceil(task_count / len(assignment)))
    return (assignment * repeats)[:task_count]


def load_exp11_elites(
    task_count: int,
    path: str | Path = "outputs/tables/exp11_representative_solutions.csv",
) -> list[list[int]]:
    source = Path(path)
    if not source.exists():
        return []
    rows = read_rows(source)
    elites = []
    for solution_type in ("best-delay", "best-energy", "balanced"):
        matches = [row for row in rows if row["solution_type"] == solution_type]
        if matches:
            elites.append(resize_assignment(json.loads(matches[0]["assignment"]), task_count))
    return elites


def make_child(a: list[int], b: list[int], rng: np.random.Generator, mutation_rate: float) -> list[int]:
    size = len(a)
    cut = int(rng.integers(1, size)) if size > 1 else 1
    child = a[:cut] + b[cut:]
    for index in range(size):
        if rng.random() < mutation_rate:
            child[index] = 1 - child[index]
    return child


def initial_population(
    algorithm: str,
    problem: SchedulingProblem,
    population_size: int,
    rng: np.random.Generator,
    enhanced: bool = False,
    exp11_elites: list[list[int]] | None = None,
) -> list[Individual]:
    population = [Individual(rng.integers(0, 2, problem.dimension).tolist()) for _ in range(population_size)]
    if algorithm in {"C-TAEA-Lite", "Proposed-SA-BLEA-Lite"}:
        population[0] = Individual([0] * problem.dimension)
        population[1 % population_size] = Individual([1] * problem.dimension)
    if algorithm == "Proposed-SA-BLEA-Lite":
        if enhanced and exp11_elites:
            for index, elite in enumerate(exp11_elites[: min(len(exp11_elites), population_size)]):
                population[index] = Individual(elite)
        greedy = []
        for task in problem.tasks:
            local = problem.evaluate_mec_task(task.task_id, 0)
            edge = problem.evaluate_mec_task(task.task_id, 1)
            local_violation = max(0.0, float(local["total_delay_s"]) - task.qos_deadline_s)
            edge_violation = max(0.0, float(edge["total_delay_s"]) - task.qos_deadline_s)
            if edge_violation < local_violation:
                greedy.append(1)
            elif edge_violation > local_violation:
                greedy.append(0)
            else:
                greedy.append(1 if float(edge["total_delay_s"]) < float(local["total_delay_s"]) else 0)
        population[max(2, len(exp11_elites or [])) % population_size] = Individual(greedy)
    return population


def offspring_population(
    algorithm: str,
    population: list[Individual],
    population_size: int,
    task_count: int,
    rng: np.random.Generator,
) -> list[Individual]:
    mutation_rate = 1.0 / task_count
    if algorithm in {"AGE-MOEA-II-Lite", "Proposed-SA-BLEA-Lite"}:
        mutation_rate *= 1.5
    if algorithm == "Proposed-SA-BLEA-Lite" and task_count >= 20:
        mutation_rate *= 1.25
    if algorithm == "C-TAEA-Lite":
        mutation_rate *= 0.75
    children = []
    while len(children) < population_size:
        parent_indices = rng.choice(len(population), 2, replace=False)
        child = make_child(
            population[int(parent_indices[0])].assignment,
            population[int(parent_indices[1])].assignment,
            rng,
            mutation_rate,
        )
        children.append(Individual(child))
    return children


def proposed_proxy_offspring(
    population: list[Individual],
    population_size: int,
    task_count: int,
    rng: np.random.Generator,
    proxy_metrics: dict[str, np.ndarray],
    mutation_rate: float,
    candidates_per_parent: int,
) -> tuple[list[Individual], int]:
    children = []
    proxy_count = 0
    for parent in population:
        candidate_assignments = []
        for _ in range(candidates_per_parent):
            mate = population[int(rng.integers(0, len(population)))]
            child = make_child(parent.assignment, mate.assignment, rng, mutation_rate)
            candidate_assignments.append(child)
            proxy_count += 1
        best = min(candidate_assignments, key=lambda assignment: proxy_score(assignment, proxy_metrics))
        children.append(Individual(best))
        if len(children) >= population_size:
            break
    while len(children) < population_size:
        children.append(Individual(boundary_aware_assignment(proxy_metrics, rng)))
        proxy_count += 1
    return children, proxy_count


def generation_metrics(front: list[Individual], population: list[Individual] | None = None) -> dict[str, float]:
    values = objective_array(front)
    diversity_source = population if population is not None else front
    return {
        "feasible_ratio": float(np.mean(values[:, 2] <= 1e-12)),
        "robust_feasible_ratio": float(np.mean(values[:, 2] <= 1e-12)),
        "avg_robust_penalty": float(np.mean(values[:, 2])),
        "boundary_CVR_estimate": float(np.mean(values[:, 2] > 1e-12)),
        "unique_assignments": len({tuple(individual.assignment) for individual in diversity_source}),
        "best_delay": float(values[:, 0].min()),
        "best_energy": float(values[:, 1].min()),
        "best_penalty": float(values[:, 2].min()),
    }


def normalize_points(points: np.ndarray, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    return (points - low) / np.maximum(high - low, 1e-12)


def approximate_hv(points: np.ndarray, reference: np.ndarray, low: np.ndarray) -> float:
    if len(points) == 0:
        return 0.0
    clipped = np.minimum(points, reference)
    normalized_points = normalize_points(clipped, low, reference)
    normalized_reference = np.ones(3)
    grid_axis = np.linspace(0.025, 0.975, 20)
    mesh = np.array(np.meshgrid(grid_axis, grid_axis, grid_axis)).T.reshape(-1, 3)
    dominated = np.zeros(len(mesh), dtype=bool)
    for point in normalized_points:
        dominated |= np.all(point <= mesh, axis=1) & np.all(mesh <= normalized_reference, axis=1)
    return float(np.mean(dominated))


def igd(points: np.ndarray, reference_front: np.ndarray, low: np.ndarray, high: np.ndarray) -> float:
    if len(points) == 0 or len(reference_front) == 0:
        return 0.0
    normalized_points = normalize_points(points, low, high)
    normalized_reference = normalize_points(reference_front, low, high)
    distances = []
    for reference in normalized_reference:
        distances.append(float(np.min(np.linalg.norm(normalized_points - reference, axis=1))))
    return float(np.mean(distances))


def run_algorithm(
    algorithm: str,
    problem: SchedulingProblem,
    run_index: int,
    population_size: int,
    generations: int,
    seed: int,
    robust_context: dict | None = None,
    enhanced: bool = False,
    exp11_elites: list[list[int]] | None = None,
    proxy_candidates_per_parent: int = 3,
    archive_size: int = 60,
) -> tuple[list[list[tuple[float, float, float]]], float, list[dict]]:
    rng = np.random.default_rng(seed)
    start = time.perf_counter()
    population = initial_population(algorithm, problem, population_size, rng, enhanced, exp11_elites)
    physical_eval_count = evaluate_population(problem, population, robust_context)
    proxy_prescreen_count = 0
    diagnostics = []
    archive: list[Individual] = []
    proxy_metrics = build_proxy_task_metrics(problem, robust_context) if enhanced else {}
    fronts_by_generation = []
    for _generation in range(generations + 1):
        if algorithm == "Proposed-SA-BLEA-Lite" and enhanced:
            archive = robust_archive_select([*archive, *population], archive_size)
        report_population = archive if algorithm == "Proposed-SA-BLEA-Lite" and enhanced and archive else population
        front = non_dominated_front(report_population)
        fronts_by_generation.append([individual.objectives for individual in front if individual.objectives is not None])
        metrics = generation_metrics(front, population)
        base_mutation = 1.0 / problem.dimension
        if algorithm in {"AGE-MOEA-II-Lite", "Proposed-SA-BLEA-Lite"}:
            base_mutation *= 1.5
        if algorithm == "Proposed-SA-BLEA-Lite" and problem.dimension >= 20:
            base_mutation *= 1.25
        diagnostics.append(
            {
                "generation": _generation,
                "run": run_index,
                "unique_assignments": metrics["unique_assignments"],
                "archive_size": len(archive) if algorithm == "Proposed-SA-BLEA-Lite" and enhanced else 0,
                "mutation_rate": base_mutation,
                "proxy_prescreen_count": proxy_prescreen_count,
                "physical_eval_count": physical_eval_count,
                "robust_feasible_ratio": metrics["robust_feasible_ratio"],
                "avg_robust_penalty": metrics["avg_robust_penalty"],
                "boundary_CVR_estimate": metrics["boundary_CVR_estimate"],
            }
        )
        if _generation == generations:
            break
        if algorithm == "Proposed-SA-BLEA-Lite" and enhanced:
            unique_assignments = len({tuple(individual.assignment) for individual in population})
            mutation_rate = 1.0 / problem.dimension * 1.5 * 1.25
            if unique_assignments < max(3, population_size // 4):
                mutation_rate *= 2.5
            children, proxy_count = proposed_proxy_offspring(
                population,
                population_size,
                problem.dimension,
                rng,
                proxy_metrics,
                mutation_rate,
                proxy_candidates_per_parent,
            )
            proxy_prescreen_count += proxy_count
            if _generation > 0 and _generation % 5 == 0:
                injection_count = max(2, population_size // 10)
                children[:injection_count] = [
                    Individual(boundary_aware_assignment(proxy_metrics, rng))
                    for _ in range(injection_count)
                ]
        else:
            children = offspring_population(algorithm, population, population_size, problem.dimension, rng)
        physical_eval_count += evaluate_population(problem, children, robust_context)
        combined = population + children
        if algorithm == "Proposed-SA-BLEA-Lite" and enhanced:
            archive = robust_archive_select([*archive, *combined], archive_size)
            population = select_diverse_population(archive, population_size, rng)
        else:
            population = select_by_algorithm(algorithm, combined, population_size, rng, enhanced)
    return fronts_by_generation, time.perf_counter() - start, diagnostics


def summarize_raw(raw_rows: list[dict], generations: int) -> tuple[list[dict], list[dict]]:
    summary_rows = []
    final_rows = []
    for algorithm in ALGORITHMS:
        algorithm_rows = [row for row in raw_rows if row["algorithm"] == algorithm]
        for generation in range(generations + 1):
            rows = [row for row in algorithm_rows if int(row["generation"]) == generation]
            summary_rows.append(
                {
                    "algorithm": algorithm,
                    "generation": generation,
                    "HV_mean": float(np.mean([float(row["HV"]) for row in rows])),
                    "HV_std": float(np.std([float(row["HV"]) for row in rows])),
                    "IGD_mean": float(np.mean([float(row["IGD"]) for row in rows])),
                    "IGD_std": float(np.std([float(row["IGD"]) for row in rows])),
                    "feasible_ratio_mean": float(np.mean([float(row["feasible_ratio"]) for row in rows])),
                    "feasible_ratio_std": float(np.std([float(row["feasible_ratio"]) for row in rows])),
                    "robust_feasible_ratio_mean": float(
                        np.mean([float(row["robust_feasible_ratio"]) for row in rows])
                    ),
                    "robust_feasible_ratio_std": float(
                        np.std([float(row["robust_feasible_ratio"]) for row in rows])
                    ),
                    "avg_robust_penalty_mean": float(
                        np.mean([float(row["avg_robust_penalty"]) for row in rows])
                    ),
                    "avg_robust_penalty_std": float(
                        np.std([float(row["avg_robust_penalty"]) for row in rows])
                    ),
                    "boundary_CVR_estimate_mean": float(
                        np.mean([float(row["boundary_CVR_estimate"]) for row in rows])
                    ),
                    "boundary_CVR_estimate_std": float(
                        np.std([float(row["boundary_CVR_estimate"]) for row in rows])
                    ),
                    "unique_assignments_mean": float(
                        np.mean([float(row["unique_assignments"]) for row in rows])
                    ),
                    "unique_assignments_std": float(
                        np.std([float(row["unique_assignments"]) for row in rows])
                    ),
                }
            )
        final_generation_rows = [row for row in algorithm_rows if int(row["generation"]) == generations]
        final_rows.append(
            {
                "algorithm": algorithm,
                "final_HV_mean": float(np.mean([float(row["HV"]) for row in final_generation_rows])),
                "final_HV_std": float(np.std([float(row["HV"]) for row in final_generation_rows])),
                "final_IGD_mean": float(np.mean([float(row["IGD"]) for row in final_generation_rows])),
                "final_IGD_std": float(np.std([float(row["IGD"]) for row in final_generation_rows])),
                "final_feasible_ratio_mean": float(
                    np.mean([float(row["feasible_ratio"]) for row in final_generation_rows])
                ),
                "final_best_delay_mean": float(np.mean([float(row["best_delay"]) for row in final_generation_rows])),
                "final_best_energy_mean": float(np.mean([float(row["best_energy"]) for row in final_generation_rows])),
                "final_best_penalty_mean": float(
                    np.mean([float(row["best_penalty"]) for row in final_generation_rows])
                ),
                "final_robust_feasible_ratio_mean": float(
                    np.mean([float(row["robust_feasible_ratio"]) for row in final_generation_rows])
                ),
                "final_avg_robust_penalty_mean": float(
                    np.mean([float(row["avg_robust_penalty"]) for row in final_generation_rows])
                ),
                "final_boundary_CVR_estimate_mean": float(
                    np.mean([float(row["boundary_CVR_estimate"]) for row in final_generation_rows])
                ),
                "final_unique_assignments_mean": float(
                    np.mean([float(row["unique_assignments"]) for row in final_generation_rows])
                ),
                "avg_proxy_prescreen_count": float(
                    np.mean([float(row["proxy_prescreen_count"]) for row in final_generation_rows])
                ),
                "avg_physical_eval_count": float(
                    np.mean([float(row["physical_eval_count"]) for row in final_generation_rows])
                ),
                "avg_runtime_s": float(np.mean([float(row["runtime_s"]) for row in final_generation_rows])),
            }
        )
    return summary_rows, final_rows


def save_convergence_plot(
    path: Path,
    summary_rows: list[dict],
    metric: str,
    title: str,
    ylabel: str,
) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for algorithm in ALGORITHMS:
        rows = [row for row in summary_rows if row["algorithm"] == algorithm]
        x = np.array([int(row["generation"]) for row in rows])
        mean = np.array([float(row[f"{metric}_mean"]) for row in rows])
        std = np.array([float(row[f"{metric}_std"]) for row in rows])
        ax.plot(x, mean, label=algorithm)
        ax.fill_between(x, np.maximum(mean - std, 0.0), mean + std, alpha=0.14)
    ax.set_title(title)
    ax.set_xlabel("Generation")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_final_bar(path: Path, final_rows: list[dict]) -> None:
    labels = [row["algorithm"] for row in final_rows]
    hv = np.array([float(row["final_HV_mean"]) for row in final_rows])
    igd_values = np.array([float(row["final_IGD_mean"]) for row in final_rows])
    x = np.arange(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(x - width / 2, hv, width, label="Final HV")
    ax.bar(x + width / 2, igd_values, width, label="Final IGD")
    ax.set_title("Final HV/IGD Comparison")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("Metric value")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def stability_final_rows(final_rows: list[dict]) -> list[dict]:
    rows = []
    for row in final_rows:
        rows.append(
            {
                "algorithm": row["algorithm"],
                "final_HV_mean": row["final_HV_mean"],
                "final_HV_std": row["final_HV_std"],
                "final_IGD_mean": row["final_IGD_mean"],
                "final_IGD_std": row["final_IGD_std"],
                "robust_feasible_ratio_mean": row["final_robust_feasible_ratio_mean"],
                "boundary_CVR_mean": row["final_boundary_CVR_estimate_mean"],
                "unique_assignments_mean": row["final_unique_assignments_mean"],
            }
        )
    return rows


def run_exp12(
    runs: int = 5,
    population_size: int = 30,
    generations: int = 20,
    task_count: int = 8,
    seed: int = 42,
    enhanced: bool = False,
    lambda_T: float = 1.0,
    lambda_E: float = 1.0,
    boundary_samples: int = 8,
    proxy_candidates_per_parent: int = 3,
    archive_size: int = 60,
    use_enhanced_defaults: bool = True,
    raw_path: str | Path = "outputs/tables/exp12_hv_igd_raw.csv",
    summary_path: str | Path = "outputs/tables/exp12_hv_igd_summary.csv",
    final_path: str | Path = "outputs/tables/exp12_final_algorithm_comparison.csv",
    figure_dir: str | Path = "outputs/figures",
    enhanced_config_path: str | Path = "outputs/tables/exp12_enhanced_config.csv",
    proposed_diagnostics_path: str | Path = "outputs/tables/exp12_proposed_diagnostics.csv",
    stability_final_path: str | Path | None = None,
    stability_summary_path: str | Path | None = None,
) -> list[dict]:
    if enhanced and use_enhanced_defaults:
        population_size = 40
        generations = 30
        task_count = 20
    problem = SchedulingProblem.random(task_count, np.random.default_rng(seed))
    robust_context = None
    exp11_elites: list[list[int]] = []
    if enhanced:
        robust_context = {
            "lambda_T": lambda_T,
            "lambda_E": lambda_E,
            "boundary_xi": boundary_vectors(
                task_count,
                boundary_samples,
                np.random.default_rng(seed + 7000),
                problem.perturbation_bound,
            ),
        }
        exp11_elites = load_exp11_elites(task_count)
        write_rows(
            enhanced_config_path,
            [
                {
                    "enhanced": True,
                    "num_tasks": task_count,
                    "runs": runs,
                    "population_size": population_size,
                    "generations": generations,
                    "lambda_T": lambda_T,
                    "lambda_E": lambda_E,
                    "boundary_samples": boundary_samples,
                    "proxy_candidates_per_parent": proxy_candidates_per_parent,
                    "archive_size": archive_size,
                }
            ],
            ENHANCED_CONFIG_FIELDS,
        )
    all_fronts: dict[tuple[str, int, int], list[tuple[float, float, float]]] = {}
    runtimes: dict[tuple[str, int], float] = {}
    run_diagnostics: dict[tuple[str, int], list[dict]] = {}
    proposed_diagnostics = []
    final_points = []

    for algorithm_index, algorithm in enumerate(ALGORITHMS):
        for run_index in range(runs):
            fronts, runtime_s, diagnostics = run_algorithm(
                algorithm,
                problem,
                run_index,
                population_size,
                generations,
                seed + 1000 * algorithm_index + run_index,
                robust_context,
                enhanced,
                exp11_elites if algorithm == "Proposed-SA-BLEA-Lite" else None,
                proxy_candidates_per_parent,
                archive_size,
            )
            runtimes[(algorithm, run_index)] = runtime_s
            run_diagnostics[(algorithm, run_index)] = diagnostics
            if algorithm == "Proposed-SA-BLEA-Lite":
                proposed_diagnostics.extend(diagnostics)
            for generation, front in enumerate(fronts):
                all_fronts[(algorithm, run_index, generation)] = front
            final_points.extend(fronts[-1])

    final_array = np.array(final_points, dtype=float)
    reference_indices = non_dominated_indices([tuple(point) for point in final_array])
    reference_front = final_array[reference_indices]
    all_points = np.array([point for front in all_fronts.values() for point in front], dtype=float)
    low = all_points.min(axis=0)
    high = all_points.max(axis=0)
    reference_point = high + 0.15 * np.maximum(high - low, 1.0)

    raw_rows = []
    for algorithm in ALGORITHMS:
        for run_index in range(runs):
            runtime_s = runtimes[(algorithm, run_index)]
            for generation in range(generations + 1):
                front = np.array(all_fronts[(algorithm, run_index, generation)], dtype=float)
                metrics = generation_metrics([Individual([], tuple(point)) for point in front])
                diagnostics = run_diagnostics.get((algorithm, run_index), [])
                diagnostic_row = next(
                    (row for row in diagnostics if int(row["generation"]) == generation),
                    {},
                )
                raw_rows.append(
                    {
                        "algorithm": algorithm,
                        "run": run_index,
                        "generation": generation,
                        "HV": approximate_hv(front, reference_point, low),
                        "IGD": igd(front, reference_front, low, reference_point),
                        **metrics,
                        "robust_feasible_ratio": diagnostic_row.get(
                            "robust_feasible_ratio", metrics["robust_feasible_ratio"]
                        ),
                        "avg_robust_penalty": diagnostic_row.get(
                            "avg_robust_penalty", metrics["avg_robust_penalty"]
                        ),
                        "boundary_CVR_estimate": diagnostic_row.get(
                            "boundary_CVR_estimate", metrics["boundary_CVR_estimate"]
                        ),
                        "unique_assignments": diagnostic_row.get(
                            "unique_assignments", metrics["unique_assignments"]
                        ),
                        "proxy_prescreen_count": diagnostic_row.get("proxy_prescreen_count", 0),
                        "physical_eval_count": diagnostic_row.get("physical_eval_count", 0),
                        "runtime_s": runtime_s,
                    }
                )

    summary_rows, final_rows = summarize_raw(raw_rows, generations)
    write_rows(raw_path, raw_rows, [*RAW_FIELDS, "runtime_s"])
    write_rows(summary_path, summary_rows, SUMMARY_FIELDS)
    write_rows(final_path, final_rows, FINAL_FIELDS)
    if stability_summary_path is not None:
        write_rows(stability_summary_path, summary_rows, SUMMARY_FIELDS)
    if stability_final_path is not None:
        write_rows(stability_final_path, stability_final_rows(final_rows), STABILITY_FINAL_FIELDS)
    if enhanced:
        write_rows(proposed_diagnostics_path, proposed_diagnostics, PROPOSED_DIAGNOSTIC_FIELDS)

    figure_output = Path(figure_dir)
    figure_output.mkdir(parents=True, exist_ok=True)
    save_convergence_plot(
        figure_output / "exp12_hv_convergence.png",
        summary_rows,
        "HV",
        "HV Convergence (approximate reference point)",
        "HV",
    )
    save_convergence_plot(
        figure_output / "exp12_igd_convergence.png",
        summary_rows,
        "IGD",
        "IGD Convergence (approximate reference front)",
        "IGD",
    )
    save_final_bar(figure_output / "exp12_final_hv_igd_bar.png", final_rows)
    return final_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Exp-12 HV/IGD convergence statistics")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--population", type=int, default=30)
    parser.add_argument("--generations", type=int, default=20)
    parser.add_argument("--tasks", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--enhanced", action="store_true")
    parser.add_argument("--stability", action="store_true")
    parser.add_argument("--lambda-T", type=float, default=1.0)
    parser.add_argument("--lambda-E", type=float, default=1.0)
    parser.add_argument("--boundary-samples", type=int, default=8)
    parser.add_argument("--proxy-candidates-per-parent", type=int, default=3)
    parser.add_argument("--archive-size", type=int, default=60)
    parser.add_argument("--raw-output", default="outputs/tables/exp12_hv_igd_raw.csv")
    parser.add_argument("--summary-output", default="outputs/tables/exp12_hv_igd_summary.csv")
    parser.add_argument("--final-output", default="outputs/tables/exp12_final_algorithm_comparison.csv")
    parser.add_argument("--figure-dir", default="outputs/figures")
    parser.add_argument("--enhanced-config-output", default="outputs/tables/exp12_enhanced_config.csv")
    parser.add_argument("--proposed-diagnostics-output", default="outputs/tables/exp12_proposed_diagnostics.csv")
    parser.add_argument("--stability-final-output", default="outputs/tables/exp12_stability_final_comparison.csv")
    parser.add_argument("--stability-summary-output", default="outputs/tables/exp12_stability_summary.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    stability_mode = args.stability or (args.enhanced and args.runs >= 10)
    summary_path = args.stability_summary_output if stability_mode else args.summary_output
    final_path = args.stability_final_output if stability_mode else args.final_output
    rows = run_exp12(
        runs=args.runs,
        population_size=args.population,
        generations=args.generations,
        task_count=args.tasks,
        seed=args.seed,
        enhanced=args.enhanced,
        lambda_T=args.lambda_T,
        lambda_E=args.lambda_E,
        boundary_samples=args.boundary_samples,
        proxy_candidates_per_parent=args.proxy_candidates_per_parent,
        archive_size=args.archive_size,
        raw_path=args.raw_output,
        summary_path=summary_path,
        final_path=final_path,
        figure_dir=args.figure_dir,
        enhanced_config_path=args.enhanced_config_output,
        proposed_diagnostics_path=args.proposed_diagnostics_output,
        stability_final_path=args.stability_final_output if stability_mode else None,
        stability_summary_path=args.stability_summary_output if stability_mode else None,
    )
    for row in rows:
        print(
            f"{row['algorithm']}: final_HV={float(row['final_HV_mean']):.4f}, "
            f"final_IGD={float(row['final_IGD_mean']):.4f}"
        )


if __name__ == "__main__":
    main()
