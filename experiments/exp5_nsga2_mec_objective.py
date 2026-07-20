"""Exp-5: optimize MEC assignments with a small binary NSGA-II loop."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.problem import SchedulingProblem


POPULATION_FIELDS = [
    "generation",
    "individual_id",
    "assignment",
    "objective_delay",
    "objective_energy",
    "objective_penalty",
    "qos_satisfaction_rate",
    "total_qos_violation_s",
]
PARETO_FIELDS = [
    "solution_id",
    "assignment",
    "objective_delay",
    "objective_energy",
    "objective_penalty",
    "qos_satisfaction_rate",
    "total_delay_s",
    "total_energy_j",
    "total_qos_violation_s",
]
SUMMARY_FIELDS = [
    "num_generations",
    "population_size",
    "num_pareto_solutions",
    "best_delay",
    "best_energy",
    "best_penalty",
    "best_qos_satisfaction_rate",
    "avg_qos_satisfaction_rate",
]
CONVERGENCE_FIELDS = [
    "generation",
    "unique_assignments",
    "best_delay",
    "best_energy",
    "best_penalty",
    "avg_penalty",
    "best_qos_satisfaction_rate",
    "avg_qos_satisfaction_rate",
]


@dataclass
class MecIndividual:
    assignment: list[int]
    summary: dict | None = None
    rank: int = 0
    crowding: float = 0.0

    @property
    def objectives(self) -> tuple[float, float, float]:
        assert self.summary is not None
        return (
            float(self.summary["objective_delay"]),
            float(self.summary["objective_energy"]),
            float(self.summary["objective_penalty"]),
        )


def dominates(a: MecIndividual, b: MecIndividual) -> bool:
    return all(x <= y for x, y in zip(a.objectives, b.objectives)) and any(
        x < y for x, y in zip(a.objectives, b.objectives)
    )


def non_dominated_sort(population: list[MecIndividual]) -> list[list[MecIndividual]]:
    dominates_list: list[list[int]] = [[] for _ in population]
    dominated_count = [0] * len(population)
    fronts: list[list[int]] = [[]]
    for i, candidate in enumerate(population):
        for j, other in enumerate(population):
            if i == j:
                continue
            if dominates(candidate, other):
                dominates_list[i].append(j)
            elif dominates(other, candidate):
                dominated_count[i] += 1
        if dominated_count[i] == 0:
            fronts[0].append(i)

    level = 0
    while fronts[level]:
        next_front: list[int] = []
        for i in fronts[level]:
            for j in dominates_list[i]:
                dominated_count[j] -= 1
                if dominated_count[j] == 0:
                    next_front.append(j)
        level += 1
        fronts.append(next_front)
    return [[population[i] for i in front] for front in fronts[:-1]]


def assign_crowding(front: list[MecIndividual]) -> None:
    if not front:
        return
    for individual in front:
        individual.crowding = 0.0
    for objective_index in range(3):
        front.sort(key=lambda item: item.objectives[objective_index])
        front[0].crowding = front[-1].crowding = float("inf")
        low = front[0].objectives[objective_index]
        high = front[-1].objectives[objective_index]
        if high == low:
            continue
        for i in range(1, len(front) - 1):
            front[i].crowding += (
                front[i + 1].objectives[objective_index]
                - front[i - 1].objectives[objective_index]
            ) / (high - low)


def assign_rank_and_crowding(population: list[MecIndividual]) -> list[list[MecIndividual]]:
    fronts = non_dominated_sort(population)
    for rank, front in enumerate(fronts):
        for individual in front:
            individual.rank = rank
        assign_crowding(front)
    return fronts


def evaluate_population(
    problem: SchedulingProblem,
    population: list[MecIndividual],
    xi: np.ndarray,
) -> None:
    for individual in population:
        _, summary = problem.evaluate_mec_solution(individual.assignment, xi)
        individual.summary = summary


def tournament(population: list[MecIndividual], rng: np.random.Generator) -> MecIndividual:
    i, j = rng.choice(len(population), 2, replace=False)
    a, b = population[i], population[j]
    return a if (a.rank, -a.crowding) < (b.rank, -b.crowding) else b


def make_child(
    parent_a: MecIndividual,
    parent_b: MecIndividual,
    rng: np.random.Generator,
    mutation_rate: float,
) -> MecIndividual:
    size = len(parent_a.assignment)
    cut = int(rng.integers(1, size)) if size > 1 else 1
    child = parent_a.assignment[:cut] + parent_b.assignment[cut:]
    for i in range(size):
        if rng.random() < mutation_rate:
            child[i] = 1 - child[i]
    return MecIndividual(child)


def select_next_generation(combined: list[MecIndividual], population_size: int) -> list[MecIndividual]:
    fronts = assign_rank_and_crowding(combined)
    selected: list[MecIndividual] = []
    for front in fronts:
        if len(selected) + len(front) <= population_size:
            selected.extend(front)
        else:
            remaining = population_size - len(selected)
            selected.extend(sorted(front, key=lambda item: item.crowding, reverse=True)[:remaining])
            break
    return selected


def population_rows(generation: int, population: list[MecIndividual]) -> list[dict]:
    rows = []
    for individual_id, individual in enumerate(population):
        assert individual.summary is not None
        rows.append(
            {
                "generation": generation,
                "individual_id": individual_id,
                "assignment": json.dumps(individual.assignment),
                "objective_delay": individual.summary["objective_delay"],
                "objective_energy": individual.summary["objective_energy"],
                "objective_penalty": individual.summary["objective_penalty"],
                "qos_satisfaction_rate": individual.summary["qos_satisfaction_rate"],
                "total_qos_violation_s": individual.summary["total_qos_violation_s"],
            }
        )
    return rows


def convergence_row(generation: int, population: list[MecIndividual]) -> dict:
    summaries = [individual.summary for individual in population]
    assert all(summary is not None for summary in summaries)
    penalties = [float(summary["objective_penalty"]) for summary in summaries if summary is not None]
    qos_values = [float(summary["qos_satisfaction_rate"]) for summary in summaries if summary is not None]
    return {
        "generation": generation,
        "unique_assignments": len({tuple(individual.assignment) for individual in population}),
        "best_delay": min(float(summary["objective_delay"]) for summary in summaries if summary is not None),
        "best_energy": min(float(summary["objective_energy"]) for summary in summaries if summary is not None),
        "best_penalty": min(penalties),
        "avg_penalty": float(np.mean(penalties)),
        "best_qos_satisfaction_rate": max(qos_values),
        "avg_qos_satisfaction_rate": float(np.mean(qos_values)),
    }


def dedupe_pareto(pareto: list[MecIndividual]) -> list[MecIndividual]:
    unique: list[MecIndividual] = []
    seen: set[tuple] = set()
    for individual in pareto:
        key = (
            tuple(individual.assignment),
            *(round(value, 10) for value in individual.objectives),
        )
        if key not in seen:
            seen.add(key)
            unique.append(individual)
    return unique


def run_nsga2_mec(
    generations: int,
    population_size: int,
    task_count: int,
    seed: int,
) -> tuple[list[dict], list[dict], list[dict], dict]:
    if generations < 1:
        raise ValueError("generations must be positive")
    if population_size < 4:
        raise ValueError("population_size must be at least 4")

    rng = np.random.default_rng(seed)
    problem = SchedulingProblem.random(task_count, rng)
    xi = problem.sample_perturbation(rng)
    mutation_rate = 1.0 / task_count
    population = [
        MecIndividual(rng.integers(0, 2, problem.dimension).tolist())
        for _ in range(population_size)
    ]
    evaluate_population(problem, population, xi)

    rows = population_rows(0, population)
    convergence_rows = [convergence_row(0, population)]
    for generation in range(1, generations + 1):
        assign_rank_and_crowding(population)
        offspring = []
        while len(offspring) < population_size:
            parent_a = tournament(population, rng)
            parent_b = tournament(population, rng)
            offspring.append(make_child(parent_a, parent_b, rng, mutation_rate))
        evaluate_population(problem, offspring, xi)
        population = select_next_generation(population + offspring, population_size)
        rows.extend(population_rows(generation, population))
        convergence_rows.append(convergence_row(generation, population))

    pareto = dedupe_pareto(assign_rank_and_crowding(population)[0])
    pareto_rows = []
    for solution_id, individual in enumerate(pareto):
        assert individual.summary is not None
        pareto_rows.append(
            {
                "solution_id": solution_id,
                "assignment": json.dumps(individual.assignment),
                "objective_delay": individual.summary["objective_delay"],
                "objective_energy": individual.summary["objective_energy"],
                "objective_penalty": individual.summary["objective_penalty"],
                "qos_satisfaction_rate": individual.summary["qos_satisfaction_rate"],
                "total_delay_s": individual.summary["total_delay_s"],
                "total_energy_j": individual.summary["total_energy_j"],
                "total_qos_violation_s": individual.summary["total_qos_violation_s"],
            }
        )

    qos_values = [float(row["qos_satisfaction_rate"]) for row in pareto_rows]
    summary = {
        "num_generations": generations,
        "population_size": population_size,
        "num_pareto_solutions": len(pareto_rows),
        "best_delay": min(float(row["objective_delay"]) for row in pareto_rows),
        "best_energy": min(float(row["objective_energy"]) for row in pareto_rows),
        "best_penalty": min(float(row["objective_penalty"]) for row in pareto_rows),
        "best_qos_satisfaction_rate": max(qos_values),
        "avg_qos_satisfaction_rate": float(np.mean(qos_values)),
    }
    return rows, pareto_rows, convergence_rows, summary


def run_exp5(
    generations: int = 10,
    population_size: int = 20,
    task_count: int = 8,
    seed: int = 42,
    population_path: str | Path = "outputs/tables/exp5_nsga2_mec_population.csv",
    pareto_path: str | Path = "outputs/tables/exp5_nsga2_mec_pareto.csv",
    convergence_path: str | Path = "outputs/tables/exp5_nsga2_mec_convergence.csv",
    summary_path: str | Path = "outputs/tables/exp5_nsga2_mec_summary.csv",
) -> dict:
    population_rows_data, pareto_rows, convergence_rows, summary = run_nsga2_mec(
        generations=generations,
        population_size=population_size,
        task_count=task_count,
        seed=seed,
    )
    population_output = Path(population_path)
    pareto_output = Path(pareto_path)
    convergence_output = Path(convergence_path)
    summary_output = Path(summary_path)
    population_output.parent.mkdir(parents=True, exist_ok=True)
    pareto_output.parent.mkdir(parents=True, exist_ok=True)
    convergence_output.parent.mkdir(parents=True, exist_ok=True)
    summary_output.parent.mkdir(parents=True, exist_ok=True)

    with population_output.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=POPULATION_FIELDS)
        writer.writeheader()
        writer.writerows(population_rows_data)

    with pareto_output.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=PARETO_FIELDS)
        writer.writeheader()
        writer.writerows(pareto_rows)

    with convergence_output.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=CONVERGENCE_FIELDS)
        writer.writeheader()
        writer.writerows(convergence_rows)

    with summary_output.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerow(summary)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Exp-5 NSGA-II MEC objective optimization")
    parser.add_argument("--generations", type=int, default=10)
    parser.add_argument("--population", type=int, default=20)
    parser.add_argument("--tasks", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--population-output", default="outputs/tables/exp5_nsga2_mec_population.csv")
    parser.add_argument("--pareto-output", default="outputs/tables/exp5_nsga2_mec_pareto.csv")
    parser.add_argument("--convergence-output", default="outputs/tables/exp5_nsga2_mec_convergence.csv")
    parser.add_argument("--summary-output", default="outputs/tables/exp5_nsga2_mec_summary.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = run_exp5(
        generations=args.generations,
        population_size=args.population,
        task_count=args.tasks,
        seed=args.seed,
        population_path=args.population_output,
        pareto_path=args.pareto_output,
        convergence_path=args.convergence_output,
        summary_path=args.summary_output,
    )
    print(f"Finished Exp-5 with {summary['num_pareto_solutions']} Pareto solutions")
    print(f"Best delay: {summary['best_delay']:.6f}")
    print(f"Best energy: {summary['best_energy']:.6f}")
    print(f"Best penalty: {summary['best_penalty']:.6f}")


if __name__ == "__main__":
    main()
