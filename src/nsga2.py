"""Small NSGA-II implementation for searching duration perturbations."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .evaluator import ScheduleEvaluator


@dataclass
class Individual:
    genes: np.ndarray
    result: dict | None = None
    rank: int = 0
    crowding: float = 0.0

    @property
    def objectives(self) -> list[float]:
        assert self.result is not None
        return self.result["objectives"]


class NSGA2:
    def __init__(self, evaluator: ScheduleEvaluator, population_size: int = 12, generations: int = 5, seed: int = 42):
        self.evaluator = evaluator
        self.population_size = max(4, population_size)
        self.generations = max(1, generations)
        self.rng = np.random.default_rng(seed)

    def run(self) -> dict:
        population = [self._new_individual() for _ in range(self.population_size)]
        self._evaluate(population)
        for _ in range(self.generations):
            self._assign_rank_and_crowding(population)
            offspring = [self._make_child(population) for _ in range(self.population_size)]
            self._evaluate(offspring)
            population = self._environmental_selection(population + offspring)

        fronts = self._assign_rank_and_crowding(population)
        return {
            "tasks": self.evaluator.problem.as_dict(),
            "population_size": self.population_size,
            "generations": self.generations,
            "pareto_front": [individual.result for individual in fronts[0]],
        }

    def _new_individual(self) -> Individual:
        return Individual(self.evaluator.problem.sample_perturbation(self.rng))

    def _evaluate(self, population: list[Individual]) -> None:
        for individual in population:
            individual.result = self.evaluator.evaluate(individual.genes, self.rng)

    def _make_child(self, population: list[Individual]) -> Individual:
        a, b = self._tournament(population), self._tournament(population)
        alpha = self.rng.random(self.evaluator.problem.dimension)
        genes = alpha * a.genes + (1.0 - alpha) * b.genes
        if self.rng.random() < 0.4:
            genes += self.rng.normal(0.0, 0.04, genes.size)
        return Individual(self.evaluator.problem.clip_perturbation(genes))

    def _tournament(self, population: list[Individual]) -> Individual:
        i, j = self.rng.choice(len(population), 2, replace=False)
        a, b = population[i], population[j]
        return a if (a.rank, -a.crowding) < (b.rank, -b.crowding) else b

    def _environmental_selection(self, combined: list[Individual]) -> list[Individual]:
        fronts = self._assign_rank_and_crowding(combined)
        selected: list[Individual] = []
        for front in fronts:
            if len(selected) + len(front) <= self.population_size:
                selected.extend(front)
            else:
                remaining = self.population_size - len(selected)
                selected.extend(sorted(front, key=lambda x: x.crowding, reverse=True)[:remaining])
                break
        return selected

    def _assign_rank_and_crowding(self, population: list[Individual]) -> list[list[Individual]]:
        fronts = self._non_dominated_sort(population)
        for rank, front in enumerate(fronts):
            for individual in front:
                individual.rank = rank
            self._crowding_distance(front)
        return fronts

    @staticmethod
    def _dominates(a: Individual, b: Individual) -> bool:
        return all(x <= y for x, y in zip(a.objectives, b.objectives)) and any(
            x < y for x, y in zip(a.objectives, b.objectives)
        )

    def _non_dominated_sort(self, population: list[Individual]) -> list[list[Individual]]:
        dominates: list[list[int]] = [[] for _ in population]
        dominated_count = [0] * len(population)
        fronts: list[list[int]] = [[]]
        for i, candidate in enumerate(population):
            for j, other in enumerate(population):
                if i == j:
                    continue
                if self._dominates(candidate, other):
                    dominates[i].append(j)
                elif self._dominates(other, candidate):
                    dominated_count[i] += 1
            if dominated_count[i] == 0:
                fronts[0].append(i)
        level = 0
        while fronts[level]:
            next_front: list[int] = []
            for i in fronts[level]:
                for j in dominates[i]:
                    dominated_count[j] -= 1
                    if dominated_count[j] == 0:
                        next_front.append(j)
            level += 1
            fronts.append(next_front)
        return [[population[i] for i in front] for front in fronts[:-1]]

    @staticmethod
    def _crowding_distance(front: list[Individual]) -> None:
        if not front:
            return
        for individual in front:
            individual.crowding = 0.0
        for objective_index in range(len(front[0].objectives)):
            front.sort(key=lambda x: x.objectives[objective_index])
            front[0].crowding = front[-1].crowding = float("inf")
            low = front[0].objectives[objective_index]
            high = front[-1].objectives[objective_index]
            if high == low:
                continue
            for i in range(1, len(front) - 1):
                front[i].crowding += (
                    front[i + 1].objectives[objective_index] - front[i - 1].objectives[objective_index]
                ) / (high - low)
