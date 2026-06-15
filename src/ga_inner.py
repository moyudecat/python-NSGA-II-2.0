"""A compact genetic algorithm for the lower-level scheduling problem."""

from __future__ import annotations

import numpy as np

from .problem import SchedulingProblem


class InnerGA:
    def __init__(self, problem: SchedulingProblem, population_size: int = 20, generations: int = 20):
        self.problem = problem
        self.population_size = population_size
        self.generations = generations

    def solve(self, xi: np.ndarray, rng: np.random.Generator) -> tuple[list[int], dict[str, float]]:
        population = [rng.permutation(self.problem.dimension).tolist() for _ in range(self.population_size)]
        for _ in range(self.generations):
            ranked = sorted(population, key=lambda x: self._score(x, xi))
            next_population = ranked[:2]
            while len(next_population) < self.population_size:
                parent_a = self._tournament(population, xi, rng)
                parent_b = self._tournament(population, xi, rng)
                child = self._order_crossover(parent_a, parent_b, rng)
                if rng.random() < 0.25:
                    i, j = rng.choice(self.problem.dimension, 2, replace=False)
                    child[i], child[j] = child[j], child[i]
                next_population.append(child)
            population = next_population

        best = min(population, key=lambda x: self._score(x, xi))
        return best, self.problem.physical_evaluate(best, xi)

    def _score(self, schedule: list[int], xi: np.ndarray) -> float:
        metrics = self.problem.physical_evaluate(schedule, xi)
        return metrics["makespan"] + 0.25 * metrics["tardiness"]

    def _tournament(self, population: list[list[int]], xi: np.ndarray, rng: np.random.Generator) -> list[int]:
        a, b = rng.choice(len(population), 2, replace=False)
        return population[a] if self._score(population[a], xi) < self._score(population[b], xi) else population[b]

    @staticmethod
    def _order_crossover(a: list[int], b: list[int], rng: np.random.Generator) -> list[int]:
        left, right = sorted(rng.choice(len(a), 2, replace=False))
        child: list[int | None] = [None] * len(a)
        child[left:right] = a[left:right]
        remaining = [value for value in b if value not in child]
        positions = [i for i, value in enumerate(child) if value is None]
        for position, value in zip(positions, remaining):
            child[position] = value
        return [int(value) for value in child]
