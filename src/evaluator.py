"""Connect perturbations, lower-level scheduling, and model comparison."""

from __future__ import annotations

import numpy as np

from .ga_inner import InnerGA
from .metrics import prediction_errors
from .problem import SchedulingProblem


class BaselineSurrogate:
    """A simple proxy that ignores exact setup transitions."""

    def __init__(self, problem: SchedulingProblem):
        self.problem = problem

    def predict(self, schedule: list[int], xi: np.ndarray) -> dict[str, float]:
        durations = np.array([task.duration for task in self.problem.tasks]) * (1.0 + xi)
        powers = np.array([task.power for task in self.problem.tasks])
        average_setup = 0.15 * max(0, len(schedule) - 1)
        return {
            "makespan": float(durations.sum() + average_setup),
            "energy": float(np.dot(durations, powers) + 0.2 * average_setup),
        }


class ScheduleEvaluator:
    def __init__(
        self,
        problem: SchedulingProblem,
        inner_population: int = 20,
        inner_generations: int = 20,
    ):
        self.problem = problem
        self.inner_ga = InnerGA(problem, inner_population, inner_generations)
        self.surrogate = BaselineSurrogate(problem)

    def evaluate(self, xi: np.ndarray, rng: np.random.Generator) -> dict:
        xi = self.problem.clip_perturbation(xi)
        schedule, physical = self.inner_ga.solve(xi, rng)
        surrogate = self.surrogate.predict(schedule, xi)
        errors = prediction_errors(physical["makespan"], surrogate["makespan"])
        return {
            "xi": xi.tolist(),
            "schedule": schedule,
            "physical": physical,
            "surrogate": surrogate,
            **errors,
            "objectives": [physical["makespan"], -errors["absolute_error"]],
        }
