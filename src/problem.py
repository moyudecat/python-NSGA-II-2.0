"""Task generation and the deterministic physical scheduling model."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class Task:
    task_id: int
    duration: float
    power: float
    due_date: float


class SchedulingProblem:
    """A small single-machine scheduling problem with uncertain durations."""

    def __init__(self, tasks: list[Task], perturbation_bound: float = 0.2):
        self.tasks = tasks
        self.perturbation_bound = perturbation_bound

    @classmethod
    def random(
        cls,
        task_count: int,
        rng: np.random.Generator,
        perturbation_bound: float = 0.2,
    ) -> "SchedulingProblem":
        durations = rng.uniform(2.0, 10.0, task_count)
        powers = rng.uniform(1.0, 5.0, task_count)
        due_dates = rng.uniform(0.45, 1.0, task_count) * durations.sum()
        tasks = [
            Task(i, float(durations[i]), float(powers[i]), float(due_dates[i]))
            for i in range(task_count)
        ]
        return cls(tasks, perturbation_bound)

    @property
    def dimension(self) -> int:
        return len(self.tasks)

    def sample_perturbation(self, rng: np.random.Generator) -> np.ndarray:
        bound = self.perturbation_bound
        return rng.uniform(-bound, bound, self.dimension)

    def clip_perturbation(self, xi: np.ndarray) -> np.ndarray:
        return np.clip(xi, -self.perturbation_bound, self.perturbation_bound)

    def physical_evaluate(self, schedule: list[int], xi: np.ndarray) -> dict[str, float]:
        """Evaluate a schedule, including sequence-dependent setup time."""
        elapsed = 0.0
        energy = 0.0
        tardiness = 0.0
        previous: int | None = None
        for task_id in schedule:
            task = self.tasks[task_id]
            duration = task.duration * (1.0 + float(xi[task_id]))
            setup = 0.0 if previous is None else 0.15 * abs(task_id - previous)
            elapsed += setup + duration
            energy += duration * task.power + 0.2 * setup
            tardiness += max(0.0, elapsed - task.due_date)
            previous = task_id
        return {"makespan": elapsed, "energy": energy, "tardiness": tardiness}

    def as_dict(self) -> list[dict[str, float | int]]:
        return [asdict(task) for task in self.tasks]
