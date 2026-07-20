"""Connect perturbations, lower-level scheduling, and model comparison."""

from __future__ import annotations

import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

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


class MLPSurrogate:
    """A lightweight trained surrogate for MEC total delay and energy."""

    def __init__(
        self,
        problem: SchedulingProblem,
        hidden_layer_sizes: tuple[int, ...] = (64, 32),
        max_iter: int = 300,
        random_state: int = 42,
    ):
        self.problem = problem
        self.x_scaler = StandardScaler()
        self.y_scaler = StandardScaler()
        self.model = MLPRegressor(
            hidden_layer_sizes=hidden_layer_sizes,
            activation="relu",
            early_stopping=True,
            max_iter=max_iter,
            random_state=random_state,
        )

    def features(self, offloading: list[int], xi: np.ndarray) -> np.ndarray:
        xi = self.problem.clip_perturbation(xi)
        task_features = []
        for task in self.problem.tasks:
            task_features.extend(
                [
                    task.input_mb,
                    task.output_mb,
                    task.cpu_cycles_g,
                    task.service_size_mb,
                    task.qos_deadline_s,
                    task.local_cpu_ghz,
                ]
            )
        return np.array([*offloading, *xi.tolist(), *task_features], dtype=float)

    def fit(
        self,
        offloadings: list[list[int]],
        perturbations: list[np.ndarray],
        targets: np.ndarray,
    ) -> None:
        x = np.array(
            [self.features(offloading, xi) for offloading, xi in zip(offloadings, perturbations)],
            dtype=float,
        )
        y = np.asarray(targets, dtype=float)
        x_scaled = self.x_scaler.fit_transform(x)
        y_scaled = self.y_scaler.fit_transform(y)
        self.model.fit(x_scaled, y_scaled)

    def predict(self, offloading: list[int], xi: np.ndarray) -> dict[str, float]:
        x = self.features(offloading, xi).reshape(1, -1)
        y_scaled = self.model.predict(self.x_scaler.transform(x))
        delay, energy = self.y_scaler.inverse_transform(y_scaled)[0]
        return {
            "total_delay": float(max(delay, 0.0)),
            "total_energy": float(max(energy, 0.0)),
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
