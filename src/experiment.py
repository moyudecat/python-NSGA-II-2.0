"""High-level experiment construction, execution, and reporting."""

from __future__ import annotations

from .config import ExperimentConfig
from .evaluator import ScheduleEvaluator
from .metrics import summarize_front
from .nsga2 import NSGA2
from .problem import SchedulingProblem
from .utils import save_json, set_seed


def run_experiment(config: ExperimentConfig) -> dict:
    config.validate()
    task_rng = set_seed(config.seed)
    problem = SchedulingProblem.random(
        config.task_count,
        task_rng,
        perturbation_bound=config.perturbation_bound,
    )
    evaluator = ScheduleEvaluator(
        problem,
        inner_population=config.inner_population,
        inner_generations=config.inner_generations,
    )
    optimizer = NSGA2(
        evaluator,
        population_size=config.outer_population,
        generations=config.outer_generations,
        seed=config.seed,
    )
    result = optimizer.run()
    result["config"] = config.as_dict()
    result["summary"] = summarize_front(result["pareto_front"])
    save_json(config.output_path, result)
    return result


def print_summary(result: dict, output_path: str) -> None:
    front = result["pareto_front"]
    selected = max(front, key=lambda item: item["absolute_error"])
    print(f"Tasks: {len(result['tasks'])}")
    print(f"Pareto solutions: {len(front)}")
    print(f"Selected xi: {selected['xi']}")
    print(f"Schedule x: {selected['schedule']}")
    print(f"Physical makespan: {selected['physical']['makespan']:.3f}")
    print(f"Surrogate makespan: {selected['surrogate']['makespan']:.3f}")
    print(f"Absolute error: {selected['absolute_error']:.3f}")
    print(f"Full result: {output_path}")
