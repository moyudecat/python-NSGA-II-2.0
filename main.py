"""Command-line entry point for the bilevel NSGA-II experiment."""

from __future__ import annotations

import argparse

from src.config import ExperimentConfig
from src.experiment import print_summary, run_experiment


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Bilevel NSGA-II scheduling experiment")
    parser.add_argument("--config", default="configs/default.json")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--tasks", type=int)
    parser.add_argument("--population", type=int)
    parser.add_argument("--generations", type=int)
    parser.add_argument("--output")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = ExperimentConfig.from_json(args.config)
    config = config.with_overrides(
        seed=args.seed,
        task_count=args.tasks,
        outer_population=args.population,
        outer_generations=args.generations,
        output_path=args.output,
    )
    result = run_experiment(config)
    print_summary(result, config.output_path)


if __name__ == "__main__":
    main()
