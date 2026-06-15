"""Experiment configuration loading and validation."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path


@dataclass(frozen=True)
class ExperimentConfig:
    seed: int = 42
    task_count: int = 8
    perturbation_bound: float = 0.2
    outer_population: int = 12
    outer_generations: int = 5
    inner_population: int = 20
    inner_generations: int = 20
    output_path: str = "outputs/tables/result.json"

    @classmethod
    def from_json(cls, path: str | Path) -> "ExperimentConfig":
        config_path = Path(path)
        if not config_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_path}")
        data = json.loads(config_path.read_text(encoding="utf-8"))
        config = cls(**data)
        config.validate()
        return config

    def with_overrides(self, **values: object) -> "ExperimentConfig":
        supplied = {key: value for key, value in values.items() if value is not None}
        config = replace(self, **supplied)
        config.validate()
        return config

    def validate(self) -> None:
        if self.task_count < 2:
            raise ValueError("task_count must be at least 2")
        if self.perturbation_bound < 0 or self.perturbation_bound >= 1:
            raise ValueError("perturbation_bound must be in [0, 1)")
        if self.outer_population < 4 or self.inner_population < 4:
            raise ValueError("population sizes must be at least 4")
        if self.outer_generations < 1 or self.inner_generations < 1:
            raise ValueError("generation counts must be positive")

    def as_dict(self) -> dict:
        return asdict(self)
