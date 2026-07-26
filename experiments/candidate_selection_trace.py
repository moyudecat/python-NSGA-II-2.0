"""Candidate selection trace helpers for SA-BLEA/NSGA-II audits."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np


TRACE_FIELDS = [
    "method",
    "seed",
    "generation",
    "parent_population_hash",
    "parent_decision_hashes",
    "candidate_offspring_hash",
    "candidate_decision_hashes",
    "candidate_count",
    "surrogate_prediction_hash",
    "surrogate_prediction_values",
    "surrogate_ranking",
    "selected_candidate_indices",
    "selected_candidate_hash",
    "physical_reevaluation_indices",
    "physical_reevaluation_hash",
    "archive_hash",
    "feasible_front_hash",
    "RNG_state_hash",
    "DNN_call_count",
    "physical_call_count",
]


def stable_hash(payload: Any) -> str:
    text = json.dumps(payload, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def decision_hash(decision: Iterable[int]) -> str:
    return stable_hash([int(v) for v in decision])


def population_decision_hashes(population: Iterable[Any]) -> list[str]:
    hashes = []
    for item in population:
        assignment = getattr(item, "assignment", item)
        hashes.append(decision_hash(assignment))
    return hashes


def population_hash(population: Iterable[Any]) -> str:
    return stable_hash(population_decision_hashes(population))


def rng_state_hash(rng: np.random.Generator) -> str:
    return stable_hash(rng.bit_generator.state)


def surrogate_rank(values: list[float]) -> list[int]:
    return [int(i) for i in np.argsort(np.asarray(values, dtype=float)).tolist()]


@dataclass
class CandidateSelectionTrace:
    method: str
    seed: int
    generation: int
    parent_population: list[Any]
    candidate_offspring: list[Any]
    selected_indices: list[int]
    archive: list[Any]
    feasible_front: list[Any]
    rng: np.random.Generator
    dnn_call_count: int
    physical_call_count: int
    surrogate_prediction_values: list[float] | None = None
    physical_reevaluation_indices: list[int] | None = None

    def to_row(self) -> dict[str, Any]:
        candidate_hashes = population_decision_hashes(self.candidate_offspring)
        selected_hashes = [candidate_hashes[i] for i in self.selected_indices if 0 <= i < len(candidate_hashes)]
        if self.surrogate_prediction_values is None:
            prediction_values = "not_applicable"
            prediction_hash = "not_applicable"
            ranking = "not_applicable"
        else:
            prediction_values = json.dumps([float(v) for v in self.surrogate_prediction_values], ensure_ascii=False)
            prediction_hash = stable_hash([float(v) for v in self.surrogate_prediction_values])
            ranking = json.dumps(surrogate_rank([float(v) for v in self.surrogate_prediction_values]), ensure_ascii=False)
        reevaluation_indices = self.physical_reevaluation_indices or []
        return {
            "method": self.method,
            "seed": self.seed,
            "generation": self.generation,
            "parent_population_hash": population_hash(self.parent_population),
            "parent_decision_hashes": json.dumps(population_decision_hashes(self.parent_population), ensure_ascii=False),
            "candidate_offspring_hash": stable_hash(candidate_hashes),
            "candidate_decision_hashes": json.dumps(candidate_hashes, ensure_ascii=False),
            "candidate_count": len(candidate_hashes),
            "surrogate_prediction_hash": prediction_hash,
            "surrogate_prediction_values": prediction_values,
            "surrogate_ranking": ranking,
            "selected_candidate_indices": json.dumps([int(i) for i in self.selected_indices], ensure_ascii=False),
            "selected_candidate_hash": stable_hash(selected_hashes),
            "physical_reevaluation_indices": json.dumps([int(i) for i in reevaluation_indices], ensure_ascii=False),
            "physical_reevaluation_hash": stable_hash([candidate_hashes[i] for i in reevaluation_indices if 0 <= i < len(candidate_hashes)]),
            "archive_hash": population_hash(self.archive),
            "feasible_front_hash": population_hash(self.feasible_front),
            "RNG_state_hash": rng_state_hash(self.rng),
            "DNN_call_count": int(self.dnn_call_count),
            "physical_call_count": int(self.physical_call_count),
        }


def not_applicable_trace_row(method: str, seed: int, generation: int, rng: np.random.Generator, physical_call_count: int) -> dict[str, Any]:
    empty = CandidateSelectionTrace(
        method=method,
        seed=seed,
        generation=generation,
        parent_population=[],
        candidate_offspring=[],
        selected_indices=[],
        archive=[],
        feasible_front=[],
        rng=rng,
        dnn_call_count=0,
        physical_call_count=physical_call_count,
        surrogate_prediction_values=None,
        physical_reevaluation_indices=[],
    ).to_row()
    for key in (
        "surrogate_prediction_hash",
        "surrogate_prediction_values",
        "surrogate_ranking",
        "selected_candidate_indices",
        "selected_candidate_hash",
    ):
        empty[key] = "not_applicable"
    return empty
