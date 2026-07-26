"""Adaptive Inner-GA schedule utilities for SA-BLEA mechanism audits.

The utilities are intentionally small and deterministic. They freeze the
paper-described linear schedule and expose trace helpers used by preview/smoke
scripts without running optimization by themselves.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


TRACE_FIELDS = [
    "schedule_name",
    "seed",
    "outer_generation",
    "individual_id",
    "inner_objective",
    "requested_inner_generations",
    "applied_inner_generations",
    "completed_inner_generations",
    "inner_population_size",
    "planned_inner_evaluations",
    "actual_inner_evaluations",
    "physical_evaluations",
    "dnn_evaluations",
    "cache_hits",
    "early_stop_triggered",
    "stop_reason",
    "best_value_initial",
    "best_value_final",
]


@dataclass(frozen=True)
class AdaptiveSchedule:
    name: str
    g_min: int
    g_max: int
    source: str
    g_max_adjustment: int = 0

    def value(self, t: int, total_generations: int) -> int:
        if total_generations < 1:
            raise ValueError("total_generations must be positive")
        if t < 0:
            raise ValueError("generation index must be non-negative")
        denominator = max(total_generations - 1, 1)
        raw = self.g_min + min(t, total_generations - 1) / denominator * (self.g_max - self.g_min)
        return int(min(max(math.ceil(raw), self.g_min), self.g_max))

    def values(self, total_generations: int) -> list[int]:
        return [self.value(t, total_generations) for t in range(total_generations)]

    def planned_sum(self, total_generations: int) -> int:
        return int(sum(self.values(total_generations)))

    def distinct_values(self, total_generations: int) -> list[int]:
        return sorted(set(self.values(total_generations)))


def stable_hash(payload: Any) -> str:
    text = json.dumps(payload, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_g_fix_candidates(root: Path | str = ".") -> list[dict[str, Any]]:
    root_path = Path(root)
    candidates: list[dict[str, Any]] = []
    config_path = root_path / "configs/default.json"
    if config_path.exists():
        data = json.loads(config_path.read_text(encoding="utf-8"))
        if "inner_generations" in data:
            candidates.append(
                {
                    "source_priority": 1,
                    "source_name": "configs/default.json",
                    "path": str(config_path),
                    "field_name": "inner_generations",
                    "value": int(data["inner_generations"]),
                    "still_valid": True,
                    "config_hash": stable_hash(data),
                }
            )
    src_config = root_path / "src/config.py"
    if src_config.exists():
        text = src_config.read_text(encoding="utf-8")
        if "inner_generations: int = 20" in text:
            candidates.append(
                {
                    "source_priority": 5,
                    "source_name": "src.config.ExperimentConfig default",
                    "path": str(src_config),
                    "field_name": "inner_generations",
                    "value": 20,
                    "still_valid": True,
                    "config_hash": stable_hash({"src_config_inner_generations_default": 20}),
                }
            )
    evaluator = root_path / "src/evaluator.py"
    if evaluator.exists():
        text = evaluator.read_text(encoding="utf-8")
        if "inner_generations: int = 20" in text:
            candidates.append(
                {
                    "source_priority": 5,
                    "source_name": "src.evaluator.ScheduleEvaluator default",
                    "path": str(evaluator),
                    "field_name": "inner_generations",
                    "value": 20,
                    "still_valid": True,
                    "config_hash": stable_hash({"schedule_evaluator_inner_generations_default": 20}),
                }
            )
    return sorted(candidates, key=lambda row: int(row["source_priority"]))


def resolve_g_fix(root: Path | str = ".") -> tuple[int | None, str, list[dict[str, Any]]]:
    candidates = load_g_fix_candidates(root)
    values = {int(row["value"]) for row in candidates if row.get("still_valid")}
    if len(values) == 1:
        selected = next(row for row in candidates if row.get("still_valid"))
        return int(selected["value"]), str(selected["source_name"]), candidates
    return None, "NEED_FIXED_INNER_BASELINE_CONFIRMATION", candidates


def build_candidate_schedules(g_fix: int, total_generations: int) -> list[AdaptiveSchedule]:
    fixed = AdaptiveSchedule("Fixed", g_fix, g_fix, "resolved G_fix")
    specs = [
        ("Mild", math.ceil(0.75 * g_fix)),
        ("Medium", math.ceil(0.50 * g_fix)),
        ("Wide", max(1, math.ceil(0.25 * g_fix))),
    ]
    candidates = [fixed]
    fixed_sum = fixed.planned_sum(total_generations)
    for name, g_min in specs:
        g_max = 2 * g_fix - g_min
        schedule = AdaptiveSchedule(name, g_min, g_max, "pre-registered ratio")
        diff = abs(schedule.planned_sum(total_generations) - fixed_sum) / max(fixed_sum, 1)
        if diff > 0.01:
            best: AdaptiveSchedule | None = None
            best_diff = diff
            for adjustment in (-1, 1):
                adjusted = AdaptiveSchedule(name, g_min, g_max + adjustment, "pre-registered ratio with minimal G_max adjustment", adjustment)
                adjusted_diff = abs(adjusted.planned_sum(total_generations) - fixed_sum) / max(fixed_sum, 1)
                if adjusted_diff < best_diff:
                    best = adjusted
                    best_diff = adjusted_diff
            if best is not None:
                schedule = best
        candidates.append(schedule)
    return candidates


def budget_alignment(schedule: AdaptiveSchedule, fixed: AdaptiveSchedule, total_generations: int) -> dict[str, Any]:
    fixed_sum = fixed.planned_sum(total_generations)
    planned = schedule.planned_sum(total_generations)
    return {
        "schedule_name": schedule.name,
        "g_min": schedule.g_min,
        "g_max": schedule.g_max,
        "g_max_adjustment": schedule.g_max_adjustment,
        "planned_inner_generations_sum": planned,
        "fixed_inner_generations_sum": fixed_sum,
        "relative_budget_diff": abs(planned - fixed_sum) / max(fixed_sum, 1),
        "budget_aligned": abs(planned - fixed_sum) / max(fixed_sum, 1) <= 0.01,
        "distinct_applied_generations": len(schedule.distinct_values(total_generations)),
        "applied_values": " ".join(str(v) for v in schedule.values(total_generations)),
    }


def make_trace_row(
    *,
    schedule_name: str,
    seed: int,
    outer_generation: int,
    individual_id: int,
    inner_objective: str,
    requested_inner_generations: int,
    applied_inner_generations: int,
    inner_population_size: int,
    actual_inner_evaluations: int,
    physical_evaluations: int,
    dnn_evaluations: int = 0,
    best_value_initial: float = math.nan,
    best_value_final: float = math.nan,
    cache_hits: int = 0,
    early_stop_triggered: bool = False,
    stop_reason: str = "completed",
) -> dict[str, Any]:
    return {
        "schedule_name": schedule_name,
        "seed": seed,
        "outer_generation": outer_generation,
        "individual_id": individual_id,
        "inner_objective": inner_objective,
        "requested_inner_generations": requested_inner_generations,
        "applied_inner_generations": applied_inner_generations,
        "completed_inner_generations": applied_inner_generations,
        "inner_population_size": inner_population_size,
        "planned_inner_evaluations": requested_inner_generations * inner_population_size,
        "actual_inner_evaluations": actual_inner_evaluations,
        "physical_evaluations": physical_evaluations,
        "dnn_evaluations": dnn_evaluations,
        "cache_hits": cache_hits,
        "early_stop_triggered": early_stop_triggered,
        "stop_reason": stop_reason,
        "best_value_initial": best_value_initial,
        "best_value_final": best_value_final,
    }


def write_schedule_registry(path: Path, schedules: list[AdaptiveSchedule], total_generations: int) -> None:
    payload = {
        "total_generations": total_generations,
        "schedules": [
            {
                **asdict(schedule),
                "values": schedule.values(total_generations),
                "planned_sum": schedule.planned_sum(total_generations),
                "distinct_values": schedule.distinct_values(total_generations),
            }
            for schedule in schedules
        ],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_trace(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=TRACE_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
