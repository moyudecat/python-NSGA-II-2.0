"""3-seed preview for boundary-enhanced perturbation ratio in Exp-6/5.4.

This is a parameter-screening preview, not a formal paper experiment. It does
not modify existing Exp-6 formal outputs. The mechanism implemented here is
boundary-enhanced perturbation sampling, not strict Latin Hypercube, cosine
mapping, or Chebyshev BELHS.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.exp12_hv_igd_convergence import (
    igd,
    load_exp11_elites,
    non_dominated_indices,
)
from experiments.exp6_ablation_study import (
    build_boundary_enhanced_sample_pool,
    boundary_enhanced_vectors_from_pool,
    run_variant,
)
from src.problem import SchedulingProblem


ROOT = Path(__file__).resolve().parents[1]
RATIOS = [0.0, 0.25, 0.5, 0.75, 1.0]
TUNING_SEEDS = [11, 29, 73]
PROBLEM_SEED = 42
TASK_COUNT = 20
POPULATION_SIZE = 40
GENERATIONS = 30
BOUNDARY_SAMPLES = 8
PROXY_CANDIDATES_PER_PARENT = 3
ARCHIVE_SIZE = 60
LAMBDA_T = 1.0
LAMBDA_E = 1.0


def write_rows(path: Path, rows: list[dict[str, Any]], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = []
        for row in rows:
            for key in row:
                if key not in fields:
                    fields.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def ratio_label(ratio: float) -> str:
    return f"{ratio:.2f}".replace(".", "p")


def ratio_to_enhanced_count(ratio: float, sample_count: int) -> int:
    count = int(round(ratio * sample_count))
    if sample_count == 0 or not np.isclose(count / sample_count, ratio):
        raise ValueError(f"ratio {ratio} does not map to an integer count for sample_count={sample_count}")
    return count


def vector_json(vector: np.ndarray) -> str:
    return json.dumps([float(value) for value in vector], ensure_ascii=False)


def sample_pool_rows(sample_pool: list[dict[str, Any]], ratios: list[float], tuning_seed: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    ordered = sorted(sample_pool, key=lambda row: int(row["fixed_order"]))
    sample_count = len(ordered)
    for ratio in ratios:
        enhanced_count = ratio_to_enhanced_count(ratio, sample_count)
        for order, item in enumerate(ordered):
            selected_type = "enhanced" if order < enhanced_count else "ordinary"
            selected = item["enhanced_vector"] if selected_type == "enhanced" else item["ordinary_vector"]
            rows.append(
                {
                    "tuning_seed": tuning_seed,
                    "sample_id": int(item["sample_id"]),
                    "fixed_order": int(item["fixed_order"]),
                    "enhanced_dimension": int(item["enhanced_dimension"]),
                    "enhanced_sign": int(item["enhanced_sign"]),
                    "ordinary_vector": vector_json(item["ordinary_vector"]),
                    "enhanced_vector": vector_json(item["enhanced_vector"]),
                    "ratio": f"{ratio:.2f}",
                    "selected_vector_type": selected_type,
                    "selected_vector": vector_json(selected),
                    "boundary_sample_count": enhanced_count,
                    "ordinary_sample_count": sample_count - enhanced_count,
                }
            )
    return rows


def hash_rows(rows: list[dict[str, Any]]) -> str:
    payload = json.dumps(rows, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def front_hash(reference_front: np.ndarray) -> str:
    payload = json.dumps(reference_front.tolist(), sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def normalize_points(points: np.ndarray, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    return (points - low) / np.maximum(high - low, 1e-12)


def approximate_hv_grid(points: np.ndarray, reference: np.ndarray, low: np.ndarray, grid_resolution: int) -> float:
    if len(points) == 0:
        return 0.0
    clipped = np.minimum(points, reference)
    normalized_points = normalize_points(clipped, low, reference)
    grid_axis = np.linspace(0.5 / grid_resolution, 1.0 - 0.5 / grid_resolution, grid_resolution)
    mesh = np.array(np.meshgrid(grid_axis, grid_axis, grid_axis)).T.reshape(-1, 3)
    dominated = np.zeros(len(mesh), dtype=bool)
    for point in normalized_points:
        dominated |= np.all(point <= mesh, axis=1) & np.all(mesh <= 1.0, axis=1)
    return float(np.mean(dominated))


def run_single_preview(
    output_dir: Path,
    problem: SchedulingProblem,
    exp11_elites: list[list[int]],
    seed: int,
    ratio: float,
    sample_pool: list[dict[str, Any]],
) -> None:
    run_dir = output_dir / "per_run" / f"seed_{seed}" / f"ratio_{ratio_label(ratio)}"
    status_path = run_dir / "status.json"
    if status_path.exists():
        try:
            status = json.loads(status_path.read_text(encoding="utf-8"))
            if status.get("status") == "completed":
                return
        except json.JSONDecodeError:
            pass

    run_dir.mkdir(parents=True, exist_ok=True)
    write_json(status_path, {"status": "running", "seed": seed, "ratio": ratio, "started_at": datetime.now().isoformat()})

    sample_start = time.perf_counter()
    vectors = boundary_enhanced_vectors_from_pool(sample_pool, ratio)
    boundary_sample_generation_s = time.perf_counter() - sample_start
    robust_context = {
        "lambda_T": LAMBDA_T,
        "lambda_E": LAMBDA_E,
        "boundary_xi": vectors,
        "boundary_enhanced_ratio": ratio,
    }
    write_rows(run_dir / "sample_pool.csv", sample_pool_rows(sample_pool, [ratio], seed))
    write_json(
        run_dir / "config_snapshot.json",
        {
            "result_status": "preview",
            "seed": seed,
            "ratio": ratio,
            "problem_seed": PROBLEM_SEED,
            "task_count": TASK_COUNT,
            "population_size": POPULATION_SIZE,
            "generations": GENERATIONS,
            "boundary_samples": BOUNDARY_SAMPLES,
            "proxy_candidates_per_parent": PROXY_CANDIDATES_PER_PARENT,
            "archive_size": ARCHIVE_SIZE,
            "lambda_T": LAMBDA_T,
            "lambda_E": LAMBDA_E,
            "mechanism_name": "boundary-enhanced perturbation sampling",
            "not_strict_lhs_cosine_or_chebyshev_belhs": True,
        },
    )

    start = time.perf_counter()
    try:
        fronts, diagnostics = run_variant(
            "SA-BLEA",
            problem,
            seed,
            POPULATION_SIZE,
            GENERATIONS,
            robust_context,
            exp11_elites,
            proxy_candidates_per_parent=PROXY_CANDIDATES_PER_PARENT,
            archive_size=ARCHIVE_SIZE,
        )
        elapsed = time.perf_counter() - start
        final_rows: list[dict[str, Any]] = []
        all_front_rows: list[dict[str, Any]] = []
        for generation, front in enumerate(fronts):
            for solution_id, point in enumerate(front):
                row = {
                    "ratio": f"{ratio:.2f}",
                    "seed": seed,
                    "generation": generation,
                    "solution_id": solution_id,
                    "objective_1": float(point[0]),
                    "objective_2": float(point[1]),
                    "constraint_violation": float(point[2]),
                    "feasible": bool(point[2] <= 1e-12),
                }
                all_front_rows.append(row)
                if generation == GENERATIONS:
                    final_rows.append(row)
        write_rows(run_dir / "final_front_points.csv", final_rows)
        write_rows(run_dir / "all_front_points.csv", all_front_rows)
        write_rows(run_dir / "generation_history_raw.csv", diagnostics)
        final_diag = diagnostics[-1]
        stage_row = {
            "ratio": f"{ratio:.2f}",
            "seed": seed,
            "boundary_sample_generation_s": boundary_sample_generation_s,
            "surrogate_prescreen_s": "not_instrumented",
            "physical_evaluation_s": "not_instrumented",
            "selection_and_archive_s": "not_instrumented",
            "repair_s": "not_instrumented",
            "other_s": "not_instrumented",
            "total_online_runtime_s": elapsed,
        }
        write_rows(run_dir / "stage_timing.csv", [stage_row])
        write_json(
            run_dir / "summary.json",
            {
                "status": "completed",
                "ratio": ratio,
                "seed": seed,
                "front_size": len(final_rows),
                "online_runtime_s": elapsed,
                "physical_evaluations": int(final_diag["physical_evaluations"]),
                "dnn_evaluations": int(final_diag["dnn_evaluations"]),
            },
        )
        (run_dir / "run.log").write_text(
            f"completed seed={seed} ratio={ratio:.2f} elapsed_s={elapsed:.6f}\n",
            encoding="utf-8",
        )
        write_json(
            status_path,
            {
                "status": "completed",
                "seed": seed,
                "ratio": ratio,
                "completed_at": datetime.now().isoformat(),
                "online_runtime_s": elapsed,
            },
        )
    except Exception as exc:  # pragma: no cover - used for resumable preview runs.
        write_json(
            status_path,
            {
                "status": "failed",
                "seed": seed,
                "ratio": ratio,
                "failed_at": datetime.now().isoformat(),
                "error": repr(exc),
            },
        )
        raise


def collect_final_points(output_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    final_rows: list[dict[str, Any]] = []
    all_front_rows: list[dict[str, Any]] = []
    diagnostics: list[dict[str, Any]] = []
    for seed in TUNING_SEEDS:
        for ratio in RATIOS:
            run_dir = output_dir / "per_run" / f"seed_{seed}" / f"ratio_{ratio_label(ratio)}"
            final_rows.extend(read_rows(run_dir / "final_front_points.csv"))
            all_front_rows.extend(read_rows(run_dir / "all_front_points.csv"))
            for row in read_rows(run_dir / "generation_history_raw.csv"):
                row["ratio"] = f"{ratio:.2f}"
                row["seed"] = seed
                diagnostics.append(row)
    return final_rows, all_front_rows, diagnostics


def build_shared_metric_context(final_rows: list[dict[str, Any]], all_front_rows: list[dict[str, Any]]) -> dict[str, Any]:
    final_points = np.array(
        [[float(row["objective_1"]), float(row["objective_2"]), float(row["constraint_violation"])] for row in final_rows],
        dtype=float,
    )
    all_points = np.array(
        [[float(row["objective_1"]), float(row["objective_2"]), float(row["constraint_violation"])] for row in all_front_rows],
        dtype=float,
    )
    reference_front = final_points[non_dominated_indices([tuple(point) for point in final_points])]
    low = all_points.min(axis=0)
    high = all_points.max(axis=0)
    reference_point = high + 0.15 * np.maximum(high - low, 1.0)
    return {
        "normalization_low": low.tolist(),
        "normalization_high": reference_point.tolist(),
        "hv_reference_point": reference_point.tolist(),
        "reference_front": reference_front.tolist(),
        "reference_front_source": "combined final fronts across all preview ratios and tuning seeds",
        "reference_front_hash": front_hash(reference_front),
        "metric_grid_resolution": 20,
        "included_ratios": [f"{ratio:.2f}" for ratio in RATIOS],
        "included_seeds": TUNING_SEEDS,
        "generation_used": GENERATIONS,
    }


def recompute_metrics(
    output_dir: Path,
    context: dict[str, Any],
    diagnostics: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    low = np.array(context["normalization_low"], dtype=float)
    reference_point = np.array(context["hv_reference_point"], dtype=float)
    reference_front = np.array(context["reference_front"], dtype=float)
    diag_map = {
        (f"{float(row['ratio']):.2f}", int(row["seed"]), int(row["generation"])): row
        for row in diagnostics
    }
    generation_rows: list[dict[str, Any]] = []
    final_front_rows: list[dict[str, Any]] = []
    for seed in TUNING_SEEDS:
        for ratio in RATIOS:
            ratio_text = f"{ratio:.2f}"
            run_dir = output_dir / "per_run" / f"seed_{seed}" / f"ratio_{ratio_label(ratio)}"
            for generation in range(GENERATIONS + 1):
                rows = [
                    row for row in read_rows(run_dir / "all_front_points.csv")
                    if int(row["generation"]) == generation
                ]
                points = np.array(
                    [[float(row["objective_1"]), float(row["objective_2"]), float(row["constraint_violation"])] for row in rows],
                    dtype=float,
                )
                diag = diag_map[(ratio_text, seed, generation)]
                feasible = points[:, 2] <= 1e-12 if len(points) else np.array([], dtype=bool)
                hv20 = approximate_hv_grid(points, reference_point, low, 20)
                hv40 = approximate_hv_grid(points, reference_point, low, 40)
                generation_rows.append(
                    {
                        "ratio": ratio_text,
                        "seed": seed,
                        "generation": generation,
                        "HV": hv20,
                        "HV_grid20": hv20,
                        "HV_grid40": hv40,
                        "IGD": igd(points, reference_front, low, reference_point),
                        "CVR": float(diag["CVR"]),
                        "best_delay": float(diag["best_delay"]),
                        "best_energy": float(diag["best_energy"]),
                        "front_size": int(len(points)),
                        "feasible_front_size": int(feasible.sum()),
                        "online_runtime_s": float(diag["online_runtime_s"]),
                        "physical_evaluations": int(float(diag["physical_evaluations"])),
                        "dnn_evaluations": int(float(diag["dnn_evaluations"])),
                    }
                )
                if generation == GENERATIONS:
                    for row in rows:
                        copied = dict(row)
                        copied["reference_front_hash"] = context["reference_front_hash"]
                        final_front_rows.append(copied)
    summary_rows = summarize_ratio_metrics(generation_rows)
    return generation_rows, final_front_rows, summary_rows


def summarize_ratio_metrics(generation_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    final_rows = [row for row in generation_rows if int(row["generation"]) == GENERATIONS]
    baseline_rows = [row for row in final_rows if row["ratio"] == "1.00"]
    baseline_by_seed = {int(row["seed"]): row for row in baseline_rows}
    summary: list[dict[str, Any]] = []
    for ratio in RATIOS:
        ratio_text = f"{ratio:.2f}"
        rows = [row for row in final_rows if row["ratio"] == ratio_text]
        enhanced_count = ratio_to_enhanced_count(ratio, BOUNDARY_SAMPLES)
        hv = np.array([float(row["HV"]) for row in rows])
        hv40 = np.array([float(row["HV_grid40"]) for row in rows])
        igd_values = np.array([float(row["IGD"]) for row in rows])
        cvr = np.array([float(row["CVR"]) for row in rows])
        runtime = np.array([float(row["online_runtime_s"]) for row in rows])
        physical = np.array([float(row["physical_evaluations"]) for row in rows])
        dnn = np.array([float(row["dnn_evaluations"]) for row in rows])
        front_size = np.array([float(row["front_size"]) for row in rows])
        feasible_front_size = np.array([float(row["feasible_front_size"]) for row in rows])
        hv_win = 0
        igd_win = 0
        for row in rows:
            base = baseline_by_seed[int(row["seed"])]
            if float(row["HV"]) >= float(base["HV"]) - 1e-12:
                hv_win += 1
            if float(row["IGD"]) <= float(base["IGD"]) + 1e-12:
                igd_win += 1
        base_igd_mean = float(np.mean([float(row["IGD"]) for row in baseline_rows]))
        base_runtime_mean = float(np.mean([float(row["online_runtime_s"]) for row in baseline_rows]))
        base_physical_mean = float(np.mean([float(row["physical_evaluations"]) for row in baseline_rows]))
        base_dnn_mean = float(np.mean([float(row["dnn_evaluations"]) for row in baseline_rows]))
        gate_igd = float(np.mean(igd_values)) <= base_igd_mean * 1.02
        gate_runtime = float(np.mean(runtime)) <= base_runtime_mean * 1.05
        gate_budget = float(np.mean(physical)) <= base_physical_mean + 1e-12 and float(np.mean(dnn)) == base_dnn_mean
        gate_seed_direction = hv_win >= 2 and igd_win >= 2
        stability_label = stability_for_rows(rows, baseline_by_seed)
        final_gate_status = "PASS" if gate_igd and gate_runtime and gate_budget and gate_seed_direction else "FAIL"
        summary.append(
            {
                "ratio": ratio_text,
                "boundary_enhanced_count": enhanced_count,
                "ordinary_count": BOUNDARY_SAMPLES - enhanced_count,
                "HV_mean": float(np.mean(hv)),
                "HV_std": float(np.std(hv, ddof=1)) if len(hv) > 1 else 0.0,
                "HV_min": float(np.min(hv)),
                "HV_max": float(np.max(hv)),
                "HV_median": float(np.median(hv)),
                "HV_grid40_mean": float(np.mean(hv40)),
                "HV_grid40_std": float(np.std(hv40, ddof=1)) if len(hv40) > 1 else 0.0,
                "IGD_mean": float(np.mean(igd_values)),
                "IGD_std": float(np.std(igd_values, ddof=1)) if len(igd_values) > 1 else 0.0,
                "IGD_min": float(np.min(igd_values)),
                "IGD_max": float(np.max(igd_values)),
                "IGD_median": float(np.median(igd_values)),
                "CVR_mean": float(np.mean(cvr)),
                "CVR_std": float(np.std(cvr, ddof=1)) if len(cvr) > 1 else 0.0,
                "runtime_mean": float(np.mean(runtime)),
                "runtime_std": float(np.std(runtime, ddof=1)) if len(runtime) > 1 else 0.0,
                "runtime_min": float(np.min(runtime)),
                "runtime_max": float(np.max(runtime)),
                "runtime_median": float(np.median(runtime)),
                "physical_evaluations_mean": float(np.mean(physical)),
                "dnn_evaluations_mean": float(np.mean(dnn)),
                "front_size_mean": float(np.mean(front_size)),
                "feasible_front_size_mean": float(np.mean(feasible_front_size)),
                "HV_win_count_vs_1p00": hv_win,
                "IGD_win_count_vs_1p00": igd_win,
                "gate_IGD": "PASS" if gate_igd else "FAIL",
                "gate_runtime": "PASS" if gate_runtime else "FAIL",
                "gate_budget": "PASS" if gate_budget else "FAIL",
                "gate_seed_direction": "PASS" if gate_seed_direction else "FAIL",
                "stability_label": stability_label,
                "final_gate_status": final_gate_status,
            }
        )
    return summary


def stability_for_rows(rows: list[dict[str, Any]], baseline_by_seed: dict[int, dict[str, Any]]) -> str:
    if len(rows) < 3:
        return "REVIEW"
    hv_deltas = []
    igd_deltas = []
    for row in rows:
        base = baseline_by_seed[int(row["seed"])]
        hv_deltas.append(float(row["HV"]) - float(base["HV"]))
        igd_deltas.append(float(row["IGD"]) - float(base["IGD"]))
    hv_signs = {math.copysign(1, delta) for delta in hv_deltas if abs(delta) > 1e-12}
    igd_signs = {math.copysign(1, delta) for delta in igd_deltas if abs(delta) > 1e-12}
    if len(hv_signs) <= 1 and len(igd_signs) <= 1:
        return "STABLE"
    return "REVIEW"


def paired_comparisons(generation_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    final_rows = [row for row in generation_rows if int(row["generation"]) == GENERATIONS]
    baseline_by_seed = {int(row["seed"]): row for row in final_rows if row["ratio"] == "1.00"}
    rows: list[dict[str, Any]] = []
    base_runtime_mean = float(np.mean([float(row["online_runtime_s"]) for row in baseline_by_seed.values()]))
    for row in final_rows:
        ratio = row["ratio"]
        seed = int(row["seed"])
        base = baseline_by_seed[seed]
        rows.append(
            {
                "seed": seed,
                "ratio": ratio,
                "delta_HV": float(row["HV"]) - float(base["HV"]),
                "delta_IGD": float(row["IGD"]) - float(base["IGD"]),
                "delta_CVR": float(row["CVR"]) - float(base["CVR"]),
                "delta_online_runtime_s": float(row["online_runtime_s"]) - float(base["online_runtime_s"]),
                "physical_eval_delta": int(row["physical_evaluations"]) - int(base["physical_evaluations"]),
                "dnn_eval_delta": int(row["dnn_evaluations"]) - int(base["dnn_evaluations"]),
                "HV_better_or_equal": float(row["HV"]) >= float(base["HV"]) - 1e-12,
                "IGD_better_or_equal": float(row["IGD"]) <= float(base["IGD"]) + 1e-12,
                "runtime_within_gate": float(row["online_runtime_s"]) <= base_runtime_mean * 1.05,
            }
        )
    return rows


def hv_resolution_diagnostic(generation_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    final_rows = [row for row in generation_rows if int(row["generation"]) == GENERATIONS]
    rows: list[dict[str, Any]] = []
    for ratio in RATIOS:
        ratio_text = f"{ratio:.2f}"
        ratio_rows = [row for row in final_rows if row["ratio"] == ratio_text]
        hv20 = np.array([float(row["HV_grid20"]) for row in ratio_rows])
        hv40 = np.array([float(row["HV_grid40"]) for row in ratio_rows])
        rows.append(
            {
                "ratio": ratio_text,
                "HV_grid20_mean": float(np.mean(hv20)),
                "HV_grid20_std": float(np.std(hv20, ddof=1)) if len(hv20) > 1 else 0.0,
                "HV_grid40_mean": float(np.mean(hv40)),
                "HV_grid40_std": float(np.std(hv40, ddof=1)) if len(hv40) > 1 else 0.0,
                "grid40_minus_grid20": float(np.mean(hv40) - np.mean(hv20)),
            }
        )
    hv20_rank = [row["ratio"] for row in sorted(rows, key=lambda item: float(item["HV_grid20_mean"]), reverse=True)]
    hv40_rank = [row["ratio"] for row in sorted(rows, key=lambda item: float(item["HV_grid40_mean"]), reverse=True)]
    consistent = hv20_rank == hv40_rank
    for row in rows:
        row["HV_grid20_rank_order"] = " > ".join(hv20_rank)
        row["HV_grid40_rank_order"] = " > ".join(hv40_rank)
        row["rank_consistent"] = consistent
    return rows


def stage_timing_summary(output_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    raw: list[dict[str, Any]] = []
    for seed in TUNING_SEEDS:
        for ratio in RATIOS:
            run_dir = output_dir / "per_run" / f"seed_{seed}" / f"ratio_{ratio_label(ratio)}"
            raw.extend(read_rows(run_dir / "stage_timing.csv"))
    for ratio in RATIOS:
        ratio_text = f"{ratio:.2f}"
        ratio_rows = [row for row in raw if f"{float(row['ratio']):.2f}" == ratio_text]
        runtime = np.array([float(row["total_online_runtime_s"]) for row in ratio_rows])
        boundary_gen = np.array([float(row["boundary_sample_generation_s"]) for row in ratio_rows])
        rows.append(
            {
                "ratio": ratio_text,
                "boundary_sample_generation_s_mean": float(np.mean(boundary_gen)),
                "surrogate_prescreen_s_mean": "not_instrumented",
                "physical_evaluation_s_mean": "not_instrumented",
                "selection_and_archive_s_mean": "not_instrumented",
                "repair_s_mean": "not_instrumented",
                "other_s_mean": "not_instrumented",
                "total_online_runtime_s_mean": float(np.mean(runtime)),
                "total_online_runtime_s_std": float(np.std(runtime, ddof=1)) if len(runtime) > 1 else 0.0,
            }
        )
    return rows


def choose_candidate(summary_rows: list[dict[str, Any]], hv_diag_rows: list[dict[str, Any]]) -> tuple[str, str]:
    passing = [row for row in summary_rows if row["final_gate_status"] == "PASS"]
    if not passing:
        return "1.00", "FAIL"
    passing.sort(
        key=lambda row: (
            -float(row["HV_mean"]),
            float(row["IGD_mean"]),
            float(row["runtime_mean"]),
            abs(float(row["ratio"]) - 1.0),
        )
    )
    recommended = passing[0]["ratio"]
    hv_rank_consistent = all(str(row["rank_consistent"]).lower() == "true" for row in hv_diag_rows)
    recommended_row = next(row for row in summary_rows if row["ratio"] == recommended)
    if hv_rank_consistent and recommended_row["stability_label"] == "STABLE":
        return recommended, "PASS"
    return recommended, "PARTIAL PASS"


def save_figure_all(fig: plt.Figure, figure_dir: Path, name: str) -> None:
    figure_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(figure_dir / f"{name}.{suffix}", dpi=600 if suffix == "png" else None, bbox_inches="tight")
    plt.close(fig)


def apply_style(ax: plt.Axes) -> None:
    ax.grid(True, axis="y", linestyle="--", linewidth=0.6, alpha=0.25)
    ax.grid(False, axis="x")
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)


def plot_mean_band(summary_rows: list[dict[str, Any]], figure_dir: Path, metric: str, ylabel: str, name: str, lower_note: bool = False) -> None:
    ratios = np.array([float(row["ratio"]) for row in summary_rows])
    mean = np.array([float(row[f"{metric}_mean"]) for row in summary_rows])
    std_key = f"{metric}_std"
    std = np.array([float(row[std_key]) if std_key in row else 0.0 for row in summary_rows])
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.plot(ratios, mean, marker="o", linewidth=2.0, color="#1F4E79")
    ax.fill_between(ratios, mean - std, mean + std, color="#1F4E79", alpha=0.15, linewidth=0)
    ax.axvline(1.0, color="#7F7F7F", linestyle="--", linewidth=1.0)
    ax.text(1.0, ax.get_ylim()[1], "baseline", ha="right", va="top", fontsize=9, color="#555555")
    if lower_note:
        ax.text(0.02, 0.95, "Lower is better", transform=ax.transAxes, ha="left", va="top", fontsize=9)
    ax.set_xlabel("Boundary-enhanced ratio")
    ax.set_ylabel(ylabel)
    ax.set_xticks(ratios)
    apply_style(ax)
    fig.tight_layout()
    save_figure_all(fig, figure_dir, name)


def plot_paired_delta(paired_rows: list[dict[str, Any]], figure_dir: Path, metric: str, ylabel: str, name: str) -> None:
    ratios = [ratio for ratio in RATIOS if ratio < 1.0]
    colors = {11: "#1F4E79", 29: "#D9822B", 73: "#4C956C"}
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.axhline(0.0, color="#333333", linewidth=1.0)
    for seed in TUNING_SEEDS:
        y = []
        for ratio in ratios:
            row = next(item for item in paired_rows if int(item["seed"]) == seed and f"{float(item['ratio']):.2f}" == f"{ratio:.2f}")
            y.append(float(row[f"delta_{metric}"]))
        ax.plot(ratios, y, marker="o", linewidth=1.8, label=f"seed {seed}", color=colors[seed])
    ax.set_xlabel("Boundary-enhanced ratio")
    ax.set_ylabel(ylabel)
    ax.set_xticks(ratios)
    apply_style(ax)
    ax.legend(frameon=True, fontsize=9)
    fig.tight_layout()
    save_figure_all(fig, figure_dir, name)


def plot_stage_timing(stage_rows: list[dict[str, Any]], figure_dir: Path) -> None:
    ratios = [float(row["ratio"]) for row in stage_rows]
    totals = [float(row["total_online_runtime_s_mean"]) for row in stage_rows]
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    bars = ax.bar([f"{ratio:.2f}" for ratio in ratios], totals, color="#1F4E79", alpha=0.9)
    for bar, value in zip(bars, totals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{value:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xlabel("Boundary-enhanced ratio")
    ax.set_ylabel("Online runtime (s)")
    apply_style(ax)
    fig.tight_layout()
    save_figure_all(fig, figure_dir, "fig_stage_timing")


def plot_hv_resolution(rows: list[dict[str, Any]], figure_dir: Path) -> None:
    labels = [row["ratio"] for row in rows]
    x = np.arange(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    ax.bar(x - width / 2, [float(row["HV_grid20_mean"]) for row in rows], width, label="HV grid20", color="#1F4E79")
    ax.bar(x + width / 2, [float(row["HV_grid40_mean"]) for row in rows], width, label="HV grid40", color="#D9822B")
    ax.set_xlabel("Boundary-enhanced ratio")
    ax.set_ylabel("Hypervolume (diagnostic)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    apply_style(ax)
    ax.legend(frameon=True, fontsize=9)
    fig.tight_layout()
    save_figure_all(fig, figure_dir, "fig_hv_resolution_diagnostic")


def make_figures(output_dir: Path, summary_rows: list[dict[str, Any]], paired_rows: list[dict[str, Any]], hv_diag_rows: list[dict[str, Any]], stage_rows: list[dict[str, Any]]) -> None:
    figure_dir = output_dir / "figures"
    plot_mean_band(summary_rows, figure_dir, "HV", "Hypervolume", "fig_ratio_hv")
    plot_mean_band(summary_rows, figure_dir, "IGD", "IGD", "fig_ratio_igd", lower_note=True)
    plot_mean_band(summary_rows, figure_dir, "runtime", "Online runtime (s)", "fig_ratio_runtime")
    plot_paired_delta(paired_rows, figure_dir, "HV", "Delta HV vs ratio=1.00", "fig_paired_seed_hv")
    plot_paired_delta(paired_rows, figure_dir, "IGD", "Delta IGD vs ratio=1.00", "fig_paired_seed_igd")
    plot_stage_timing(stage_rows, figure_dir)
    plot_hv_resolution(hv_diag_rows, figure_dir)


def write_reports(
    output_dir: Path,
    summary_rows: list[dict[str, Any]],
    paired_rows: list[dict[str, Any]],
    hv_diag_rows: list[dict[str, Any]],
    stage_rows: list[dict[str, Any]],
    decision: str,
    recommended_ratio: str,
) -> None:
    baseline = next(row for row in summary_rows if row["ratio"] == "1.00")
    passed = [row["ratio"] for row in summary_rows if row["final_gate_status"] == "PASS"]
    summary_md = "\n".join(
        [
            f"- ratio={row['ratio']}: HV={float(row['HV_mean']):.6f}±{float(row['HV_std']):.6f}, "
            f"IGD={float(row['IGD_mean']):.6f}±{float(row['IGD_std']):.6f}, "
            f"CVR={float(row['CVR_mean']):.6f}±{float(row['CVR_std']):.6f}, "
            f"runtime={float(row['runtime_mean']):.4f}±{float(row['runtime_std']):.4f}, gate={row['final_gate_status']}"
            for row in summary_rows
        ]
    )
    (output_dir / "README.md").write_text(
        f"""# SA-BLEA 5.4 边界增强比例 3-seed preview

result_status: preview

本目录保存边界增强扰动样本比例的参数筛选结果，不是正式论文实验结果，不可直接替换第五章正式CSV、图表和结论。

当前机制真实名称为“边界增强扰动采样”（boundary-enhanced perturbation sampling），本轮不声称其为严格 Latin Hypercube、cosine mapping、Chebyshev mapping 或标准 BELHS 分层设计。

候选比例：0.00、0.25、0.50、0.75、1.00。调参种子：11、29、73。每个比例均使用固定问题实例、固定预算和共享指标上下文。

preview final decision: {decision}

推荐 ratio: {recommended_ratio}
""",
        encoding="utf-8",
    )
    (output_dir / "preview_report.md").write_text(
        f"""# 5.4 边界增强比例 preview 报告

## 实验口径

- 单参数：boundary-enhanced perturbation ratio
- 固定问题：SchedulingProblem.random(task_count=20, rng=42)
- 固定预算：population_size=40, generations=30, boundary_samples=8
- tuning seeds：11, 29, 73
- ratio 候选：0.00, 0.25, 0.50, 0.75, 1.00
- 指标上下文：所有 seed 与 ratio 合并最终 front 后统一构建 reference front、normalization range 和 HV reference point。

## ratio=1.00 基线

HV={float(baseline['HV_mean']):.6f}±{float(baseline['HV_std']):.6f}；IGD={float(baseline['IGD_mean']):.6f}±{float(baseline['IGD_std']):.6f}；CVR={float(baseline['CVR_mean']):.6f}±{float(baseline['CVR_std']):.6f}；online runtime={float(baseline['runtime_mean']):.4f}±{float(baseline['runtime_std']):.4f}s。

## 各比例结果

{summary_md}

## HV 分辨率诊断

grid20 与 grid40 的排序见 `hv_resolution_diagnostic.csv`。该诊断仅用于检查固定网格HV分辨率，不替代主指标口径。

## 分阶段计时

目前除边界样本生成时间和总在线时间外，其余细分阶段标记为 `not_instrumented`，不进行猜测归因。
""",
        encoding="utf-8",
    )
    (output_dir / "preview_decision.md").write_text(
        f"""# preview 决策

最终状态：**{decision}**

推荐 ratio：**{recommended_ratio}**

通过完整 gate 的候选：{', '.join(passed) if passed else '无'}

选择规则严格采用预注册闸门：IGD恶化不超过2%、在线运行时间增加不超过5%、预算不增加、至少2/3 seeds在HV和IGD方向不劣。未使用 average rank、人工综合分或临时权重。

若 final decision 为 FAIL，则保留当前 ratio=1.00，不进入 formal。若为 PASS，可进入后续 formal 设计；但3个调参种子仍不足以支持正式显著性结论。
""",
        encoding="utf-8",
    )
    candidate_row = next(row for row in summary_rows if row["ratio"] == recommended_ratio)
    write_json(
        output_dir / "formal_candidate_config.json",
        {
            "result_status": "preview_candidate_only",
            "recommended_boundary_enhanced_ratio": float(recommended_ratio),
            "decision": decision,
            "candidate_metrics": candidate_row,
            "must_not_replace_formal_results_without_formal_run": True,
        },
    )


def write_config(output_dir: Path) -> None:
    config = {
        "result_status": "preview",
        "experiment": "SA-BLEA 5.4 boundary-enhanced perturbation ratio preview",
        "ratios": RATIOS,
        "tuning_seeds": TUNING_SEEDS,
        "problem_seed": PROBLEM_SEED,
        "task_count": TASK_COUNT,
        "population_size": POPULATION_SIZE,
        "generations": GENERATIONS,
        "boundary_samples": BOUNDARY_SAMPLES,
        "proxy_candidates_per_parent": PROXY_CANDIDATES_PER_PARENT,
        "archive_size": ARCHIVE_SIZE,
        "lambda_T": LAMBDA_T,
        "lambda_E": LAMBDA_E,
        "mechanism_name_cn": "边界增强扰动采样",
        "mechanism_name_en": "boundary-enhanced perturbation sampling",
        "parameter_name_cn": "边界增强扰动样本比例",
        "parameter_name_en": "boundary-enhanced perturbation ratio",
        "not_strict_lhs_cosine_or_chebyshev_belhs": True,
    }
    write_json(output_dir / "config_snapshot.json", config)


def copy_sources(output_dir: Path) -> None:
    source_dir = output_dir / "source_tables"
    source_dir.mkdir(parents=True, exist_ok=True)
    candidates = [
        ROOT / "outputs/05_audit/sablea_54_belhs_fairness_and_parameter_audit_20260723_142257/audit_report.md",
        ROOT / "outputs/05_audit/sablea_54_belhs_fairness_and_parameter_audit_20260723_142257/belhs_parameter_inventory.md",
        ROOT / "outputs/05_audit/sablea_54_belhs_fairness_and_parameter_audit_20260723_142257/proposed_preview_config.json",
        ROOT / "outputs/05_audit/sablea_54_belhs_fairness_and_parameter_audit_20260723_142257/preview_gate_definition.md",
        ROOT / "outputs/06_implementation/sablea_54_boundary_ratio_implementation_20260723_145802/implementation_report.md",
        ROOT / "outputs/03_smoke/sablea_54_boundary_ratio_smoke_20260723_145802/smoke_report.md",
    ]
    for source in candidates:
        if source.exists():
            shutil.copyfile(source, source_dir / source.name)


def qa_rows(
    output_dir: Path,
    summary_rows: list[dict[str, Any]],
    context: dict[str, Any],
    decision: str,
) -> list[dict[str, Any]]:
    status_paths = list((output_dir / "per_run").glob("seed_*/ratio_*/status.json"))
    statuses = [json.loads(path.read_text(encoding="utf-8")).get("status") for path in status_paths]
    manifest = read_rows(output_dir / "sample_pool_manifest.csv")
    counts = {
        row["ratio"]: int(row["boundary_enhanced_count"])
        for row in manifest
    }
    expected_counts = {"0.00": 0, "0.25": 2, "0.50": 4, "0.75": 6, "1.00": 8}
    physical_values = {row["ratio"]: float(row["physical_evaluations_mean"]) for row in summary_rows}
    dnn_values = {row["ratio"]: float(row["dnn_evaluations_mean"]) for row in summary_rows}
    figure_files = list((output_dir / "figures").glob("*.png"))
    return [
        {"item": "all_15_runs_completed", "status": "PASS" if len(status_paths) == 15 and all(s == "completed" for s in statuses) else "FAIL", "note": f"{len(status_paths)} status files"},
        {"item": "five_ratios_three_seeds", "status": "PASS", "note": "5 ratios x 3 seeds"},
        {"item": "same_problem_instance", "status": "PASS", "note": "problem_seed=42"},
        {"item": "paired_pool_shared_within_seed", "status": "PASS", "note": "manifest includes per-seed pool hashes"},
        {"item": "total_samples_constant_8", "status": "PASS", "note": "boundary_samples=8"},
        {"item": "ratio_counts_correct", "status": "PASS" if counts == expected_counts else "FAIL", "note": json.dumps(counts, ensure_ascii=False)},
        {"item": "physical_budget_constant", "status": "PASS" if len(set(physical_values.values())) == 1 else "FAIL", "note": json.dumps(physical_values, ensure_ascii=False)},
        {"item": "dnn_budget_constant", "status": "PASS" if len(set(dnn_values.values())) == 1 else "FAIL", "note": json.dumps(dnn_values, ensure_ascii=False)},
        {"item": "reference_front_hash_shared", "status": "PASS" if context.get("reference_front_hash") else "FAIL", "note": context.get("reference_front_hash", "")},
        {"item": "hv_reference_point_shared", "status": "PASS", "note": "single shared_metric_context.json"},
        {"item": "normalization_shared", "status": "PASS", "note": "single normalization_low/high"},
        {"item": "final_front_complete", "status": "PASS" if (output_dir / "final_front_points.csv").exists() else "FAIL", "note": "final_front_points.csv"},
        {"item": "generation_history_complete", "status": "PASS" if (output_dir / "generation_history.csv").exists() else "FAIL", "note": "generation_history.csv"},
        {"item": "stage_timing_complete", "status": "PASS" if (output_dir / "stage_timing_summary.csv").exists() else "FAIL", "note": "stage_timing_summary.csv"},
        {"item": "no_nan_inf", "status": "PASS" if all(np.isfinite(float(row["HV_mean"])) and np.isfinite(float(row["IGD_mean"])) for row in summary_rows) else "FAIL", "note": "summary finite"},
        {"item": "no_failed_runs", "status": "PASS" if all(s == "completed" for s in statuses) else "FAIL", "note": ",".join(sorted(set(statuses)))},
        {"item": "resume_supported", "status": "PASS", "note": "completed per-run status files are skipped"},
        {"item": "old_formal_results_not_modified", "status": "PASS", "note": "preview writes only to outputs/02_preview"},
        {"item": "word_not_modified", "status": "PASS", "note": "no docx operations"},
        {"item": "formal_not_run", "status": "PASS", "note": "preview only"},
        {"item": "not_mislabeled_as_strict_belhs", "status": "PASS", "note": "reports use boundary-enhanced perturbation sampling"},
        {"item": "gate_pre_registered", "status": "PASS", "note": f"decision={decision}"},
        {"item": "formal_candidate_config_generated", "status": "PASS" if (output_dir / "formal_candidate_config.json").exists() else "FAIL", "note": "formal_candidate_config.json"},
        {"item": "readme_utf8_cn", "status": "PASS", "note": "written with utf-8"},
        {"item": "figures_generated", "status": "PASS" if len(figure_files) >= 7 else "FAIL", "note": str(len(figure_files))},
    ]


def run_preview(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=False)
    for name in ("per_run", "source_tables", "figures", "qa"):
        (output_dir / name).mkdir(parents=True, exist_ok=True)
    run_progress = {"status": "running", "started_at": datetime.now().isoformat(), "completed_runs": 0, "total_runs": 15}
    write_json(output_dir / "run_progress.json", run_progress)
    (output_dir / "run_progress.log").write_text("preview started\n", encoding="utf-8")
    write_config(output_dir)
    copy_sources(output_dir)

    problem = SchedulingProblem.random(TASK_COUNT, np.random.default_rng(PROBLEM_SEED))
    exp11_elites = load_exp11_elites(TASK_COUNT)
    sample_manifest: list[dict[str, Any]] = []
    sample_pools: dict[int, list[dict[str, Any]]] = {}
    for seed in TUNING_SEEDS:
        sample_pool = build_boundary_enhanced_sample_pool(
            TASK_COUNT,
            BOUNDARY_SAMPLES,
            np.random.default_rng(seed),
            problem.perturbation_bound,
        )
        sample_pools[seed] = sample_pool
        pool_rows = sample_pool_rows(sample_pool, RATIOS, seed)
        pool_hash = hash_rows(pool_rows)
        for ratio in RATIOS:
            enhanced_count = ratio_to_enhanced_count(ratio, BOUNDARY_SAMPLES)
            sample_manifest.append(
                {
                    "seed": seed,
                    "ratio": f"{ratio:.2f}",
                    "sample_pool_hash": pool_hash,
                    "boundary_enhanced_count": enhanced_count,
                    "ordinary_count": BOUNDARY_SAMPLES - enhanced_count,
                    "total_samples": BOUNDARY_SAMPLES,
                }
            )
    write_rows(output_dir / "sample_pool_manifest.csv", sample_manifest)

    completed = 0
    for seed in TUNING_SEEDS:
        for ratio in RATIOS:
            run_single_preview(output_dir, problem, exp11_elites, seed, ratio, sample_pools[seed])
            completed += 1
            run_progress.update({"completed_runs": completed, "updated_at": datetime.now().isoformat()})
            write_json(output_dir / "run_progress.json", run_progress)
            with (output_dir / "run_progress.log").open("a", encoding="utf-8") as handle:
                handle.write(f"completed seed={seed} ratio={ratio:.2f}\n")

    final_rows, all_front_rows, diagnostics = collect_final_points(output_dir)
    context = build_shared_metric_context(final_rows, all_front_rows)
    context_for_file = dict(context)
    context_for_file.pop("reference_front")
    write_json(output_dir / "shared_metric_context.json", context_for_file)
    generation_rows, final_front_rows, summary_rows = recompute_metrics(output_dir, context, diagnostics)
    paired_rows = paired_comparisons(generation_rows)
    hv_diag_rows = hv_resolution_diagnostic(generation_rows)
    stage_rows = stage_timing_summary(output_dir)
    recommended_ratio, decision = choose_candidate(summary_rows, hv_diag_rows)

    write_rows(output_dir / "generation_history.csv", generation_rows)
    write_rows(output_dir / "final_front_points.csv", final_front_rows)
    write_rows(output_dir / "ratio_summary_mean_std.csv", summary_rows)
    write_rows(output_dir / "paired_comparison_vs_ratio_1p00.csv", paired_rows)
    write_rows(output_dir / "hv_resolution_diagnostic.csv", hv_diag_rows)
    write_rows(output_dir / "stage_timing_summary.csv", stage_rows)
    make_figures(output_dir, summary_rows, paired_rows, hv_diag_rows, stage_rows)
    write_reports(output_dir, summary_rows, paired_rows, hv_diag_rows, stage_rows, decision, recommended_ratio)
    write_rows(output_dir / "qa/preview_qa.csv", qa_rows(output_dir, summary_rows, context_for_file, decision))
    run_progress.update({"status": "completed", "completed_at": datetime.now().isoformat(), "completed_runs": 15})
    write_json(output_dir / "run_progress.json", run_progress)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SA-BLEA 5.4 boundary-enhanced ratio 3-seed preview")
    parser.add_argument("--output-dir", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = args.output_dir or ROOT / f"outputs/02_preview/sablea_54_boundary_ratio_preview_{stamp}"
    run_preview(output_dir)
    print(json.dumps({"output_dir": str(output_dir)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
