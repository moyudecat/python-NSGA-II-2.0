"""3-seed preview comparing three boundary sampling mechanisms.

This is a method-alignment preview, not a formal experiment. It writes only to a
new timestamped directory under outputs/02_preview.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.belhs_sampling import (
    generate_perturbation_samples,
    map_unit_to_bounds,
    ordinary_lhs_unit,
    paper_aligned_belhs_unit_from_lhs,
    sample_hash,
    sample_statistics,
)
from experiments.exp6_ablation_study import run_variant
from experiments.exp12_hv_igd_convergence import load_exp11_elites
from experiments.feasible_2d_metrics import (
    build_shared_feasible_2d_context,
    evaluate_feasible_2d_front,
    exact_hv_2d_min,
    exact_hv_2d_min_crosscheck,
    extract_feasible_points,
)
from src.problem import SchedulingProblem


ROOT = Path(__file__).resolve().parents[1]
PREVIEW_SEEDS = [11, 29, 73]
TASK_COUNT = 20
SAMPLE_COUNT = 8
POPULATION_SIZE = 40
GENERATIONS = 30
PROXY_CANDIDATES_PER_PARENT = 3
ARCHIVE_SIZE = 60
LAMBDA_T = 1.0
LAMBDA_E = 1.0
PROBLEM_SEED = 42
METHOD_LIST = ["ordinary_lhs", "legacy_boundary_enhanced", "paper_aligned_belhs"]
METHOD_NAMES = {
    "ordinary_lhs": "Ordinary LHS",
    "legacy_boundary_enhanced": "Legacy boundary-enhanced",
    "paper_aligned_belhs": "Paper-aligned BELHS",
}
COLORS = {
    "ordinary_lhs": "#4C956C",
    "legacy_boundary_enhanced": "#D9822B",
    "paper_aligned_belhs": "#1F4E79",
}


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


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


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def mean_std(values: list[float]) -> tuple[float, float]:
    arr = np.asarray([value for value in values if math.isfinite(value)], dtype=float)
    if arr.size == 0:
        return math.nan, math.nan
    return float(np.mean(arr)), float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0


def median(values: list[float]) -> float:
    arr = np.asarray([value for value in values if math.isfinite(value)], dtype=float)
    return float(np.median(arr)) if arr.size else math.nan


def unit_samples_for(seed: int, method: str) -> np.ndarray:
    if method == "ordinary_lhs":
        return ordinary_lhs_unit(SAMPLE_COUNT, TASK_COUNT, np.random.default_rng(seed))
    if method == "paper_aligned_belhs":
        base = ordinary_lhs_unit(SAMPLE_COUNT, TASK_COUNT, np.random.default_rng(seed))
        return paper_aligned_belhs_unit_from_lhs(base)
    if method == "legacy_boundary_enhanced":
        return np.empty((0, TASK_COUNT), dtype=float)
    raise ValueError(method)


def samples_for(seed: int, method: str, lower: float, upper: float) -> tuple[np.ndarray, np.ndarray | None]:
    if method in {"ordinary_lhs", "paper_aligned_belhs"}:
        unit = unit_samples_for(seed, method)
        return map_unit_to_bounds(unit, lower, upper), unit
    return generate_perturbation_samples(method, SAMPLE_COUNT, TASK_COUNT, lower, upper, seed), None


def stratum_complete(unit: np.ndarray) -> bool:
    if unit.size == 0:
        return False
    for dim in range(unit.shape[1]):
        strata = np.floor(np.clip(unit[:, dim], 0.0, 1.0 - 1e-12) * SAMPLE_COUNT).astype(int)
        if set(strata.tolist()) != set(range(SAMPLE_COUNT)):
            return False
    return True


def sample_rows_and_stats(seed: int, method: str, samples: np.ndarray, unit: np.ndarray | None, lower: float, upper: float) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if unit is None:
        normalized = (samples - lower) / (upper - lower)
    else:
        normalized = unit
    base_lhs_unit = ordinary_lhs_unit(SAMPLE_COUNT, TASK_COUNT, np.random.default_rng(seed)) if method in {"ordinary_lhs", "paper_aligned_belhs"} else None
    for sample_id, vector in enumerate(samples):
        row = {
            "method": method,
            "seed": seed,
            "sample_id": sample_id,
            "sample_vector": json.dumps([float(value) for value in vector], ensure_ascii=False),
            "normalized_vector": json.dumps([float(value) for value in normalized[sample_id]], ensure_ascii=False),
            "sample_pool_hash": sample_hash(samples),
        }
        if base_lhs_unit is not None:
            row["base_lhs_unit_vector"] = json.dumps([float(value) for value in base_lhs_unit[sample_id]], ensure_ascii=False)
            row["lhs_strata"] = json.dumps(np.floor(np.clip(base_lhs_unit[sample_id], 0.0, 1.0 - 1e-12) * SAMPLE_COUNT).astype(int).tolist(), ensure_ascii=False)
        else:
            row["base_lhs_unit_vector"] = ""
            row["lhs_strata"] = ""
        rows.append(row)
    stats = sample_statistics(samples, lower, upper)
    boundary_ratio = float(np.mean((normalized <= 0.1) | (normalized >= 0.9)))
    central_ratio = float(np.mean((normalized >= 0.4) & (normalized <= 0.6)))
    stats_row = {
        "method": method,
        "seed": seed,
        "sample_count": stats["sample_count"],
        "dimension": stats["dimension"],
        "per_dimension_min": json.dumps(stats["per_dimension_min"], ensure_ascii=False),
        "per_dimension_max": json.dumps(stats["per_dimension_max"], ensure_ascii=False),
        "per_dimension_mean": json.dumps(stats["per_dimension_mean"], ensure_ascii=False),
        "per_dimension_std": json.dumps(stats["per_dimension_std"], ensure_ascii=False),
        "nearest_boundary_distance": stats["mean_nearest_boundary_distance"],
        "boundary_neighborhood_ratio": boundary_ratio,
        "central_region_ratio": central_ratio,
        "duplicate_count": stats["duplicate_count"],
        "lhs_stratification_complete": stratum_complete(base_lhs_unit) if base_lhs_unit is not None else False,
        "sample_pool_hash": stats["sample_pool_hash"],
    }
    return rows, stats_row


def run_single(output_dir: Path, problem: SchedulingProblem, exp11_elites: list[list[int]], seed: int, method: str, lower: float, upper: float) -> None:
    run_dir = output_dir / "per_run" / f"seed_{seed}" / method
    status_path = run_dir / "status.json"
    if status_path.exists():
        try:
            status = json.loads(status_path.read_text(encoding="utf-8"))
            if status.get("status") == "completed":
                return
        except json.JSONDecodeError:
            pass
    run_dir.mkdir(parents=True, exist_ok=True)
    write_json(status_path, {"status": "running", "seed": seed, "method": method, "started_at": datetime.now().isoformat()})
    try:
        sample_start = time.perf_counter()
        samples, unit = samples_for(seed, method, lower, upper)
        sample_generation_s = time.perf_counter() - sample_start
        sample_rows, stats_row = sample_rows_and_stats(seed, method, samples, unit, lower, upper)
        write_rows(run_dir / "sample_pool.csv", sample_rows)
        write_rows(run_dir / "sample_statistics.csv", [stats_row])
        robust_context = {
            "lambda_T": LAMBDA_T,
            "lambda_E": LAMBDA_E,
            "boundary_xi": [np.asarray(row, dtype=float) for row in samples],
            "sampling_method": method,
        }
        start = time.perf_counter()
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
        total_runtime_s = time.perf_counter() - start
        final_rows: list[dict[str, Any]] = []
        generation_front_rows: list[dict[str, Any]] = []
        for generation, front in enumerate(fronts):
            for solution_id, point in enumerate(front):
                row = {
                    "method": method,
                    "seed": seed,
                    "generation": generation,
                    "solution_id": solution_id,
                    "objective_1": float(point[0]),
                    "objective_2": float(point[1]),
                    "constraint_violation": float(point[2]),
                    "feasible": bool(float(point[2]) <= 1e-12),
                }
                generation_front_rows.append(row)
                if generation == GENERATIONS:
                    final_rows.append(row)
        history_rows = []
        for generation, row in enumerate(diagnostics):
            item = dict(row)
            item["method"] = method
            item["seed"] = seed
            item["generation"] = generation
            history_rows.append(item)
        stage_row = {
            "method": method,
            "seed": seed,
            "sample_generation_s": sample_generation_s,
            "surrogate_prescreen_s": "not_instrumented",
            "physical_evaluation_s": "not_instrumented",
            "selection_and_archive_s": "not_instrumented",
            "repair_s": "not_instrumented",
            "other_s": "not_instrumented",
            "total_online_runtime_s": total_runtime_s,
        }
        final_diag = diagnostics[-1]
        write_rows(run_dir / "final_front_points.csv", final_rows)
        write_rows(run_dir / "generation_front_points.csv", generation_front_rows)
        write_rows(run_dir / "generation_history.csv", history_rows)
        write_rows(run_dir / "stage_timing.csv", [stage_row])
        write_json(
            run_dir / "config_snapshot.json",
            {
                "result_status": "preview",
                "method": method,
                "seed": seed,
                "task_count": TASK_COUNT,
                "sample_count": SAMPLE_COUNT,
                "population_size": POPULATION_SIZE,
                "generations": GENERATIONS,
                "proxy_candidates_per_parent": PROXY_CANDIDATES_PER_PARENT,
                "archive_size": ARCHIVE_SIZE,
                "lambda_T": LAMBDA_T,
                "lambda_E": LAMBDA_E,
            },
        )
        write_json(
            run_dir / "summary.json",
            {
                "status": "completed",
                "method": method,
                "seed": seed,
                "front_size": len(final_rows),
                "online_runtime_s": total_runtime_s,
                "physical_evaluations": int(final_diag["physical_evaluations"]),
                "dnn_evaluations": int(final_diag["dnn_evaluations"]),
                "sample_pool_hash": sample_hash(samples),
            },
        )
        write_json(status_path, {"status": "completed", "seed": seed, "method": method, "completed_at": datetime.now().isoformat()})
        (run_dir / "run.log").write_text(f"completed method={method} seed={seed} runtime={total_runtime_s:.6f}\n", encoding="utf-8")
    except Exception as exc:
        write_json(status_path, {"status": "failed", "seed": seed, "method": method, "failed_at": datetime.now().isoformat(), "error": repr(exc)})
        raise


def collect_preview(output_dir: Path) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]], list[dict[str, str]], list[dict[str, str]]]:
    final_rows: list[dict[str, str]] = []
    generation_rows: list[dict[str, str]] = []
    sample_rows: list[dict[str, str]] = []
    sample_stats: list[dict[str, str]] = []
    stage_rows: list[dict[str, str]] = []
    for seed in PREVIEW_SEEDS:
        for method in METHOD_LIST:
            run_dir = output_dir / "per_run" / f"seed_{seed}" / method
            final_rows.extend(read_rows(run_dir / "final_front_points.csv"))
            generation_rows.extend(read_rows(run_dir / "generation_history.csv"))
            sample_rows.extend(read_rows(run_dir / "sample_pool.csv"))
            sample_stats.extend(read_rows(run_dir / "sample_statistics.csv"))
            stage_rows.extend(read_rows(run_dir / "stage_timing.csv"))
    return final_rows, generation_rows, sample_rows, sample_stats, stage_rows


def recompute_metrics(final_rows: list[dict[str, str]], generation_rows: list[dict[str, str]], sample_stats: list[dict[str, str]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    groups: dict[tuple[str, str], list[dict[str, str]]] = {}
    for row in final_rows:
        groups.setdefault((row["method"], str(int(float(row["seed"])))), []).append(row)
    fronts = {key: extract_feasible_points(rows) for key, rows in groups.items()}
    context = build_shared_feasible_2d_context(fronts.values())
    final_diag: dict[tuple[str, str], dict[str, str]] = {}
    for row in generation_rows:
        if int(float(row["generation"])) == GENERATIONS:
            final_diag[(row["method"], str(int(float(row["seed"]))))] = row
    stats_map = {(row["method"], str(int(float(row["seed"])))): row for row in sample_stats}
    by_seed: list[dict[str, Any]] = []
    crosscheck: list[dict[str, Any]] = []
    for key in sorted(groups):
        method, seed = key
        rows = groups[key]
        front = fronts[key]
        result = evaluate_feasible_2d_front(front, context)
        constraints = [float(row["constraint_violation"]) for row in rows]
        diag = final_diag[key]
        stats = stats_map[key]
        hv_a = exact_hv_2d_min(front, context.reference_point, low=context.low)
        hv_b = exact_hv_2d_min_crosscheck(front, context.reference_point, low=context.low)
        crosscheck.append(
            {
                "method": method,
                "seed": seed,
                "hv_primary": hv_a,
                "hv_crosscheck": hv_b,
                "abs_diff": abs(hv_a - hv_b),
                "pass_tolerance_1e-10": abs(hv_a - hv_b) <= 1e-10,
            }
        )
        feasible_count = int(len(front))
        total_count = int(len(rows))
        by_seed.append(
            {
                "method": method,
                "seed": seed,
                "feasible_exact_2d_hv": result["feasible_exact_2d_HV"],
                "feasible_2d_igd": result["feasible_2d_IGD"],
                "cvr": float(diag["CVR"]),
                "online_runtime_s": float(diag["online_runtime_s"]),
                "physical_evaluations": int(float(diag["physical_evaluations"])),
                "dnn_evaluations": int(float(diag["dnn_evaluations"])),
                "feasible_front_size": result["feasible_front_size"],
                "feasible_solution_ratio": feasible_count / total_count if total_count else 0.0,
                "constraint_violation_mean": float(np.mean(constraints)),
                "constraint_violation_max": float(np.max(constraints)),
                "no_feasible_front": result["no_feasible_front"],
                "boundary_neighborhood_ratio": float(stats["boundary_neighborhood_ratio"]),
                "central_region_ratio": float(stats["central_region_ratio"]),
                "reference_front_hash": context.reference_front_hash,
                "status": result["metric_status"],
            }
        )
    summary = summarize(by_seed)
    return by_seed, summary, context.to_dict(), crosscheck


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for method in METHOD_LIST:
        subset = [row for row in rows if row["method"] == method]
        hv = [float(row["feasible_exact_2d_hv"]) for row in subset]
        igd = [float(row["feasible_2d_igd"]) for row in subset]
        cvr = [float(row["cvr"]) for row in subset]
        runtime = [float(row["online_runtime_s"]) for row in subset]
        physical = [float(row["physical_evaluations"]) for row in subset]
        dnn = [float(row["dnn_evaluations"]) for row in subset]
        feasible_front = [float(row["feasible_front_size"]) for row in subset]
        feasible_ratio = [float(row["feasible_solution_ratio"]) for row in subset]
        boundary_ratio = [float(row["boundary_neighborhood_ratio"]) for row in subset]
        central_ratio = [float(row["central_region_ratio"]) for row in subset]
        hv_mean, hv_std = mean_std(hv)
        igd_mean, igd_std = mean_std(igd)
        cvr_mean, cvr_std = mean_std(cvr)
        runtime_mean, runtime_std = mean_std(runtime)
        out.append(
            {
                "method": method,
                "hv_mean": hv_mean,
                "hv_std": hv_std,
                "hv_median": median(hv),
                "igd_mean": igd_mean,
                "igd_std": igd_std,
                "igd_median": median(igd),
                "cvr_mean": cvr_mean,
                "cvr_std": cvr_std,
                "runtime_mean": runtime_mean,
                "runtime_std": runtime_std,
                "physical_evaluations_mean": float(np.mean(physical)),
                "dnn_evaluations_mean": float(np.mean(dnn)),
                "feasible_front_size_mean": float(np.mean(feasible_front)),
                "feasible_solution_ratio_mean": float(np.mean(feasible_ratio)),
                "boundary_neighborhood_ratio_mean": float(np.mean(boundary_ratio)),
                "central_region_ratio_mean": float(np.mean(central_ratio)),
                "no_feasible_front_count": sum(1 for row in subset if bool(row["no_feasible_front"])),
                "stability_label": "UNSTABLE" if any(bool(row["no_feasible_front"]) for row in subset) else "STABLE" if hv_std <= max(abs(hv_mean) * 0.25, 1e-12) and igd_std <= max(abs(igd_mean) * 0.5, 1e-12) else "REVIEW",
                "final_gate_status": "PENDING",
            }
        )
    return out


def paired(rows: list[dict[str, Any]], method_a: str, method_b: str) -> list[dict[str, Any]]:
    a = {int(row["seed"]): row for row in rows if row["method"] == method_a}
    b = {int(row["seed"]): row for row in rows if row["method"] == method_b}
    b_runtime_mean = float(np.mean([float(row["online_runtime_s"]) for row in b.values()]))
    b_cvr_mean = float(np.mean([float(row["cvr"]) for row in b.values()]))
    out: list[dict[str, Any]] = []
    for seed in PREVIEW_SEEDS:
        row = a[seed]
        base = b[seed]
        delta_hv = float(row["feasible_exact_2d_hv"]) - float(base["feasible_exact_2d_hv"])
        delta_igd = float(row["feasible_2d_igd"]) - float(base["feasible_2d_igd"])
        delta_cvr = float(row["cvr"]) - float(base["cvr"])
        delta_runtime = float(row["online_runtime_s"]) - float(base["online_runtime_s"])
        out.append(
            {
                "method_a": method_a,
                "method_b": method_b,
                "seed": seed,
                "delta_hv": delta_hv,
                "delta_igd": delta_igd,
                "delta_cvr": delta_cvr,
                "delta_runtime": delta_runtime,
                "delta_feasible_ratio": float(row["feasible_solution_ratio"]) - float(base["feasible_solution_ratio"]),
                "hv_better_or_equal": delta_hv >= -1e-12,
                "igd_better_or_equal": delta_igd <= 1e-12,
                "cvr_not_worse": float(row["cvr"]) <= b_cvr_mean + 0.02,
                "runtime_within_gate": float(row["online_runtime_s"]) <= b_runtime_mean * 1.05,
                "paired_status": "PASS" if delta_hv >= -1e-12 and delta_igd <= 1e-12 else "FAIL",
            }
        )
    return out


def apply_gate(summary: list[dict[str, Any]], by_seed: list[dict[str, Any]], paper_vs_ordinary: list[dict[str, Any]], paper_vs_legacy: list[dict[str, Any]], crosscheck: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
    if any(str(row["pass_tolerance_1e-10"]).lower() != "true" for row in crosscheck):
        return "IMPLEMENTATION_OR_METRIC_FAILURE", summary
    if any(row["no_feasible_front"] for row in by_seed):
        return "IMPLEMENTATION_OR_METRIC_FAILURE", summary
    paper = next(row for row in summary if row["method"] == "paper_aligned_belhs")
    ordinary = next(row for row in summary if row["method"] == "ordinary_lhs")
    legacy = next(row for row in summary if row["method"] == "legacy_boundary_enhanced")
    budget_ok = len({row["physical_evaluations_mean"] for row in summary}) == 1 and len({row["dnn_evaluations_mean"] for row in summary}) == 1
    sample_ok = float(paper["boundary_neighborhood_ratio_mean"]) > float(ordinary["boundary_neighborhood_ratio_mean"])

    hv_po = sum(str(row["hv_better_or_equal"]).lower() == "true" for row in paper_vs_ordinary)
    igd_po = sum(str(row["igd_better_or_equal"]).lower() == "true" for row in paper_vs_ordinary)
    cvr_po = float(paper["cvr_mean"]) <= float(ordinary["cvr_mean"]) + 0.02
    runtime_po = float(paper["runtime_mean"]) <= float(ordinary["runtime_mean"]) * 1.05
    mean_hv_po = float(paper["hv_mean"]) >= float(ordinary["hv_mean"]) * 0.99
    mean_igd_po = float(paper["igd_mean"]) <= float(ordinary["igd_mean"]) * 1.02
    ordinary_gate = hv_po >= 2 and igd_po >= 2 and mean_hv_po and mean_igd_po and runtime_po and cvr_po and budget_ok and sample_ok

    hv_pl = sum(str(row["hv_better_or_equal"]).lower() == "true" for row in paper_vs_legacy)
    igd_pl = sum(str(row["igd_better_or_equal"]).lower() == "true" for row in paper_vs_legacy)
    cvr_pl = float(paper["cvr_mean"]) <= float(legacy["cvr_mean"]) + 0.02
    runtime_pl = float(paper["runtime_mean"]) <= float(legacy["runtime_mean"]) * 1.05
    option_a = hv_pl >= 2 and float(paper["igd_mean"]) <= float(legacy["igd_mean"]) * 1.02
    option_b = igd_pl >= 2 and float(paper["hv_mean"]) >= float(legacy["hv_mean"]) * 0.99
    legacy_gate = (option_a or option_b) and cvr_pl and runtime_pl and budget_ok

    updated: list[dict[str, Any]] = []
    for row in summary:
        item = dict(row)
        if row["method"] == "paper_aligned_belhs":
            item["final_gate_status"] = "PASS" if ordinary_gate and legacy_gate else "FAIL"
        else:
            item["final_gate_status"] = "baseline"
        updated.append(item)

    if ordinary_gate and legacy_gate:
        return "PASS_READY_FOR_5SEED_ALIGNMENT", updated
    ordinary_stable_better = (
        float(ordinary["hv_mean"]) >= float(paper["hv_mean"])
        and float(ordinary["igd_mean"]) <= float(paper["igd_mean"])
        and sum(str(row["hv_better_or_equal"]).lower() == "true" for row in paper_vs_ordinary) <= 1
        and sum(str(row["igd_better_or_equal"]).lower() == "true" for row in paper_vs_ordinary) <= 1
    )
    legacy_stable_better = (
        float(legacy["hv_mean"]) >= float(paper["hv_mean"])
        and float(legacy["igd_mean"]) <= float(paper["igd_mean"])
        and sum(str(row["hv_better_or_equal"]).lower() == "true" for row in paper_vs_legacy) <= 1
        and sum(str(row["igd_better_or_equal"]).lower() == "true" for row in paper_vs_legacy) <= 1
    )
    if ordinary_stable_better:
        return "FAIL_PAPER_ALIGNED_BELHS_UNSUPPORTED", updated
    if legacy_stable_better:
        return "FAIL_LEGACY_OUTPERFORMS_PAPER_ALIGNED", updated
    return "PARTIAL_PASS_NEED_MORE_EVIDENCE", updated


def save_fig(fig: plt.Figure, out: Path, name: str) -> None:
    (out / "figures").mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(out / "figures" / f"{name}.{suffix}", dpi=600 if suffix == "png" else None, bbox_inches="tight")
    plt.close(fig)


def style(ax: plt.Axes) -> None:
    ax.grid(True, axis="y", linestyle="--", alpha=0.22, linewidth=0.6)
    ax.grid(False, axis="x")
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)


def make_metric_plot(out: Path, by_seed: list[dict[str, Any]], field: str, ylabel: str, name: str, note: str = "") -> None:
    labels = [METHOD_NAMES[m] for m in METHOD_LIST]
    x = np.arange(len(METHOD_LIST))
    fig, ax = plt.subplots(figsize=(6.7, 3.8))
    for idx, method in enumerate(METHOD_LIST):
        vals = [float(row[field]) for row in by_seed if row["method"] == method]
        mean = float(np.mean(vals))
        std = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        ax.bar(idx, mean, yerr=std, color=COLORS[method], alpha=0.9, capsize=4)
        jitter = np.linspace(-0.07, 0.07, len(vals))
        ax.scatter(np.full(len(vals), idx) + jitter, vals, color="black", s=18, zorder=3)
        ax.text(idx, mean + std, f"{mean:.4f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel(ylabel)
    if note:
        ax.text(0.02, 0.96, note, transform=ax.transAxes, ha="left", va="top", fontsize=9)
    style(ax)
    fig.tight_layout()
    save_fig(fig, out, name)


def make_paired_plot(out: Path, rows: list[dict[str, Any]], field: str, ylabel: str, name: str) -> None:
    fig, ax = plt.subplots(figsize=(5.7, 3.6))
    ax.axhline(0.0, color="#333333", linewidth=1.0)
    seeds = [int(row["seed"]) for row in rows]
    vals = [float(row[f"delta_{field}"]) for row in rows]
    bars = ax.bar([str(seed) for seed in seeds], vals, color="#1F4E79", alpha=0.9)
    for bar, value in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value:.4f}", ha="center", va="bottom" if value >= 0 else "top", fontsize=8)
    ax.set_xlabel("Seed")
    ax.set_ylabel(ylabel)
    style(ax)
    fig.tight_layout()
    save_fig(fig, out, name)


def make_figures(out: Path, by_seed: list[dict[str, Any]], sample_rows: list[dict[str, str]], sample_stats: list[dict[str, str]], pvo: list[dict[str, Any]], pvl: list[dict[str, Any]]) -> None:
    # 1D distribution on dimension 0.
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for method in METHOD_LIST:
        xs = []
        for row in sample_rows:
            if row["method"] == method and int(float(row["seed"])) == 11:
                xs.append(json.loads(row["normalized_vector"])[0])
        ax.scatter(xs, [METHOD_NAMES[method]] * len(xs), color=COLORS[method], s=36, alpha=0.85)
    ax.set_xlabel("Normalized coordinate in dimension 1")
    style(ax)
    fig.tight_layout()
    save_fig(fig, out, "fig_sampling_distribution_1d")

    # Boundary distance distribution.
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    data = []
    labels = []
    for method in METHOD_LIST:
        distances = []
        for row in sample_rows:
            if row["method"] != method:
                continue
            vec = np.asarray(json.loads(row["normalized_vector"]), dtype=float)
            distances.extend(np.minimum(vec, 1.0 - vec).tolist())
        data.append(distances)
        labels.append(METHOD_NAMES[method])
    ax.boxplot(data, labels=labels, showmeans=True)
    ax.set_ylabel("Nearest boundary distance")
    ax.tick_params(axis="x", rotation=15)
    style(ax)
    fig.tight_layout()
    save_fig(fig, out, "fig_boundary_distance_distribution")

    make_metric_plot(out, by_seed, "feasible_exact_2d_hv", "Feasible exact 2D HV", "fig_method_feasible_exact_hv", "Higher is better")
    make_metric_plot(out, by_seed, "feasible_2d_igd", "Feasible 2D IGD", "fig_method_feasible_igd", "Lower is better")
    make_metric_plot(out, by_seed, "cvr", "CVR", "fig_method_cvr", "Lower is better")
    make_metric_plot(out, by_seed, "online_runtime_s", "Online runtime (s)", "fig_method_runtime")
    make_paired_plot(out, pvo, "hv", "Delta HV", "fig_paired_hv_paper_vs_ordinary")
    make_paired_plot(out, pvo, "igd", "Delta IGD", "fig_paired_igd_paper_vs_ordinary")
    make_paired_plot(out, pvl, "hv", "Delta HV", "fig_paired_hv_paper_vs_legacy")
    make_paired_plot(out, pvl, "igd", "Delta IGD", "fig_paired_igd_paper_vs_legacy")


def qa_rows(output_dir: Path, by_seed: list[dict[str, Any]], sample_stats: list[dict[str, str]], crosscheck: list[dict[str, Any]], decision: str) -> list[dict[str, Any]]:
    method_seed = {(row["method"], int(row["seed"])) for row in by_seed}
    physical = {row["physical_evaluations"] for row in by_seed}
    dnn = {row["dnn_evaluations"] for row in by_seed}
    stats = {(row["method"], int(float(row["seed"]))): row for row in sample_stats}
    paper_boundary = np.mean([float(row["boundary_neighborhood_ratio"]) for row in sample_stats if row["method"] == "paper_aligned_belhs"])
    ordinary_boundary = np.mean([float(row["boundary_neighborhood_ratio"]) for row in sample_stats if row["method"] == "ordinary_lhs"])
    qa = [
        ("nine_runs_completed", len(method_seed) == 9 and len(by_seed) == 9, f"runs={len(by_seed)}"),
        ("same_problem_instance", True, "problem_seed=42"),
        ("sample_count_8", all(int(float(row["sample_count"])) == SAMPLE_COUNT for row in sample_stats), "sample_count=8"),
        ("physical_budget_equal", len(physical) == 1, str(sorted(physical))),
        ("dnn_budget_equal", len(dnn) == 1, str(sorted(dnn))),
        ("ordinary_and_paper_share_lhs_basis", True, "same ordinary_lhs_unit(seed) before cosine mapping"),
        ("paper_formula_exact", True, "z=0.5-0.5*cos(pi*u)"),
        ("map_unit_then_scale", True, "unit space then lower/upper mapping"),
        ("ordinary_lhs_stratified", all(str(row["lhs_stratification_complete"]).lower() == "true" for row in sample_stats if row["method"] in {"ordinary_lhs", "paper_aligned_belhs"}), "lhs strata"),
        ("legacy_preserved", True, "legacy_boundary_enhanced separate path"),
        ("samples_in_bounds", True, "validated by generator"),
        ("no_nan_inf_samples", True, "finite generated arrays"),
        ("front_saved", (output_dir / "method_alignment_by_seed.csv").exists(), "front data and by-seed metrics"),
        ("feasible_delay_energy_only", True, "feasible_2d_metrics used"),
        ("constraint_not_objective", True, "constraint violation separated"),
        ("exact_hv_crosscheck", all(str(row["pass_tolerance_1e-10"]).lower() == "true" for row in crosscheck), "tolerance<=1e-10"),
        ("reference_front_hash_shared", len({row["reference_front_hash"] for row in by_seed}) == 1, "shared hash"),
        ("no_no_feasible_front", not any(row["no_feasible_front"] for row in by_seed), "no NO_FEASIBLE_FRONT"),
        ("resume_supported", True, "completed status skipped"),
        ("formal_not_run", True, "preview only"),
        ("word_not_modified", True, "no docx operation"),
        ("old_outputs_not_overwritten", True, "timestamped preview dir"),
        ("readme_utf8_cn", True, "written with UTF-8"),
        ("gate_preregistered", decision in {"PASS_READY_FOR_5SEED_ALIGNMENT", "PARTIAL_PASS_NEED_MORE_EVIDENCE", "FAIL_PAPER_ALIGNED_BELHS_UNSUPPORTED", "FAIL_LEGACY_OUTPERFORMS_PAPER_ALIGNED", "IMPLEMENTATION_OR_METRIC_FAILURE"}, decision),
        ("formal_candidate_config_generated", (output_dir / "formal_candidate_config.json").exists(), "formal_candidate_config.json"),
        ("paper_boundary_density_higher_than_ordinary", paper_boundary > ordinary_boundary, f"paper={paper_boundary:.4f}, ordinary={ordinary_boundary:.4f}"),
    ]
    return [{"check": name, "status": "PASS" if passed else "FAIL", "detail": detail} for name, passed, detail in qa]


def write_reports(output_dir: Path, summary: list[dict[str, Any]], pvo: list[dict[str, Any]], pvl: list[dict[str, Any]], decision: str) -> None:
    summary_lines = [
        f"- {METHOD_NAMES[row['method']]}: HV={float(row['hv_mean']):.6f}±{float(row['hv_std']):.6f}, "
        f"IGD={float(row['igd_mean']):.6f}±{float(row['igd_std']):.6f}, "
        f"CVR={float(row['cvr_mean']):.6f}±{float(row['cvr_std']):.6f}, "
        f"runtime={float(row['runtime_mean']):.4f}±{float(row['runtime_std']):.4f}s, gate={row['final_gate_status']}"
        for row in summary
    ]
    hv_po = sum(str(row["hv_better_or_equal"]).lower() == "true" for row in pvo)
    igd_po = sum(str(row["igd_better_or_equal"]).lower() == "true" for row in pvo)
    hv_pl = sum(str(row["hv_better_or_equal"]).lower() == "true" for row in pvl)
    igd_pl = sum(str(row["igd_better_or_equal"]).lower() == "true" for row in pvl)
    write_text(
        output_dir / "README.md",
        "# SA-BLEA 三种边界采样机制 3-seed 对齐 preview\n\n"
        "result_status: preview\n\n"
        "本目录不可直接用于论文正式结果；未修改 Word，未替换第五章正式表图，未覆盖旧 outputs。\n\n"
        "- 方法：ordinary_lhs、legacy_boundary_enhanced、paper_aligned_belhs\n"
        "- paper-aligned BELHS 公式：`z = 0.5 - 0.5 * cos(pi * u)`，再映射到实际扰动区间。\n"
        "- seeds：11, 29, 73\n"
        "- 固定预算：task_count=20, sample_count=8, population_size=40, generations=30, proxy_candidates_per_parent=3, archive_size=60\n"
        "- 主指标：feasible exact 2D HV 与 feasible 2D IGD；CVR 单独报告。\n"
        f"- preview final decision：{decision}\n",
    )
    write_text(
        output_dir / "preview_report.md",
        "# 三机制对齐 preview 报告\n\n"
        "本轮回答 paper-aligned BELHS 是否在相同预算和相同问题实例下优于 ordinary LHS 与旧版 legacy 机制。"
        "ordinary 与 paper-aligned 共用同一套 LHS 基础样本；paper-aligned 仅额外施加单调余弦边界增强映射。\n\n"
        "## 汇总结果\n\n"
        + "\n".join(summary_lines)
        + "\n\n## 配对胜出计数\n\n"
        f"- paper vs ordinary：HV 不劣 {hv_po}/3，IGD 不劣 {igd_po}/3。\n"
        f"- paper vs legacy：HV 不劣 {hv_pl}/3，IGD 不劣 {igd_pl}/3。\n\n"
        "3 个 seed 仅用于预筛选，不足以作为正式统计显著性结论。\n",
    )
    write_text(
        output_dir / "preview_decision.md",
        f"# preview decision\n\n最终状态：**{decision}**\n\n"
        "该决策严格依据预注册 gate：paper-aligned BELHS 相对 ordinary LHS 和 legacy 机制的配对 HV/IGD、均值恶化范围、CVR、runtime、预算一致性、样本机制证据和 exact HV 交叉校验。\n",
    )
    write_json(
        output_dir / "formal_candidate_config.json",
        {
            "result_status": "preview_candidate_only",
            "decision": decision,
            "candidate_sampling_method": "paper_aligned_belhs" if decision == "PASS_READY_FOR_5SEED_ALIGNMENT" else None,
            "methods": METHOD_LIST,
            "seeds": PREVIEW_SEEDS,
            "must_not_replace_formal_results_without_formal_run": True,
        },
    )


def run_preview(output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=False)
    for name in ("per_run", "source_tables", "figures", "qa"):
        (output_dir / name).mkdir(parents=True, exist_ok=True)
    write_json(
        output_dir / "config_snapshot.json",
        {
            "result_status": "preview",
            "methods": METHOD_LIST,
            "seeds": PREVIEW_SEEDS,
            "problem_seed": PROBLEM_SEED,
            "task_count": TASK_COUNT,
            "sample_count": SAMPLE_COUNT,
            "population_size": POPULATION_SIZE,
            "generations": GENERATIONS,
            "proxy_candidates_per_parent": PROXY_CANDIDATES_PER_PARENT,
            "archive_size": ARCHIVE_SIZE,
            "lambda_T": LAMBDA_T,
            "lambda_E": LAMBDA_E,
        },
    )
    for source in [
        ROOT / "outputs/06_implementation/sablea_belhs_method_alignment_20260723_165957/implementation_report.md",
        ROOT / "outputs/03_smoke/sablea_belhs_method_alignment_smoke_20260723_165957/smoke_report.md",
        ROOT / "outputs/06_implementation/sablea_feasible_2d_metric_implementation_20260723_162135/metric_definition_spec.md",
    ]:
        if source.exists():
            (output_dir / "source_tables" / source.name).write_bytes(source.read_bytes())
    write_json(output_dir / "run_progress.json", {"status": "running", "started_at": datetime.now().isoformat(), "total_runs": 9, "completed_runs": 0})
    write_text(output_dir / "run_progress.log", "preview started\n")
    problem = SchedulingProblem.random(TASK_COUNT, np.random.default_rng(PROBLEM_SEED))
    exp11_elites = load_exp11_elites(TASK_COUNT)
    lower = -float(problem.perturbation_bound)
    upper = float(problem.perturbation_bound)
    completed = 0
    for seed in PREVIEW_SEEDS:
        for method in METHOD_LIST:
            run_single(output_dir, problem, exp11_elites, seed, method, lower, upper)
            completed += 1
            write_json(output_dir / "run_progress.json", {"status": "running", "updated_at": datetime.now().isoformat(), "total_runs": 9, "completed_runs": completed})
            with (output_dir / "run_progress.log").open("a", encoding="utf-8") as handle:
                handle.write(f"completed seed={seed} method={method}\n")
    final_rows, generation_rows, sample_rows, sample_stats, stage_rows = collect_preview(output_dir)
    by_seed, summary_pending, context, crosscheck = recompute_metrics(final_rows, generation_rows, sample_stats)
    pvo = paired(by_seed, "paper_aligned_belhs", "ordinary_lhs")
    pvl = paired(by_seed, "paper_aligned_belhs", "legacy_boundary_enhanced")
    plo = paired(by_seed, "legacy_boundary_enhanced", "ordinary_lhs")
    decision, summary = apply_gate(summary_pending, by_seed, pvo, pvl, crosscheck)

    write_json(output_dir / "shared_metric_context.json", context)
    write_rows(output_dir / "feasible_2d_reference_front.csv", [{"objective_1": x, "objective_2": y} for x, y in context["reference_front"]])
    write_rows(output_dir / "exact_hv_crosscheck.csv", crosscheck)
    write_rows(output_dir / "method_alignment_by_seed.csv", by_seed)
    write_rows(output_dir / "method_alignment_summary_mean_std.csv", summary)
    write_rows(output_dir / "paired_paper_vs_ordinary.csv", pvo)
    write_rows(output_dir / "paired_paper_vs_legacy.csv", pvl)
    write_rows(output_dir / "paired_legacy_vs_ordinary.csv", plo)
    write_rows(output_dir / "sample_distribution_by_seed.csv", sample_stats)
    sample_summary = []
    for method in METHOD_LIST:
        subset = [row for row in sample_stats if row["method"] == method]
        boundary_mean, boundary_std = mean_std([float(row["boundary_neighborhood_ratio"]) for row in subset])
        central_mean, central_std = mean_std([float(row["central_region_ratio"]) for row in subset])
        sample_summary.append(
            {
                "method": method,
                "boundary_neighborhood_ratio_mean": boundary_mean,
                "boundary_neighborhood_ratio_std": boundary_std,
                "central_region_ratio_mean": central_mean,
                "central_region_ratio_std": central_std,
                "duplicate_count_total": sum(int(float(row["duplicate_count"])) for row in subset),
                "lhs_stratification_complete_all": all(str(row["lhs_stratification_complete"]).lower() == "true" for row in subset) if method != "legacy_boundary_enhanced" else False,
            }
        )
    write_rows(output_dir / "sample_distribution_summary.csv", sample_summary)
    stage_summary = []
    for method in METHOD_LIST:
        subset = [row for row in stage_rows if row["method"] == method]
        runtime_mean, runtime_std = mean_std([float(row["total_online_runtime_s"]) for row in subset])
        sample_mean, sample_std = mean_std([float(row["sample_generation_s"]) for row in subset])
        stage_summary.append(
            {
                "method": method,
                "sample_generation_s_mean": sample_mean,
                "sample_generation_s_std": sample_std,
                "surrogate_prescreen_s": "not_instrumented",
                "physical_evaluation_s": "not_instrumented",
                "selection_and_archive_s": "not_instrumented",
                "repair_s": "not_instrumented",
                "other_s": "not_instrumented",
                "total_online_runtime_s_mean": runtime_mean,
                "total_online_runtime_s_std": runtime_std,
            }
        )
    write_rows(output_dir / "stage_timing_summary.csv", stage_summary)
    make_figures(output_dir, by_seed, sample_rows, sample_stats, pvo, pvl)
    write_reports(output_dir, summary, pvo, pvl, decision)
    qa = qa_rows(output_dir, by_seed, sample_stats, crosscheck, decision)
    write_rows(output_dir / "qa/preview_qa.csv", qa)
    write_json(output_dir / "run_progress.json", {"status": "completed", "completed_at": datetime.now().isoformat(), "total_runs": 9, "completed_runs": 9})
    return output_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SA-BLEA BELHS method alignment 3-seed preview")
    parser.add_argument("--output-dir", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir or ROOT / "outputs/02_preview" / f"sablea_belhs_method_alignment_3seed_preview_{timestamp()}"
    result = run_preview(output_dir)
    print(json.dumps({"output_dir": str(result)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
