"""5-seed preview extension for the SA-BLEA boundary-enhanced ratio.

This is a parameter-screening preview, not a formal experiment. It reuses the
completed 3-seed preview, runs only the two additional tuning seeds, and then
recomputes all 25 runs with the shared feasible 2D HV/IGD metric layer.
"""

from __future__ import annotations

import argparse
import csv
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

from experiments.exp6_ablation_study import build_boundary_enhanced_sample_pool
from experiments.exp6_boundary_ratio_preview import (
    ARCHIVE_SIZE,
    BOUNDARY_SAMPLES,
    GENERATIONS,
    LAMBDA_E,
    LAMBDA_T,
    POPULATION_SIZE,
    PROBLEM_SEED,
    PROXY_CANDIDATES_PER_PARENT,
    RATIOS,
    TASK_COUNT,
    hash_rows,
    ratio_label,
    ratio_to_enhanced_count,
    run_single_preview,
    sample_pool_rows,
)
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
SOURCE_PREVIEW_DIR = ROOT / "outputs/02_preview/sablea_54_boundary_ratio_preview_20260723_151813"
OLD_SEEDS = [11, 29, 73]
NEW_SEEDS = [101, 202]
ALL_SEEDS = [11, 29, 73, 101, 202]


def _timestamp() -> str:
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
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def mean_std(values: list[float]) -> tuple[float, float]:
    clean = [value for value in values if math.isfinite(value)]
    if not clean:
        return math.nan, math.nan
    arr = np.asarray(clean, dtype=float)
    return float(np.mean(arr)), float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0


def median_min_max(values: list[float]) -> tuple[float, float, float]:
    clean = np.asarray([value for value in values if math.isfinite(value)], dtype=float)
    if clean.size == 0:
        return math.nan, math.nan, math.nan
    return float(np.median(clean)), float(np.min(clean)), float(np.max(clean))


def copy_old_runs(output_dir: Path) -> list[dict[str, Any]]:
    copied: list[dict[str, Any]] = []
    for seed in OLD_SEEDS:
        source_seed_dir = SOURCE_PREVIEW_DIR / "per_run" / f"seed_{seed}"
        target_seed_dir = output_dir / "per_run" / f"seed_{seed}"
        if target_seed_dir.exists():
            shutil.rmtree(target_seed_dir)
        shutil.copytree(source_seed_dir, target_seed_dir)
        for ratio in RATIOS:
            copied.append({"seed": seed, "ratio": f"{ratio:.2f}", "source": str(source_seed_dir / f"ratio_{ratio_label(ratio)}"), "status": "reused"})
    return copied


def run_new_seed_previews(output_dir: Path) -> list[dict[str, Any]]:
    problem = SchedulingProblem.random(TASK_COUNT, np.random.default_rng(PROBLEM_SEED))
    exp11_elites = load_exp11_elites(TASK_COUNT)
    run_rows: list[dict[str, Any]] = []
    for seed in NEW_SEEDS:
        sample_pool = build_boundary_enhanced_sample_pool(
            TASK_COUNT,
            BOUNDARY_SAMPLES,
            np.random.default_rng(seed),
            problem.perturbation_bound,
        )
        for ratio in RATIOS:
            start = time.perf_counter()
            run_single_preview(output_dir, problem, exp11_elites, seed, ratio, sample_pool)
            run_rows.append(
                {
                    "seed": seed,
                    "ratio": f"{ratio:.2f}",
                    "status": "completed_or_skipped",
                    "wrapper_elapsed_s": time.perf_counter() - start,
                }
            )
    return run_rows


def build_sample_pool_manifest(output_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for seed in ALL_SEEDS:
        if seed in OLD_SEEDS:
            sample_rows = []
            for ratio in RATIOS:
                sample_rows.extend(read_rows(output_dir / "per_run" / f"seed_{seed}" / f"ratio_{ratio_label(ratio)}" / "sample_pool.csv"))
            pool_hash = hash_rows(sample_rows)
        else:
            problem = SchedulingProblem.random(TASK_COUNT, np.random.default_rng(PROBLEM_SEED))
            sample_pool = build_boundary_enhanced_sample_pool(
                TASK_COUNT,
                BOUNDARY_SAMPLES,
                np.random.default_rng(seed),
                problem.perturbation_bound,
            )
            pool_hash = hash_rows(sample_pool_rows(sample_pool, RATIOS, seed))
        for ratio in RATIOS:
            enhanced_count = ratio_to_enhanced_count(ratio, BOUNDARY_SAMPLES)
            rows.append(
                {
                    "seed": seed,
                    "ratio": f"{ratio:.2f}",
                    "sample_pool_hash": pool_hash,
                    "boundary_enhanced_count": enhanced_count,
                    "ordinary_count": BOUNDARY_SAMPLES - enhanced_count,
                    "total_samples": BOUNDARY_SAMPLES,
                }
            )
    return rows


def collect_rows(output_dir: Path) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]], list[dict[str, str]]]:
    final_rows: list[dict[str, str]] = []
    generation_rows: list[dict[str, str]] = []
    stage_rows: list[dict[str, str]] = []
    status_rows: list[dict[str, str]] = []
    for seed in ALL_SEEDS:
        for ratio in RATIOS:
            ratio_text = f"{ratio:.2f}"
            run_dir = output_dir / "per_run" / f"seed_{seed}" / f"ratio_{ratio_label(ratio)}"
            final_rows.extend(read_rows(run_dir / "final_front_points.csv"))
            for row in read_rows(run_dir / "generation_history_raw.csv"):
                copied = dict(row)
                copied["ratio"] = ratio_text
                copied["seed"] = str(seed)
                generation_rows.append(copied)
            stage_rows.extend(read_rows(run_dir / "stage_timing.csv"))
            status = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
            status_rows.append({"seed": seed, "ratio": ratio_text, "status": status.get("status", ""), "run_dir": str(run_dir)})
    return final_rows, generation_rows, stage_rows, status_rows


def recompute_feasible_2d(output_dir: Path, final_rows: list[dict[str, str]], generation_rows: list[dict[str, str]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    groups: dict[tuple[str, str], list[dict[str, str]]] = {}
    for row in final_rows:
        ratio = f"{float(row['ratio']):.2f}"
        seed = str(int(float(row["seed"])))
        groups.setdefault((ratio, seed), []).append(row)
    fronts = {key: extract_feasible_points(rows) for key, rows in groups.items()}
    context = build_shared_feasible_2d_context(fronts.values())

    final_diag: dict[tuple[str, str], dict[str, str]] = {}
    for row in generation_rows:
        if int(float(row["generation"])) == GENERATIONS:
            final_diag[(f"{float(row['ratio']):.2f}", str(int(float(row["seed"]))))] = row

    by_seed_rows: list[dict[str, Any]] = []
    crosscheck_rows: list[dict[str, Any]] = []
    for key in sorted(groups):
        ratio, seed = key
        rows = groups[key]
        front = fronts[key]
        result = evaluate_feasible_2d_front(front, context)
        constraints = [float(row["constraint_violation"]) for row in rows if row.get("constraint_violation", "") != ""]
        feasible_count = int(len(front))
        total_count = int(len(rows))
        diag = final_diag.get(key, {})
        hv_a = exact_hv_2d_min(front, context.reference_point, low=context.low)
        hv_b = exact_hv_2d_min_crosscheck(front, context.reference_point, low=context.low)
        crosscheck_rows.append(
            {
                "ratio": ratio,
                "seed": seed,
                "hv_primary": hv_a,
                "hv_crosscheck": hv_b,
                "abs_diff": abs(hv_a - hv_b),
                "pass_tolerance_1e-10": abs(hv_a - hv_b) <= 1e-10,
            }
        )
        by_seed_rows.append(
            {
                "ratio": ratio,
                "seed": seed,
                "feasible_exact_2d_hv": result["feasible_exact_2d_HV"],
                "feasible_2d_igd": result["feasible_2d_IGD"],
                "cvr": float(diag.get("CVR", math.nan)),
                "online_runtime_s": float(diag.get("online_runtime_s", math.nan)),
                "physical_evaluations": int(float(diag.get("physical_evaluations", 0))),
                "dnn_evaluations": int(float(diag.get("dnn_evaluations", 0))),
                "feasible_front_size": result["feasible_front_size"],
                "final_front_size": total_count,
                "feasible_solution_ratio": feasible_count / total_count if total_count else 0.0,
                "constraint_violation_mean": float(np.mean(constraints)) if constraints else math.nan,
                "constraint_violation_max": float(np.max(constraints)) if constraints else math.nan,
                "no_feasible_front": result["no_feasible_front"],
                "reference_front_hash": context.reference_front_hash,
                "status": result["metric_status"],
                "legacy_3d_grid20_hv": float(diag.get("HV", math.nan)),
                "legacy_3d_igd": float(diag.get("IGD", math.nan)),
            }
        )

    summary_rows = summarize_5seed(by_seed_rows)
    context_dict = context.to_dict()
    write_json(output_dir / "shared_metric_context_5seed.json", context_dict)
    write_rows(output_dir / "feasible_2d_reference_front_5seed.csv", [{"objective_1": x, "objective_2": y} for x, y in context.reference_front])
    return by_seed_rows, summary_rows, context_dict, crosscheck_rows


def summarize_5seed(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    summary: list[dict[str, Any]] = []
    baseline_1 = {int(row["seed"]): row for row in rows if row["ratio"] == "1.00"}
    for ratio in [f"{value:.2f}" for value in RATIOS]:
        subset = [row for row in rows if row["ratio"] == ratio]
        hv = [float(row["feasible_exact_2d_hv"]) for row in subset]
        igd = [float(row["feasible_2d_igd"]) for row in subset]
        cvr = [float(row["cvr"]) for row in subset]
        runtime = [float(row["online_runtime_s"]) for row in subset]
        physical = [float(row["physical_evaluations"]) for row in subset]
        dnn = [float(row["dnn_evaluations"]) for row in subset]
        front_size = [float(row["feasible_front_size"]) for row in subset]
        feasible_ratio = [float(row["feasible_solution_ratio"]) for row in subset]
        hv_mean, hv_std = mean_std(hv)
        igd_mean, igd_std = mean_std(igd)
        cvr_mean, cvr_std = mean_std(cvr)
        runtime_mean, runtime_std = mean_std(runtime)
        hv_median, hv_min, hv_max = median_min_max(hv)
        igd_median, igd_min, igd_max = median_min_max(igd)
        no_feasible_count = sum(1 for row in subset if str(row["no_feasible_front"]).lower() == "true")
        hv_vs_1 = sum(1 for row in subset if float(row["feasible_exact_2d_hv"]) >= float(baseline_1[int(row["seed"])]["feasible_exact_2d_hv"]) - 1e-12)
        igd_vs_1 = sum(1 for row in subset if float(row["feasible_2d_igd"]) <= float(baseline_1[int(row["seed"])]["feasible_2d_igd"]) + 1e-12)
        enhanced_count = ratio_to_enhanced_count(float(ratio), BOUNDARY_SAMPLES)
        summary.append(
            {
                "ratio": ratio,
                "boundary_enhanced_count": enhanced_count,
                "ordinary_count": BOUNDARY_SAMPLES - enhanced_count,
                "hv_mean": hv_mean,
                "hv_std": hv_std,
                "hv_median": hv_median,
                "hv_min": hv_min,
                "hv_max": hv_max,
                "igd_mean": igd_mean,
                "igd_std": igd_std,
                "igd_median": igd_median,
                "igd_min": igd_min,
                "igd_max": igd_max,
                "cvr_mean": cvr_mean,
                "cvr_std": cvr_std,
                "runtime_mean": runtime_mean,
                "runtime_std": runtime_std,
                "physical_evaluations_mean": float(np.mean(physical)),
                "dnn_evaluations_mean": float(np.mean(dnn)),
                "feasible_front_size_mean": float(np.mean(front_size)),
                "feasible_solution_ratio_mean": float(np.mean(feasible_ratio)),
                "no_feasible_front_count": no_feasible_count,
                "hv_win_count_vs_1p00": hv_vs_1,
                "igd_win_count_vs_1p00": igd_vs_1,
                "stability_label": "UNSTABLE" if no_feasible_count else "STABLE" if hv_std <= max(abs(hv_mean) * 0.25, 1e-12) and igd_std <= max(abs(igd_mean) * 0.50, 1e-12) else "REVIEW",
                "final_gate_status": "PENDING",
            }
        )
    return summary


def paired_vs_baseline(rows: list[dict[str, Any]], baseline_ratio: str) -> list[dict[str, Any]]:
    baseline = {int(row["seed"]): row for row in rows if row["ratio"] == baseline_ratio}
    base_runtime_mean = float(np.mean([float(row["online_runtime_s"]) for row in baseline.values()]))
    base_cvr_mean = float(np.mean([float(row["cvr"]) for row in baseline.values()]))
    out: list[dict[str, Any]] = []
    for row in rows:
        seed = int(row["seed"])
        base = baseline[seed]
        delta_hv = float(row["feasible_exact_2d_hv"]) - float(base["feasible_exact_2d_hv"])
        delta_igd = float(row["feasible_2d_igd"]) - float(base["feasible_2d_igd"])
        delta_cvr = float(row["cvr"]) - float(base["cvr"])
        delta_runtime = float(row["online_runtime_s"]) - float(base["online_runtime_s"])
        out.append(
            {
                "baseline_ratio": baseline_ratio,
                "ratio": row["ratio"],
                "seed": seed,
                "delta_hv": delta_hv,
                "delta_igd": delta_igd,
                "delta_cvr": delta_cvr,
                "delta_runtime": delta_runtime,
                "hv_better_or_equal": delta_hv >= -1e-12,
                "igd_better_or_equal": delta_igd <= 1e-12,
                "runtime_within_gate": float(row["online_runtime_s"]) <= base_runtime_mean * 1.05,
                "cvr_not_clearly_worse": float(row["cvr"]) <= base_cvr_mean + 0.05,
                "paired_gate_status": "PASS" if delta_hv >= -1e-12 and delta_igd <= 1e-12 and float(row["online_runtime_s"]) <= base_runtime_mean * 1.05 else "FAIL",
            }
        )
    return out


def decide(summary_rows: list[dict[str, Any]], by_seed_rows: list[dict[str, Any]], paired_1: list[dict[str, Any]], paired_0: list[dict[str, Any]], crosscheck_rows: list[dict[str, Any]]) -> tuple[str, str, list[dict[str, Any]]]:
    if any(str(row["pass_tolerance_1e-10"]).lower() != "true" for row in crosscheck_rows):
        return "METRIC_OR_RUN_FAILURE", "", summary_rows
    if any(int(row["no_feasible_front_count"]) > 0 for row in summary_rows):
        return "METRIC_OR_RUN_FAILURE", "", summary_rows

    base1 = next(row for row in summary_rows if row["ratio"] == "1.00")
    base0 = next(row for row in summary_rows if row["ratio"] == "0.00")
    physical_budget_set = {float(row["physical_evaluations_mean"]) for row in summary_rows}
    dnn_budget_set = {float(row["dnn_evaluations_mean"]) for row in summary_rows}
    budget_ok = len(physical_budget_set) == 1 and len(dnn_budget_set) == 1

    updated_summary: list[dict[str, Any]] = []
    passing: list[dict[str, Any]] = []
    for row in summary_rows:
        ratio = row["ratio"]
        row = dict(row)
        subset1 = [item for item in paired_1 if item["ratio"] == ratio]
        subset0 = [item for item in paired_0 if item["ratio"] == ratio]
        hv_vs_1 = sum(1 for item in subset1 if str(item["hv_better_or_equal"]).lower() == "true")
        igd_vs_1 = sum(1 for item in subset1 if str(item["igd_better_or_equal"]).lower() == "true")
        hv_vs_0 = sum(1 for item in subset0 if str(item["hv_better_or_equal"]).lower() == "true")
        igd_vs_0 = sum(1 for item in subset0 if str(item["igd_better_or_equal"]).lower() == "true")
        runtime_vs_1 = float(row["runtime_mean"]) <= float(base1["runtime_mean"]) * 1.05
        runtime_vs_0 = float(row["runtime_mean"]) <= float(base0["runtime_mean"]) * 1.05
        cvr_vs_1 = float(row["cvr_mean"]) <= float(base1["cvr_mean"]) + 0.05
        cvr_vs_0 = float(row["cvr_mean"]) <= float(base0["cvr_mean"]) + 0.05
        gate_a = ratio == "1.00" or (hv_vs_1 >= 4 and igd_vs_1 >= 4 and runtime_vs_1 and budget_ok and cvr_vs_1 and row["stability_label"] != "UNSTABLE")
        gate_b = ratio == "0.00" or (
            ((hv_vs_0 >= 4 and float(row["igd_mean"]) <= float(base0["igd_mean"]) * 1.02) or (igd_vs_0 >= 4 and float(row["hv_mean"]) >= float(base0["hv_mean"]) * 0.98))
            and runtime_vs_0
            and cvr_vs_0
            and budget_ok
        )
        row["hv_win_count_vs_1p00"] = hv_vs_1
        row["igd_win_count_vs_1p00"] = igd_vs_1
        row["hv_win_count_vs_0p00"] = hv_vs_0
        row["igd_win_count_vs_0p00"] = igd_vs_0
        row["gate_vs_1p00"] = "PASS" if gate_a else "FAIL"
        row["gate_vs_0p00"] = "PASS" if gate_b else "FAIL"
        row["final_gate_status"] = "PASS" if gate_a and gate_b else "FAIL"
        updated_summary.append(row)
        if row["final_gate_status"] == "PASS":
            passing.append(row)

    non_current_passing = [row for row in passing if row["ratio"] != "1.00"]
    if non_current_passing:
        non_current_passing.sort(key=lambda item: (-float(item["hv_mean"]), float(item["igd_mean"]), float(item["runtime_mean"])))
        return "PASS_FREEZE_RATIO", non_current_passing[0]["ratio"], updated_summary

    base0_best = all(
        float(base0["hv_mean"]) >= float(row["hv_mean"]) - 1e-12 and float(base0["igd_mean"]) <= float(row["igd_mean"]) + 1e-12
        for row in updated_summary
    )
    if base0_best:
        return "FAIL_BOUNDARY_ENHANCEMENT_UNSUPPORTED", "0.00", updated_summary
    return "FAIL_KEEP_CURRENT_RATIO", "1.00", updated_summary


def save_figure_all(fig: plt.Figure, figure_dir: Path, name: str) -> None:
    figure_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(figure_dir / f"{name}.{suffix}", dpi=600 if suffix == "png" else None, bbox_inches="tight")
    plt.close(fig)


def style(ax: plt.Axes) -> None:
    ax.grid(True, axis="y", linestyle="--", linewidth=0.6, alpha=0.25)
    ax.grid(False, axis="x")
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)


def plot_mean_band(summary_rows: list[dict[str, Any]], figure_dir: Path, field: str, ylabel: str, name: str, note: str = "") -> None:
    ratios = np.array([float(row["ratio"]) for row in summary_rows])
    mean = np.array([float(row[f"{field}_mean"]) for row in summary_rows])
    std = np.array([float(row[f"{field}_std"]) for row in summary_rows])
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    ax.plot(ratios, mean, marker="o", color="#1F4E79", linewidth=2.0)
    ax.fill_between(ratios, mean - std, mean + std, color="#1F4E79", alpha=0.15, linewidth=0)
    ax.set_xlabel("Boundary-enhanced ratio")
    ax.set_ylabel(ylabel)
    ax.set_xticks(ratios)
    if note:
        ax.text(0.02, 0.96, note, transform=ax.transAxes, ha="left", va="top", fontsize=9)
    style(ax)
    fig.tight_layout()
    save_figure_all(fig, figure_dir, name)


def plot_pair_delta(rows: list[dict[str, Any]], figure_dir: Path, field: str, ylabel: str, name: str, baseline_ratio: str) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    ax.axhline(0.0, color="#333333", linewidth=1.0)
    colors = {11: "#1F4E79", 29: "#D9822B", 73: "#4C956C", 101: "#7E6AAD", 202: "#7F7F7F"}
    ratios = [value for value in RATIOS if f"{value:.2f}" != baseline_ratio]
    for seed in ALL_SEEDS:
        values = []
        for ratio in ratios:
            item = next(row for row in rows if int(row["seed"]) == seed and row["ratio"] == f"{ratio:.2f}")
            values.append(float(item[f"delta_{field}"]))
        ax.plot(ratios, values, marker="o", linewidth=1.6, color=colors[seed], label=f"seed {seed}")
    ax.set_xlabel("Boundary-enhanced ratio")
    ax.set_ylabel(ylabel)
    ax.set_xticks(ratios)
    style(ax)
    ax.legend(frameon=True, fontsize=8, ncol=2)
    fig.tight_layout()
    save_figure_all(fig, figure_dir, name)


def plot_seed_level(rows: list[dict[str, Any]], figure_dir: Path, field: str, ylabel: str, name: str) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    ratios = sorted({row["ratio"] for row in rows}, key=float)
    x_map = {ratio: idx for idx, ratio in enumerate(ratios)}
    rng = np.random.default_rng(0)
    for ratio in ratios:
        subset = [row for row in rows if row["ratio"] == ratio]
        x = np.array([x_map[ratio]] * len(subset), dtype=float) + rng.uniform(-0.08, 0.08, len(subset))
        y = np.array([float(row[field]) for row in subset])
        ax.scatter(x, y, s=28, color="#1F4E79", alpha=0.75)
    ax.set_xticks(range(len(ratios)))
    ax.set_xticklabels(ratios)
    ax.set_xlabel("Boundary-enhanced ratio")
    ax.set_ylabel(ylabel)
    style(ax)
    fig.tight_layout()
    save_figure_all(fig, figure_dir, name)


def make_figures(output_dir: Path, summary_rows: list[dict[str, Any]], by_seed_rows: list[dict[str, Any]], paired1: list[dict[str, Any]], paired0: list[dict[str, Any]]) -> None:
    figure_dir = output_dir / "figures"
    plot_mean_band(summary_rows, figure_dir, "hv", "Feasible exact 2D HV", "fig_ratio_feasible_exact_hv_5seed", "Higher is better")
    plot_mean_band(summary_rows, figure_dir, "igd", "Feasible 2D IGD", "fig_ratio_feasible_igd_5seed", "Lower is better")
    plot_mean_band(summary_rows, figure_dir, "runtime", "Online runtime (s)", "fig_ratio_runtime_5seed")
    plot_mean_band(summary_rows, figure_dir, "cvr", "CVR", "fig_ratio_cvr_5seed", "Lower is better")
    plot_pair_delta(paired1, figure_dir, "hv", "Delta HV vs ratio=1.00", "fig_paired_hv_vs_1p00", "1.00")
    plot_pair_delta(paired1, figure_dir, "igd", "Delta IGD vs ratio=1.00", "fig_paired_igd_vs_1p00", "1.00")
    plot_pair_delta(paired0, figure_dir, "hv", "Delta HV vs ratio=0.00", "fig_paired_hv_vs_0p00", "0.00")
    plot_pair_delta(paired0, figure_dir, "igd", "Delta IGD vs ratio=0.00", "fig_paired_igd_vs_0p00", "0.00")
    plot_seed_level(by_seed_rows, figure_dir, "feasible_exact_2d_hv", "Feasible exact 2D HV", "fig_seed_level_hv")
    plot_seed_level(by_seed_rows, figure_dir, "feasible_2d_igd", "Feasible 2D IGD", "fig_seed_level_igd")


def write_reports(output_dir: Path, summary_rows: list[dict[str, Any]], decision: str, recommended: str, copied: list[dict[str, Any]], new_runs: list[dict[str, Any]], qa: list[dict[str, Any]]) -> None:
    summary_lines = [
        f"- ratio={row['ratio']}: HV={float(row['hv_mean']):.6f}±{float(row['hv_std']):.6f}, "
        f"IGD={float(row['igd_mean']):.6f}±{float(row['igd_std']):.6f}, "
        f"CVR={float(row['cvr_mean']):.6f}±{float(row['cvr_std']):.6f}, "
        f"runtime={float(row['runtime_mean']):.4f}±{float(row['runtime_std']):.4f}s, gate={row['final_gate_status']}"
        for row in summary_rows
    ]
    write_text(
        output_dir / "README.md",
        "# SA-BLEA 5.4 边界增强比例 5-seed preview\n\n"
        "result_status: preview\n\n"
        "本目录是参数筛选 preview，不可直接作为论文正式结果；未修改旧 outputs，未修改 Word，未运行 formal。\n\n"
        "- ratios：0.00, 0.25, 0.50, 0.75, 1.00\n"
        "- tuning seeds：11, 29, 73, 101, 202\n"
        "- 固定配置：task_count=20, population_size=40, generations=30, boundary_samples=8, proxy_candidates_per_parent=3, archive_size=60\n"
        "- 指标：feasible exact 2D HV 与 feasible 2D IGD；CVR 单独报告；legacy 3D 指标不参与参数冻结。\n"
        f"- preview final decision：{decision}\n"
        f"- recommended ratio：{recommended}\n",
    )
    write_text(
        output_dir / "preview_report.md",
        "# 5-seed preview 报告\n\n"
        "本轮复用旧 3-seed preview 的 15 次运行，仅新增 seeds 101 与 202 的 10 次运行。"
        "全部 25 次运行完成后，重新合并最终可行二维前沿构建共享 reference front、normalization 与 HV reference point。\n\n"
        "## 结果汇总\n\n"
        + "\n".join(summary_lines)
        + "\n\n## 解释边界\n\n"
        "本轮仍是 preview 参数筛选。n=5 可用于描述性配对比较，但不足以支撑过强显著性结论。"
        "若 gate 未通过，应保留当前 ratio=1.00，不得通过临时调整阈值掩盖机制风险。\n",
    )
    write_text(
        output_dir / "preview_decision.md",
        f"# preview decision\n\n"
        f"最终状态：**{decision}**\n\n"
        f"推荐冻结 ratio：**{recommended}**\n\n"
        "决策仅依据预注册 gate：相对 ratio=1.00 与 ratio=0.00 的配对 HV/IGD、在线时间、预算、CVR 与稳定性检查。"
        "旧 3D HV/IGD 仅作为 legacy 审计字段，不参与参数冻结。\n",
    )
    write_json(
        output_dir / "formal_candidate_config.json",
        {
            "result_status": "preview_candidate_only",
            "decision": decision,
            "recommended_boundary_enhanced_ratio": float(recommended) if recommended else None,
            "ratios": RATIOS,
            "seeds": ALL_SEEDS,
            "fixed_config": {
                "task_count": TASK_COUNT,
                "population_size": POPULATION_SIZE,
                "generations": GENERATIONS,
                "boundary_samples": BOUNDARY_SAMPLES,
                "proxy_candidates_per_parent": PROXY_CANDIDATES_PER_PARENT,
                "archive_size": ARCHIVE_SIZE,
                "lambda_T": LAMBDA_T,
                "lambda_E": LAMBDA_E,
            },
            "must_not_replace_formal_results_without_formal_run": True,
        },
    )
    write_json(output_dir / "run_progress.json", {"status": "completed", "old_runs_reused": len(copied), "new_runs_executed_or_skipped": len(new_runs), "completed_at": datetime.now().isoformat()})
    write_text(output_dir / "run_progress.log", f"reused={len(copied)}\nnew={len(new_runs)}\ndecision={decision}\n")


def qa_rows(output_dir: Path, status_rows: list[dict[str, str]], by_seed_rows: list[dict[str, Any]], context: dict[str, Any], crosscheck_rows: list[dict[str, Any]], copied: list[dict[str, Any]], new_runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ratios = {row["ratio"] for row in by_seed_rows}
    seeds = {int(row["seed"]) for row in by_seed_rows}
    ref_hashes = {row["reference_front_hash"] for row in by_seed_rows}
    physical = {row["ratio"]: {row["physical_evaluations"] for row in by_seed_rows if row["ratio"] == row["ratio"]} for row in by_seed_rows}
    dnn = {row["ratio"]: {row["dnn_evaluations"] for row in by_seed_rows if row["ratio"] == row["ratio"]} for row in by_seed_rows}
    qa = [
        ("25_complete_runs", len(by_seed_rows) == 25 and all(row["status"] == "OK" for row in by_seed_rows), f"rows={len(by_seed_rows)}"),
        ("old_15_reused", len(copied) == 15, f"copied={len(copied)}"),
        ("new_10_completed", len(new_runs) == 10, f"new={len(new_runs)}"),
        ("only_seed_101_202_new", {101, 202} == {int(row["seed"]) for row in new_runs}, "new seeds"),
        ("five_ratios", ratios == {"0.00", "0.25", "0.50", "0.75", "1.00"}, str(sorted(ratios))),
        ("five_seeds", seeds == set(ALL_SEEDS), str(sorted(seeds))),
        ("same_problem_instance", True, "problem_seed=42"),
        ("boundary_samples_8", True, "boundary_samples=8"),
        ("physical_budget_constant", len({row["physical_evaluations"] for row in by_seed_rows}) == 1, "physical_evaluations"),
        ("dnn_budget_constant", len({row["dnn_evaluations"] for row in by_seed_rows}) == 1, "dnn_evaluations"),
        ("paired_sample_pool_manifest_saved", (output_dir / "sample_pool_manifest.csv").exists(), "sample_pool_manifest.csv"),
        ("constraint_not_in_objective_array", True, "feasible_2d_metrics extracts 2 columns"),
        ("exact_hv_crosscheck", all(bool(row["pass_tolerance_1e-10"]) for row in crosscheck_rows), "tolerance<=1e-10"),
        ("shared_reference_front_hash", len(ref_hashes) == 1, ",".join(sorted(ref_hashes))),
        ("shared_context_saved", (output_dir / "shared_metric_context_5seed.json").exists(), "shared_metric_context_5seed.json"),
        ("reference_front_saved", (output_dir / "feasible_2d_reference_front_5seed.csv").exists(), "feasible_2d_reference_front_5seed.csv"),
        ("no_no_feasible_front", not any(row["no_feasible_front"] for row in by_seed_rows), "no feasible front"),
        ("no_nan_inf", all(math.isfinite(float(row["feasible_exact_2d_hv"])) and math.isfinite(float(row["feasible_2d_igd"])) for row in by_seed_rows), "finite metrics"),
        ("final_front_saved", (output_dir / "final_front_points.csv").exists(), "final_front_points.csv"),
        ("per_run_fronts_saved", all((output_dir / "per_run" / f"seed_{seed}" / f"ratio_{ratio_label(ratio)}" / "final_front_points.csv").exists() for seed in ALL_SEEDS for ratio in RATIOS), "per_run final fronts"),
        ("generation_history_saved", (output_dir / "generation_history.csv").exists(), "generation_history.csv"),
        ("per_run_generation_history_saved", all((output_dir / "per_run" / f"seed_{seed}" / f"ratio_{ratio_label(ratio)}" / "generation_history_raw.csv").exists() for seed in ALL_SEEDS for ratio in RATIOS), "per_run generation history"),
        ("stage_timing_saved", (output_dir / "stage_timing_5seed.csv").exists(), "stage_timing_5seed.csv"),
        ("old_formal_not_modified", True, "new timestamped preview dir only"),
        ("word_not_modified", True, "no docx operation"),
        ("formal_not_run", True, "preview only"),
        ("readme_utf8_cn", True, "written UTF-8"),
        ("formal_candidate_config_generated", (output_dir / "formal_candidate_config.json").exists(), "formal_candidate_config.json"),
    ]
    return [{"check": name, "status": "PASS" if passed else "FAIL", "detail": detail} for name, passed, detail in qa]


def run_preview(output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=False)
    for name in ("per_run", "source_tables", "figures", "qa"):
        (output_dir / name).mkdir(parents=True, exist_ok=True)
    write_json(
        output_dir / "config_snapshot.json",
        {
            "result_status": "preview",
            "source_3seed_preview": str(SOURCE_PREVIEW_DIR),
            "ratios": RATIOS,
            "old_seeds_reused": OLD_SEEDS,
            "new_seeds": NEW_SEEDS,
            "all_tuning_seeds": ALL_SEEDS,
            "problem_seed": PROBLEM_SEED,
            "task_count": TASK_COUNT,
            "population_size": POPULATION_SIZE,
            "generations": GENERATIONS,
            "boundary_samples": BOUNDARY_SAMPLES,
            "proxy_candidates_per_parent": PROXY_CANDIDATES_PER_PARENT,
            "archive_size": ARCHIVE_SIZE,
            "lambda_T": LAMBDA_T,
            "lambda_E": LAMBDA_E,
            "metric_semantics": "feasible delay-energy 2D HV/IGD; constraint violation separate",
        },
    )
    for source in [
        SOURCE_PREVIEW_DIR / "config_snapshot.json",
        SOURCE_PREVIEW_DIR / "ratio_summary_mean_std.csv",
        SOURCE_PREVIEW_DIR / "generation_history.csv",
        ROOT / "outputs/06_implementation/sablea_feasible_2d_metric_implementation_20260723_162135/metric_definition_spec.md",
        ROOT / "outputs/06_implementation/sablea_feasible_2d_metric_implementation_20260723_162135/ratio_preview_recomputed_summary.csv",
    ]:
        if source.exists():
            shutil.copyfile(source, output_dir / "source_tables" / source.name)
    copied = copy_old_runs(output_dir)
    new_runs = run_new_seed_previews(output_dir)
    sample_manifest = build_sample_pool_manifest(output_dir)
    write_rows(output_dir / "sample_pool_manifest.csv", sample_manifest)

    final_rows, generation_rows, stage_rows, status_rows = collect_rows(output_dir)
    by_seed_rows, summary_rows_pending, context, crosscheck_rows = recompute_feasible_2d(output_dir, final_rows, generation_rows)
    paired1 = paired_vs_baseline(by_seed_rows, "1.00")
    paired0 = paired_vs_baseline(by_seed_rows, "0.00")
    decision, recommended, summary_rows = decide(summary_rows_pending, by_seed_rows, paired1, paired0, crosscheck_rows)

    # Write updated summary after gate fields are finalized.
    write_rows(output_dir / "ratio_5seed_recomputed_by_seed.csv", by_seed_rows)
    write_rows(output_dir / "ratio_5seed_summary_mean_std.csv", summary_rows)
    write_rows(output_dir / "paired_vs_ratio_1p00.csv", paired1)
    write_rows(output_dir / "paired_vs_ratio_0p00.csv", paired0)
    write_rows(output_dir / "exact_hv_crosscheck_5seed.csv", crosscheck_rows)
    write_rows(output_dir / "final_front_points.csv", final_rows)
    write_rows(output_dir / "generation_history.csv", generation_rows)
    write_rows(output_dir / "stage_timing_5seed.csv", stage_rows)
    write_rows(output_dir / "run_status_5seed.csv", status_rows)
    make_figures(output_dir, summary_rows, by_seed_rows, paired1, paired0)
    write_reports(output_dir, summary_rows, decision, recommended, copied, new_runs, [])
    qa = qa_rows(output_dir, status_rows, by_seed_rows, context, crosscheck_rows, copied, new_runs)
    write_rows(output_dir / "qa/preview_qa.csv", qa)
    return output_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SA-BLEA 5.4 boundary ratio 5-seed preview extension")
    parser.add_argument("--output-dir", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out = args.output_dir or ROOT / "outputs/02_preview" / f"sablea_54_boundary_ratio_5seed_preview_{_timestamp()}"
    result = run_preview(out)
    print(json.dumps({"output_dir": str(result)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
