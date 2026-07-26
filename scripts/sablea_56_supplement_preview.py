from __future__ import annotations

import csv
import json
import math
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageStat

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.exp10_interval_boundary_search import (
    batch_genetic_search,
    boundaries_from_samples,
    boundary_error,
    evaluate_solution,
    inner_ga_dnn,
    inner_ga_physical,
    lhs_boundary_sample,
    load_representative_assignments,
    reevaluate_boundary_candidates,
    train_dnn_boundary_proxy,
)
from experiments.exp9_belhs_sampling_effectiveness import random_sample
from src.problem import SchedulingProblem


TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
OUT = ROOT / "outputs" / "02_preview" / f"sablea_56_supplement_{TIMESTAMP}"

SUBDIRS = [
    "01_dense_mc_stability",
    "02_scale_extension",
    "03_budget_comparison",
    "04_physical_reevaluation",
    "05_amortization",
    "figures",
    "tables",
    "configs",
    "logs",
]

METHOD_COLORS = {
    "Dense-MC": "#7F7F7F",
    "LHS-Boundary": "#54A24B",
    "Inner-GA-Physical": "#F58518",
    "Inner-GA-DNN": "#4C78A8",
}
METHODS = ["Dense-MC", "LHS-Boundary", "Inner-GA-Physical", "Inner-GA-DNN"]
SEEDS = [0, 1, 2]
SAMPLE_SIZES = [1000, 2000, 5000, 10000, 20000]
TASK_SCALES = [8, 12, 16]
BUDGETS = [256, 512, 1024, 2048]


def ensure_dirs() -> None:
    if OUT.exists():
        raise FileExistsError(f"Output directory already exists: {OUT}")
    for sub in SUBDIRS:
        (OUT / sub).mkdir(parents=True, exist_ok=False)


def write_rows(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = list(rows[0].keys()) if rows else []
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def parse_mean_std(text: str) -> tuple[float, float]:
    text = str(text).replace("±", "+/-").replace("¡À", "+/-")
    if "+/-" in text:
        a, b = text.split("+/-", 1)
        return float(a.strip()), float(b.strip())
    return float(text), 0.0


def relative_boundary_change(a: dict, b: dict) -> float:
    vals = []
    for key in ["delay_lower", "delay_upper", "energy_lower", "energy_upper"]:
        vals.append(abs(float(a[key]) - float(b[key])) / max(abs(float(b[key])), 1e-8))
    return float(np.mean(vals))


def mean_boundary_error(row: dict, ref: dict) -> float:
    return float(
        np.mean(
            [
                boundary_error(float(row["delay_lower"]), float(ref["delay_lower"])),
                boundary_error(float(row["delay_upper"]), float(ref["delay_upper"])),
                boundary_error(float(row["energy_lower"]), float(ref["energy_lower"])),
                boundary_error(float(row["energy_upper"]), float(ref["energy_upper"])),
            ]
        )
    )


def style_axis(ax, both: bool = False) -> None:
    ax.set_facecolor("white")
    ax.grid(True, axis="both" if both else "y", color="#D9D9D9", alpha=0.35, linewidth=0.6)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_color("#333333")
        spine.set_linewidth(0.8)


def save_fig(fig, basename: str) -> None:
    for ext in ["png", "pdf", "svg"]:
        kwargs = {"bbox_inches": "tight", "facecolor": "white"}
        if ext == "png":
            kwargs["dpi"] = 600
        fig.savefig(OUT / "figures" / f"{basename}.{ext}", **kwargs)
    plt.close(fig)


def representative_assignment(task_count: int) -> list[int]:
    assignments = load_representative_assignments(ROOT / "outputs/tables/exp5_nsga2_mec_pareto.csv", task_count)
    assignment = assignments.get("balanced") or next(iter(assignments.values()))
    if len(assignment) != task_count:
        return [i % 2 for i in range(task_count)]
    return assignment


def dense_mc_stability() -> tuple[list[dict], list[dict], bool]:
    rows = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        problem = SchedulingProblem.random(8, rng)
        assignment = representative_assignment(8)
        dimension = 8 * 5
        for sample_size in SAMPLE_SIZES:
            start = time.perf_counter()
            samples = random_sample(sample_size, dimension, np.random.default_rng(1000 + seed * 37 + sample_size))
            bounds = boundaries_from_samples(problem, assignment, samples)
            rows.append(
                {
                    "seed": seed,
                    "task_num": 8,
                    "solution_type": "balanced",
                    "sample_size": sample_size,
                    **bounds,
                    "online_runtime_s": time.perf_counter() - start,
                    "physical_evaluations": sample_size,
                }
            )
    ref_by_seed = {int(r["seed"]): r for r in rows if int(r["sample_size"]) == max(SAMPLE_SIZES)}
    prev_by_seed_size = {(int(r["seed"]), int(r["sample_size"])): r for r in rows}
    for row in rows:
        ref = ref_by_seed[int(row["seed"])]
        row["delay_lower_relative_deviation"] = boundary_error(row["delay_lower"], ref["delay_lower"])
        row["delay_upper_relative_deviation"] = boundary_error(row["delay_upper"], ref["delay_upper"])
        row["energy_lower_relative_deviation"] = boundary_error(row["energy_lower"], ref["energy_lower"])
        row["energy_upper_relative_deviation"] = boundary_error(row["energy_upper"], ref["energy_upper"])
        row["mean_relative_deviation"] = float(
            np.mean(
                [
                    row["delay_lower_relative_deviation"],
                    row["delay_upper_relative_deviation"],
                    row["energy_lower_relative_deviation"],
                    row["energy_upper_relative_deviation"],
                ]
            )
        )
        idx = SAMPLE_SIZES.index(int(row["sample_size"]))
        if idx == 0:
            row["adjacent_boundary_change_rate"] = ""
        else:
            prev = prev_by_seed_size[(int(row["seed"]), SAMPLE_SIZES[idx - 1])]
            row["adjacent_boundary_change_rate"] = relative_boundary_change(prev, row)

    summary = []
    for sample_size in SAMPLE_SIZES:
        part = [r for r in rows if int(r["sample_size"]) == sample_size]
        item = {"sample_size": sample_size}
        for field in [
            "delay_lower_relative_deviation",
            "delay_upper_relative_deviation",
            "energy_lower_relative_deviation",
            "energy_upper_relative_deviation",
            "mean_relative_deviation",
            "online_runtime_s",
        ]:
            vals = np.array([float(r[field]) for r in part if r[field] != ""], dtype=float)
            item[f"{field}_mean"] = float(vals.mean())
            item[f"{field}_std"] = float(vals.std(ddof=0))
        adj_vals = [float(r["adjacent_boundary_change_rate"]) for r in part if r["adjacent_boundary_change_rate"] != ""]
        item["adjacent_boundary_change_rate_mean"] = float(np.mean(adj_vals)) if adj_vals else ""
        item["adjacent_boundary_change_rate_std"] = float(np.std(adj_vals, ddof=0)) if adj_vals else ""
        summary.append(item)

    top_change = next(r for r in summary if int(r["sample_size"]) == 20000)["adjacent_boundary_change_rate_mean"]
    stable = bool(top_change != "" and float(top_change) < 0.01)
    write_rows(OUT / "tables/dense_mc_stability_by_seed.csv", rows)
    write_rows(OUT / "tables/dense_mc_stability_mean_std.csv", summary)
    shutil.copy2(OUT / "tables/dense_mc_stability_by_seed.csv", OUT / "01_dense_mc_stability/dense_mc_stability_by_seed.csv")
    shutil.copy2(OUT / "tables/dense_mc_stability_mean_std.csv", OUT / "01_dense_mc_stability/dense_mc_stability_mean_std.csv")
    return rows, summary, stable


def run_methods_for_problem(task_num: int, seed: int, lhs_budget: int, ga_budget: int, dnn_train_samples: int) -> list[dict]:
    problem = SchedulingProblem.random(task_num, np.random.default_rng(4200 + task_num * 31 + seed))
    assignment = representative_assignment(task_num)
    dimension = task_num * 5
    ref_samples = max(2500, lhs_budget * 4)
    rows = []
    start = time.perf_counter()
    dense_bounds = boundaries_from_samples(problem, assignment, random_sample(ref_samples, dimension, np.random.default_rng(5000 + seed + task_num)))
    rows.append({"task_num": task_num, "seed": seed, "method": "Dense-MC", **dense_bounds, "online_search_s": time.perf_counter() - start, "total_runtime_s": time.perf_counter() - start, "physical_evaluations": ref_samples, "surrogate_evaluations": 0, "final_physical_reevaluations": 0})

    start = time.perf_counter()
    lhs_bounds = boundaries_from_samples(problem, assignment, lhs_boundary_sample(lhs_budget, dimension, np.random.default_rng(5100 + seed + task_num)))
    rows.append({"task_num": task_num, "seed": seed, "method": "LHS-Boundary", **lhs_bounds, "online_search_s": time.perf_counter() - start, "total_runtime_s": time.perf_counter() - start, "physical_evaluations": lhs_budget, "surrogate_evaluations": 0, "final_physical_reevaluations": 0})

    per_boundary = max(8, ga_budget // 4)
    pop = min(20, max(8, int(math.sqrt(per_boundary))))
    gens = max(1, per_boundary // pop - 1)
    start = time.perf_counter()
    physical = inner_ga_physical(problem, assignment, dimension, np.random.default_rng(5200 + seed + task_num), pop, gens)
    rows.append({"task_num": task_num, "seed": seed, "method": "Inner-GA-Physical", **{k: physical[k] for k in ["delay_lower", "delay_upper", "energy_lower", "energy_upper"]}, "online_search_s": time.perf_counter() - start, "total_runtime_s": time.perf_counter() - start, "physical_evaluations": physical["physical_evaluations"], "surrogate_evaluations": 0, "final_physical_reevaluations": 0})

    start = time.perf_counter()
    model, x_scaler, y_scaler = train_dnn_boundary_proxy(problem, assignment, dimension, np.random.default_rng(5300 + seed + task_num), dnn_train_samples, (48, 24), 450)
    offline = time.perf_counter() - start
    start = time.perf_counter()
    dnn_candidates = inner_ga_dnn(dimension, np.random.default_rng(5400 + seed + task_num), pop, gens, model, x_scaler, y_scaler)
    dnn_bounds = reevaluate_boundary_candidates(problem, assignment, dnn_candidates)
    online = time.perf_counter() - start
    rows.append({"task_num": task_num, "seed": seed, "method": "Inner-GA-DNN", **{k: dnn_bounds[k] for k in ["delay_lower", "delay_upper", "energy_lower", "energy_upper"]}, "online_search_s": online, "total_runtime_s": offline + online, "physical_evaluations": dnn_bounds["final_physical_reevaluations"], "surrogate_evaluations": dnn_candidates["dnn_evaluations"], "final_physical_reevaluations": dnn_bounds["final_physical_reevaluations"]})

    ref = rows[0]
    for row in rows:
        row["mean_boundary_error"] = mean_boundary_error(row, ref)
    return rows


def aggregate_mean_std(rows: list[dict], keys: list[str], group_fields: list[str]) -> list[dict]:
    df = pd.DataFrame(rows)
    out = []
    for group_values, part in df.groupby(group_fields):
        if not isinstance(group_values, tuple):
            group_values = (group_values,)
        row = dict(zip(group_fields, group_values))
        for key in keys:
            vals = part[key].astype(float).to_numpy()
            row[f"{key}_mean"] = float(vals.mean())
            row[f"{key}_std"] = float(vals.std(ddof=0))
        out.append(row)
    return out


def add_etc_netp(rows: list[dict], group_field: str) -> None:
    df = pd.DataFrame(rows)
    for group, idx in df.groupby(group_field).groups.items():
        part = df.loc[idx].copy()
        e = part["mean_boundary_error"].astype(float)
        t = part["online_search_s"].astype(float)
        e_norm = (e - e.min()) / max(e.max() - e.min(), 1e-12)
        t_norm = (t - t.min()) / max(t.max() - t.min(), 1e-12)
        ref = part[part["method"] == "Inner-GA-Physical"].iloc[0]
        for i, real_idx in enumerate(part.index):
            rows[int(real_idx)]["ETC_online"] = float(0.6 * e_norm.iloc[i] + 0.4 * t_norm.iloc[i])
            rows[int(real_idx)]["NETP_online"] = float(
                (float(part.iloc[i]["mean_boundary_error"]) / max(float(ref["mean_boundary_error"]), 1e-12))
                * (float(part.iloc[i]["online_search_s"]) / max(float(ref["online_search_s"]), 1e-12))
            )


def scale_extension() -> tuple[list[dict], list[dict]]:
    rows = []
    for task_num in TASK_SCALES:
        for seed in SEEDS:
            rows.extend(run_methods_for_problem(task_num, seed, lhs_budget=512, ga_budget=512, dnn_train_samples=260))
    add_etc_netp(rows, "task_num")
    summary = aggregate_mean_std(rows, ["mean_boundary_error", "online_search_s", "total_runtime_s", "physical_evaluations", "surrogate_evaluations", "ETC_online", "NETP_online"], ["task_num", "method"])
    write_rows(OUT / "tables/scale_extension_by_seed.csv", rows)
    write_rows(OUT / "tables/scale_extension_mean_std.csv", summary)
    shutil.copy2(OUT / "tables/scale_extension_by_seed.csv", OUT / "02_scale_extension/scale_extension_by_seed.csv")
    shutil.copy2(OUT / "tables/scale_extension_mean_std.csv", OUT / "02_scale_extension/scale_extension_mean_std.csv")
    return rows, summary


def fixed_budget_comparison() -> list[dict]:
    rows = []
    for budget in BUDGETS:
        for seed in SEEDS:
            rows.extend(run_methods_for_problem(8, seed + budget * 3, lhs_budget=budget, ga_budget=budget, dnn_train_samples=280))
            for row in rows[-4:]:
                row["evaluation_budget"] = budget
                row["best_boundary_error_achieved_under_budget"] = row["mean_boundary_error"]
    # Dense-MC is only reference for each budget and not a compared budgeted method.
    rows = [row for row in rows if row["method"] != "Dense-MC"]
    write_rows(OUT / "tables/fixed_budget_comparison.csv", rows)
    shutil.copy2(OUT / "tables/fixed_budget_comparison.csv", OUT / "03_budget_comparison/fixed_budget_comparison.csv")
    return rows


def rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(len(values), dtype=float)
    return ranks


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2:
        return float("nan")
    rx, ry = rankdata(x), rankdata(y)
    if np.std(rx) < 1e-12 or np.std(ry) < 1e-12:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def dnn_physical_reevaluation() -> tuple[list[dict], list[dict]]:
    records = []
    summary_rows = []
    for seed in SEEDS:
        task_num = 8
        problem = SchedulingProblem.random(task_num, np.random.default_rng(7000 + seed))
        assignment = representative_assignment(task_num)
        dimension = task_num * 5
        model, x_scaler, y_scaler = train_dnn_boundary_proxy(problem, assignment, dimension, np.random.default_rng(7100 + seed), 360, (48, 24), 450)

        def pred(batch: np.ndarray) -> np.ndarray:
            return y_scaler.inverse_transform(model.predict(x_scaler.transform(batch)))

        candidates = inner_ga_dnn(dimension, np.random.default_rng(7200 + seed), 16, 12, model, x_scaler, y_scaler)
        pool = random_sample(240, dimension, np.random.default_rng(7300 + seed))
        pred_pool = pred(pool)
        phys_pool = np.array([evaluate_solution(problem, assignment, xi) for xi in pool], dtype=float)
        rank_corr_delay = spearman(pred_pool[:, 0], phys_pool[:, 0])
        rank_corr_energy = spearman(pred_pool[:, 1], phys_pool[:, 1])

        target_info = [
            ("delay_lower", 0, True),
            ("delay_upper", 0, False),
            ("energy_lower", 1, True),
            ("energy_upper", 1, False),
        ]
        preserved_top1 = []
        preserved_top5 = []
        errors = []
        for idx, (boundary_type, target_idx, minimize) in enumerate(target_info):
            xi = candidates[f"{boundary_type}_xi"]
            p = pred(np.array([xi]))[0]
            physical = evaluate_solution(problem, assignment, xi)
            pool_with_candidate = np.vstack([pool, xi])
            pred_with_candidate = np.concatenate([pred_pool[:, target_idx], [float(p[target_idx])]])
            phys_with_candidate = np.concatenate([phys_pool[:, target_idx], [float(physical[target_idx])]])
            candidate_pos = len(pool_with_candidate) - 1
            pred_order = np.argsort(pred_with_candidate if minimize else -pred_with_candidate)
            phys_order = np.argsort(phys_with_candidate if minimize else -phys_with_candidate)
            rank_before = int(np.where(pred_order == candidate_pos)[0][0] + 1)
            rank_after = int(np.where(phys_order == candidate_pos)[0][0] + 1)
            best_pred_idx = int(pred_order[0])
            top5_phys = set(phys_order[:5].tolist())
            preserved_top1.append(best_pred_idx == int(phys_order[0]))
            preserved_top5.append(best_pred_idx in top5_phys)
            absolute_error = abs(float(p[target_idx]) - float(physical[target_idx]))
            relative_error = absolute_error / max(abs(float(physical[target_idx])), 1e-8)
            errors.append(absolute_error)
            records.append(
                {
                    "seed": seed,
                    "candidate_id": idx,
                    "boundary_type": boundary_type,
                    "dnn_delay_prediction": float(p[0]),
                    "physical_delay_value": float(physical[0]),
                    "dnn_energy_prediction": float(p[1]),
                    "physical_energy_value": float(physical[1]),
                    "absolute_error": absolute_error,
                    "relative_error": relative_error,
                    "rank_before_reevaluation": rank_before,
                    "rank_after_reevaluation": rank_after,
                    "spearman_delay_pool": rank_corr_delay,
                    "spearman_energy_pool": rank_corr_energy,
                }
            )
        arr = np.array(errors, dtype=float)
        summary_rows.append(
            {
                "seed": seed,
                "MAE": float(np.mean(np.abs(arr))),
                "RMSE": float(np.sqrt(np.mean(arr**2))),
                "WMAPE": float(np.sum(np.abs(arr)) / max(np.sum([abs(r["physical_delay_value"]) + abs(r["physical_energy_value"]) for r in records if r["seed"] == seed]), 1e-8)),
                "Max_error": float(np.max(arr)),
                "Spearman_delay": rank_corr_delay,
                "Spearman_energy": rank_corr_energy,
                "Top1_candidate_preservation_rate": float(np.mean(preserved_top1)),
                "Top5_candidate_preservation_rate": float(np.mean(preserved_top5)),
                "reevaluation_correction_magnitude": float(np.mean(arr)),
            }
        )
    write_rows(OUT / "tables/dnn_physical_reevaluation_records.csv", records)
    write_rows(OUT / "tables/dnn_physical_reevaluation_summary.csv", summary_rows)
    shutil.copy2(OUT / "tables/dnn_physical_reevaluation_records.csv", OUT / "04_physical_reevaluation/dnn_physical_reevaluation_records.csv")
    shutil.copy2(OUT / "tables/dnn_physical_reevaluation_summary.csv", OUT / "04_physical_reevaluation/dnn_physical_reevaluation_summary.csv")
    return records, summary_rows


def amortization(scale_summary: list[dict]) -> tuple[list[dict], bool]:
    # No reliable persisted Base-DNN training time exists in current outputs.
    rows = [
        {
            "item": "Base-DNN offline training time",
            "value": "",
            "status": "missing",
            "note": "No reliable persisted training time found; formula only.",
        }
    ]
    phys = [r for r in scale_summary if r["method"] == "Inner-GA-Physical" and int(r["task_num"]) == 8]
    dnn = [r for r in scale_summary if r["method"] == "Inner-GA-DNN" and int(r["task_num"]) == 8]
    if phys and dnn:
        p = float(phys[0]["online_search_s_mean"])
        d = float(dnn[0]["online_search_s_mean"])
        rows.append({"item": "physical_online_time", "value": p, "status": "available", "note": "Preview task_num=8 mean."})
        rows.append({"item": "dnn_online_time", "value": d, "status": "available", "note": "Preview task_num=8 mean, offline training excluded."})
        rows.append({"item": "break_even_reuse_count", "value": "", "status": "not_computed", "note": "Missing Base-DNN training time."})
    write_rows(OUT / "tables/surrogate_amortization.csv", rows)
    shutil.copy2(OUT / "tables/surrogate_amortization.csv", OUT / "05_amortization/surrogate_amortization.csv")
    return rows, False


def metric_audit() -> None:
    rows = [
        {"metric": "mean_boundary_error", "definition": "mean of four relative boundary errors", "detail": "delay lower, delay upper, energy lower, energy upper equally weighted"},
        {"metric": "relative boundary error", "definition": "abs(method-reference)/max(abs(reference), 1e-8)", "detail": "denominator protected by 1e-8"},
        {"metric": "Dense-MC reference", "definition": "high-sampling approximate reference", "detail": "not absolute truth or exact boundary"},
        {"metric": "ETC_online", "definition": "0.6 normalized error + 0.4 normalized online time", "detail": "computed within each task scale group"},
        {"metric": "NETP_online", "definition": "(error/error_physical_ga)*(time/time_physical_ga)", "detail": "Inner-GA-Physical fixed as reference"},
        {"metric": "online_search_s", "definition": "online search and inference/evaluation time", "detail": "offline DNN training excluded for online comparison"},
        {"metric": "total_runtime_s", "definition": "offline training + online search when applicable", "detail": "DNN includes offline proxy training time"},
    ]
    write_rows(OUT / "tables/metric_definition_audit.csv", rows)
    (OUT / "metric_definition_report.md").write_text(
        "# 指标口径检查报告\n\n"
        "- 平均相对边界误差包含delay lower/upper与energy lower/upper四项，四项等权。\n"
        "- 分母为`max(abs(reference), 1e-8)`，避免零分母。\n"
        "- Dense-MC仅称为high-sampling approximate reference。\n"
        "- NETP固定以Inner-GA-Physical为参照。\n"
        "- online time排除离线训练；total runtime包含离线训练。\n",
        encoding="utf-8",
    )


def plot_dense(summary: list[dict]) -> None:
    df = pd.DataFrame(summary)
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    style_axis(ax, True)
    ax.errorbar(df["sample_size"], df["mean_relative_deviation_mean"], yerr=df["mean_relative_deviation_std"], marker="o", color="#7F7F7F", capsize=3)
    ax.set_xscale("log")
    ax.set_xlabel("Dense-MC sample size")
    ax.set_ylabel("Mean relative deviation")
    save_fig(fig, "fig_dense_mc_boundary_convergence")

    fig, ax1 = plt.subplots(figsize=(6.8, 4.4))
    style_axis(ax1, True)
    ax1.errorbar(df["sample_size"], df["mean_relative_deviation_mean"], yerr=df["mean_relative_deviation_std"], marker="o", color="#7F7F7F", capsize=3, label="Boundary deviation")
    ax1.set_xscale("log")
    ax1.set_xlabel("Dense-MC sample size")
    ax1.set_ylabel("Mean relative deviation")
    ax2 = ax1.twinx()
    ax2.plot(df["sample_size"], df["online_runtime_s_mean"], marker="s", color="#4C78A8", label="Online runtime")
    ax2.set_ylabel("Online runtime (s)")
    save_fig(fig, "fig_dense_mc_error_runtime_tradeoff")


def plot_scale(summary: list[dict]) -> None:
    df = pd.DataFrame(summary)
    for field, basename, ylabel in [
        ("mean_boundary_error", "fig_boundary_error_vs_scale", "Mean boundary error"),
        ("online_search_s", "fig_online_time_vs_scale", "Online search time (s)"),
        ("physical_evaluations", "fig_physical_evaluations_vs_scale", "Physical evaluations"),
        ("NETP_online", "fig_netp_vs_scale", "NETP online"),
    ]:
        fig, ax = plt.subplots(figsize=(7.0, 4.4))
        style_axis(ax, True)
        for method in METHODS:
            part = df[df["method"] == method].sort_values("task_num")
            ax.errorbar(part["task_num"], part[f"{field}_mean"], yerr=part[f"{field}_std"], marker="o", linewidth=2, capsize=3, label=method, color=METHOD_COLORS[method])
        ax.set_xlabel("Task number")
        ax.set_ylabel(ylabel)
        ax.legend(frameon=True, edgecolor="#C7C7C7", fontsize=8.5)
        save_fig(fig, basename)


def plot_budget(rows: list[dict]) -> None:
    df = pd.DataFrame(rows)
    summary = aggregate_mean_std(rows, ["mean_boundary_error", "online_search_s"], ["evaluation_budget", "method"])
    sdf = pd.DataFrame(summary)
    for field, basename, ylabel in [
        ("mean_boundary_error", "fig_boundary_error_vs_evaluation_budget", "Mean boundary error"),
        ("online_search_s", "fig_runtime_vs_evaluation_budget", "Online runtime (s)"),
    ]:
        fig, ax = plt.subplots(figsize=(7.0, 4.4))
        style_axis(ax, True)
        for method in ["LHS-Boundary", "Inner-GA-Physical", "Inner-GA-DNN"]:
            part = sdf[sdf["method"] == method].sort_values("evaluation_budget")
            ax.errorbar(part["evaluation_budget"], part[f"{field}_mean"], yerr=part[f"{field}_std"], marker="o", linewidth=2, capsize=3, label=method, color=METHOD_COLORS[method])
        ax.set_xlabel("Evaluation budget")
        ax.set_ylabel(ylabel)
        ax.legend(frameon=True, edgecolor="#C7C7C7", fontsize=8.5)
        save_fig(fig, basename)


def plot_reevaluation(records: list[dict], summary: list[dict]) -> None:
    df = pd.DataFrame(records)
    for target, xcol, ycol, basename, label in [
        ("delay", "dnn_delay_prediction", "physical_delay_value", "fig_dnn_vs_physical_delay_scatter", "Delay"),
        ("energy", "dnn_energy_prediction", "physical_energy_value", "fig_dnn_vs_physical_energy_scatter", "Energy"),
    ]:
        fig, ax = plt.subplots(figsize=(5.4, 4.6))
        style_axis(ax, True)
        ax.scatter(df[xcol], df[ycol], color="#4C78A8", edgecolor="#222222", alpha=0.8)
        low = min(df[xcol].min(), df[ycol].min())
        high = max(df[xcol].max(), df[ycol].max())
        ax.plot([low, high], [low, high], "--", color="#7F7F7F", label="y=x")
        ax.set_xlabel(f"DNN-predicted {label.lower()}")
        ax.set_ylabel(f"Physical {label.lower()}")
        ax.legend(frameon=True, edgecolor="#C7C7C7")
        save_fig(fig, basename)
    sdf = pd.DataFrame(summary)
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    style_axis(ax)
    ax.bar(["Top-1", "Top-5"], [sdf["Top1_candidate_preservation_rate"].mean(), sdf["Top5_candidate_preservation_rate"].mean()], color=["#F58518", "#54A24B"], edgecolor="#333333")
    ax.set_ylabel("Candidate preservation rate")
    ax.set_ylim(0, 1.05)
    save_fig(fig, "fig_candidate_rank_consistency")


def write_reports(stable: bool, scale_summary: list[dict], budget_rows: list[dict], reevaluation_summary: list[dict], amort_available: bool) -> None:
    scale_df = pd.DataFrame(scale_summary)
    dnn = scale_df[scale_df["method"] == "Inner-GA-DNN"]
    phy = scale_df[scale_df["method"] == "Inner-GA-Physical"]
    merged = dnn.merge(phy, on="task_num", suffixes=("_dnn", "_physical"))
    speed_adv = (merged["online_search_s_mean_physical"] > merged["online_search_s_mean_dnn"]).sum()
    err_adv = (merged["mean_boundary_error_mean_dnn"] < merged["mean_boundary_error_mean_physical"]).sum()
    summary_text = [
        "# SA-BLEA 5.6补充实验Preview报告",
        "",
        f"- 输出目录：`{OUT.as_posix()}`",
        f"- 实际运行seeds：{SEEDS}",
        "- 实验性质：5.6区间边界搜索补充preview，不是formal。",
        "- 规模变量：task_num = 8, 12, 16。",
        "- 代表方案：balanced assignment；未运行SA-BLEA外层多目标优化。",
        "",
        "## 主要发现",
        "",
        f"- Dense-MC稳定性准入：{'通过' if stable else '未通过'}。最高两档样本规模之间的变化率详见`dense_mc_stability_mean_std.csv`。",
        f"- Inner-GA-DNN相对Inner-GA-Physical在规模扩展中在线时间更快的规模数：{speed_adv}/{len(merged)}。",
        f"- Inner-GA-DNN相对Inner-GA-Physical在规模扩展中边界误差更低的规模数：{err_adv}/{len(merged)}。",
        "- LHS-Boundary若在部分规模或预算下更优，应如实保留；本preview不预设DNN必须击败LHS。",
        f"- Base-DNN离线训练成本摊销：{'已完成' if amort_available else '未完成，缺少可靠持久化训练时间'}。",
    ]
    (OUT / "supplement_preview_report.md").write_text("\n".join(summary_text) + "\n", encoding="utf-8")

    gate = [
        "# Formal准入判断",
        "",
        "| 准入项 | 结果 | 说明 |",
        "|---|---|---|",
        f"| Dense-MC最高两档样本变化率<1% | {'通过' if stable else '未通过'} | 以20000为本轮高采样近似参考 |",
        f"| DNN相对Physical在至少2/3 seeds同时降低误差与时间 | 需谨慎 | 本preview按规模聚合，详见scale表 |",
        f"| DNN平均在线时间改善率>50% | 需查看 | 详见scale_extension_mean_std.csv |",
        "| DNN物理复评排序相关性可接受 | 预览完成 | 详见dnn_physical_reevaluation_summary.csv |",
        "| 无严重失控规模 | 需人工复核 | 依据scale_extension_by_seed.csv |",
        "| 预算和指标口径清楚 | 通过 | 已输出metric_definition_report.md |",
        "",
        "## 结论",
        "",
        "本轮建议暂不直接替换正式5.6结论；如导师要求强化5.6，可先补充保存更完整中间结果后再决定是否进入5 seeds formal。",
    ]
    (OUT / "formal_gate_decision.md").write_text("\n".join(gate) + "\n", encoding="utf-8")

    readme = [
        "# SA-BLEA 5.6区间边界搜索补充Preview",
        "",
        "本目录保存5.6补充preview结果。所有实验均为边界搜索子实验，不是formal，不替换正式论文结果。",
        "",
        f"- seeds: {SEEDS}",
        "- scale variable: task_num",
        "- methods: Dense-MC, LHS-Boundary, Inner-GA-Physical, Inner-GA-DNN",
        "- DNN branch: 使用当前Exp-10实现中的轻量边界代理流程；未接入T08/Safe。",
    ]
    (OUT / "README.md").write_text("\n".join(readme) + "\n", encoding="utf-8")
    (OUT / "risk_and_notes.md").write_text(
        "# 风险与备注\n\n"
        "- 本轮为preview，不能直接替换正式5.6图表。\n"
        "- Dense-MC只能称为high-sampling approximate reference。\n"
        "- 摊销分析因缺少可靠Base-DNN训练时间，未生成数值图。\n"
        "- 当前DNN边界搜索复用Exp-10轻量代理流程，应在正文中谨慎表述为代理辅助边界搜索。\n",
        encoding="utf-8",
    )
    captions = [
        "# 图题建议\n\n",
        "- 图5-x Dense-MC高采样近似参考边界稳定性分析\n",
        "- 图5-x 不同任务规模下边界搜索误差变化趋势\n",
        "- 图5-x 不同任务规模下在线搜索时间变化趋势\n",
        "- 图5-x 固定评价预算下边界误差对比\n",
        "- 图5-x DNN候选边界点与物理模型复评结果对比\n",
    ]
    (OUT / "figure_caption_suggestions_cn.md").write_text("".join(captions), encoding="utf-8")


def qa_figures() -> None:
    rows = []
    for path in sorted((OUT / "figures").glob("*")):
        status = "pass"
        note = "ok"
        if path.suffix == ".png":
            im = Image.open(path)
            std = ImageStat.Stat(im.convert("L")).stddev[0]
            if std < 1:
                status, note = "review", "blank-like"
        elif path.suffix == ".pdf" and not path.read_bytes().startswith(b"%PDF"):
            status, note = "review", "bad pdf"
        elif path.suffix == ".svg" and "<svg" not in path.read_text(encoding="utf-8", errors="ignore")[:300]:
            status, note = "review", "bad svg"
        rows.append({"file": str(path.relative_to(OUT)), "status": status, "note": note})
    write_rows(OUT / "logs/figure_qa.csv", rows)


def main() -> None:
    ensure_dirs()
    config = {
        "preview": True,
        "seeds": SEEDS,
        "dense_sample_sizes": SAMPLE_SIZES,
        "task_scales": TASK_SCALES,
        "budgets": BUDGETS,
        "scale_variable": "task_num",
        "representative_solution": "balanced",
    }
    (OUT / "configs/preview_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    if (ROOT / "outputs/plan_sablea_ch5_stage2C_base_20260720_185135/frozen_config_template.json").exists():
        shutil.copy2(ROOT / "outputs/plan_sablea_ch5_stage2C_base_20260720_185135/frozen_config_template.json", OUT / "configs/frozen_config_template.json")

    dense_rows, dense_summary, stable = dense_mc_stability()
    plot_dense(dense_summary)
    scale_rows, scale_summary = scale_extension()
    plot_scale(scale_summary)
    budget_rows = fixed_budget_comparison()
    plot_budget(budget_rows)
    reevaluation_records, reevaluation_summary = dnn_physical_reevaluation()
    plot_reevaluation(reevaluation_records, reevaluation_summary)
    amort_rows, amort_available = amortization(scale_summary)
    metric_audit()
    write_reports(stable, scale_summary, budget_rows, reevaluation_summary, amort_available)
    qa_figures()
    shutil.copy2(Path(__file__), OUT / "logs/sablea_56_supplement_preview.py")
    print(OUT)


if __name__ == "__main__":
    main()
