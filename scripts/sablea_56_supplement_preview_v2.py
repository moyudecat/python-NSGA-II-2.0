from __future__ import annotations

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
    boundary_error,
    evaluate_solution,
    inner_ga_dnn,
    inner_ga_physical,
    load_representative_assignments,
    reevaluate_boundary_candidates,
    train_dnn_boundary_proxy,
)
from src.problem import SchedulingProblem


TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
OUT = ROOT / "outputs" / "02_preview" / f"sablea_56_supplement_v2_{TIMESTAMP}"
SEEDS = [0, 1, 2]
DENSE_SIZES = [10000, 20000, 50000, 100000]
BUDGETS = [256, 512, 1024, 2048]
TASK_NUMS = [8, 12, 16]
DNN_TRAIN_SAMPLES = 500
DNN_HIDDEN = (48, 24)
DNN_MAX_ITER = 500


def ensure_dirs() -> None:
    for sub in [
        "tables",
        "figures",
        "configs",
        "logs",
        "01_dense_reference_stability",
        "02_fixed_budget_same_instance",
        "03_scale_extension",
        "04_physical_reevaluation",
        "05_amortization",
    ]:
        (OUT / sub).mkdir(parents=True, exist_ok=True)


def write_csv(rows: list[dict], path: Path) -> None:
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")


def representative_assignment(task_count: int) -> list[int]:
    pareto = ROOT / "outputs" / "tables" / "exp5_nsga2_mec_pareto.csv"
    if pareto.exists():
        assignments = load_representative_assignments(pareto, task_count)
        assignment = assignments.get("balanced") or next(iter(assignments.values()), None)
        if assignment and len(assignment) == task_count:
            return [int(v) for v in assignment]
    return [i % 2 for i in range(task_count)]


def make_problem(task_num: int, seed: int) -> SchedulingProblem:
    return SchedulingProblem.random(task_num, np.random.default_rng(90000 + task_num * 101 + seed))


def nested_xi_pool(size: int, dimension: int, seed: int) -> tuple[np.ndarray, str]:
    try:
        from scipy.stats import qmc

        m = math.ceil(math.log2(size))
        sampler = qmc.Sobol(d=dimension, scramble=True, seed=seed)
        pool = sampler.random_base2(m)[:size] * 2.0 - 1.0
        return pool, "scrambled_sobol_nested_prefix"
    except Exception:
        rng = np.random.default_rng(seed)
        return rng.uniform(-1.0, 1.0, size=(size, dimension)), "fixed_random_nested_prefix"


def compute_bounds(problem: SchedulingProblem, assignment: list[int], xis: np.ndarray) -> dict:
    values = np.array([evaluate_solution(problem, assignment, xi) for xi in xis], dtype=float)
    return {
        "delay_lower": float(values[:, 0].min()),
        "delay_upper": float(values[:, 0].max()),
        "energy_lower": float(values[:, 1].min()),
        "energy_upper": float(values[:, 1].max()),
    }


def mean_boundary_change(current: dict, previous: dict) -> float:
    keys = ["delay_lower", "delay_upper", "energy_lower", "energy_upper"]
    return float(np.mean([abs(current[k] - previous[k]) / max(abs(previous[k]), 1e-8) for k in keys]))


def mean_boundary_error(row: dict, ref: dict) -> float:
    return float(np.mean([boundary_error(row[k], ref[k]) for k in ["delay_lower", "delay_upper", "energy_lower", "energy_upper"]]))


def summarize(df: pd.DataFrame, group_cols: list[str], value_cols: list[str]) -> pd.DataFrame:
    rows = []
    for keys, part in df.groupby(group_cols, sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(group_cols, keys))
        for col in value_cols:
            row[f"{col}_mean"] = float(part[col].mean())
            row[f"{col}_std"] = float(part[col].std(ddof=0))
        rows.append(row)
    return pd.DataFrame(rows)


def save_fig(fig: plt.Figure, name: str) -> list[Path]:
    paths = []
    for ext in ["png", "pdf", "svg"]:
        path = OUT / "figures" / f"{name}.{ext}"
        if ext == "png":
            fig.savefig(path, dpi=600, bbox_inches="tight")
        else:
            fig.savefig(path, bbox_inches="tight")
        paths.append(path)
    plt.close(fig)
    return paths


def style(ax: plt.Axes) -> None:
    ax.grid(True, axis="y", color="#D9D9D9", alpha=0.28)
    ax.set_facecolor("white")
    for spine in ax.spines.values():
        spine.set_color("#333333")


def dense_reference_stability() -> tuple[dict[int, dict], bool]:
    rows = []
    final_refs = {}
    for seed in SEEDS:
        task_num = 8
        problem = make_problem(task_num, seed)
        assignment = representative_assignment(task_num)
        dimension = task_num * 5
        pool, method = nested_xi_pool(max(DENSE_SIZES), dimension, 61000 + seed)
        previous = None
        per_seed = {}
        runtimes = {}
        for size in DENSE_SIZES:
            start = time.perf_counter()
            bounds = compute_bounds(problem, assignment, pool[:size])
            runtime = time.perf_counter() - start
            per_seed[size] = bounds
            runtimes[size] = runtime
            adjacent = mean_boundary_change(bounds, previous) if previous else float("nan")
            rows.append(
                {
                    "seed": seed,
                    "task_num": task_num,
                    "sample_size": size,
                    "sample_method": method,
                    **bounds,
                    "adjacent_boundary_change_rate": adjacent,
                    "runtime_s": runtime,
                    "xi_seed": 61000 + seed,
                }
            )
            previous = bounds
        ref = per_seed[max(DENSE_SIZES)]
        final_refs[seed] = {"problem": problem, "assignment": assignment, "xi_pool": pool, "ref": ref, "sample_method": method}
        for row in rows:
            if row["seed"] == seed:
                row["relative_to_100000_mean_error"] = mean_boundary_error(row, ref)
    by_seed = pd.DataFrame(rows)
    by_seed.to_csv(OUT / "tables" / "dense_reference_nested_by_seed.csv", index=False, encoding="utf-8-sig")
    shutil.copy2(OUT / "tables" / "dense_reference_nested_by_seed.csv", OUT / "01_dense_reference_stability" / "dense_reference_nested_by_seed.csv")
    summary = summarize(
        by_seed,
        ["sample_size"],
        ["delay_lower", "delay_upper", "energy_lower", "energy_upper", "adjacent_boundary_change_rate", "relative_to_100000_mean_error", "runtime_s"],
    )
    summary.to_csv(OUT / "tables" / "dense_reference_nested_summary.csv", index=False, encoding="utf-8-sig")
    shutil.copy2(OUT / "tables" / "dense_reference_nested_summary.csv", OUT / "01_dense_reference_stability" / "dense_reference_nested_summary.csv")
    final_ref_rows = [{"seed": seed, **pack["ref"], "sample_method": pack["sample_method"], "sample_size": max(DENSE_SIZES)} for seed, pack in final_refs.items()]
    write_csv(final_ref_rows, OUT / "tables" / "dense_reference_final_bounds.csv")
    config = {"seeds": SEEDS, "sample_sizes": DENSE_SIZES, "task_num": 8, "nested": True, "sample_method": "scrambled Sobol if scipy available; otherwise fixed random prefix", "admission": "50000_to_100000_mean_four_boundary_change_rate_lt_1_percent"}
    (OUT / "configs" / "dense_reference_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    last_change = float(summary.loc[summary["sample_size"] == 100000, "adjacent_boundary_change_rate_mean"].iloc[0])
    stable = last_change < 0.01
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    style(ax)
    ax.errorbar(summary["sample_size"], summary["relative_to_100000_mean_error_mean"], yerr=summary["relative_to_100000_mean_error_std"], marker="o", color="#1F4E79", capsize=3)
    ax.set_xscale("log")
    ax.set_xlabel("Nested Dense-MC sample size")
    ax.set_ylabel("Mean relative boundary deviation")
    save_fig(fig, "fig_dense_reference_nested_convergence")
    return final_refs, stable


def budget_to_ga_params(budget: int) -> tuple[int, int]:
    population = 16
    generations = max(1, budget // (4 * population))
    return population, generations


def evaluate_methods(problem: SchedulingProblem, assignment: list[int], seed: int, ref: dict, budget: int, xi_pool: np.ndarray | None = None) -> list[dict]:
    rows = []
    task_num = len(assignment)
    dimension = task_num * 5
    # LHS/nested sample baseline. For Sobol pool this is a deterministic prefix; otherwise fixed random prefix.
    if xi_pool is None:
        xi_pool, _ = nested_xi_pool(max(budget, 2048), dimension, 62000 + seed)
    start = time.perf_counter()
    lhs_bounds = compute_bounds(problem, assignment, xi_pool[:budget])
    online = time.perf_counter() - start
    rows.append({"method": "LHS-Boundary", **lhs_bounds, "online_search_s": online, "total_runtime_s": online, "physical_search_evaluations": budget, "surrogate_evaluations": 0, "final_physical_reevaluations": 0})
    pop, gens = budget_to_ga_params(budget)
    start = time.perf_counter()
    physical = inner_ga_physical(problem, assignment, dimension, np.random.default_rng(63000 + seed + budget), pop, gens)
    online = time.perf_counter() - start
    rows.append({"method": "Inner-GA-Physical", **{k: physical[k] for k in ["delay_lower", "delay_upper", "energy_lower", "energy_upper"]}, "online_search_s": online, "total_runtime_s": online, "physical_search_evaluations": int(physical["physical_evaluations"]), "surrogate_evaluations": 0, "final_physical_reevaluations": 0})
    start = time.perf_counter()
    model, x_scaler, y_scaler = train_dnn_boundary_proxy(problem, assignment, dimension, np.random.default_rng(64000 + seed + budget), DNN_TRAIN_SAMPLES, DNN_HIDDEN, DNN_MAX_ITER)
    offline = time.perf_counter() - start
    start = time.perf_counter()
    candidates = inner_ga_dnn(dimension, np.random.default_rng(65000 + seed + budget), pop, gens, model, x_scaler, y_scaler)
    dnn_bounds = reevaluate_boundary_candidates(problem, assignment, candidates)
    online = time.perf_counter() - start
    rows.append({"method": "Inner-GA-DNN", **{k: dnn_bounds[k] for k in ["delay_lower", "delay_upper", "energy_lower", "energy_upper"]}, "online_search_s": online, "offline_training_s": offline, "total_runtime_s": offline + online, "physical_search_evaluations": 0, "surrogate_evaluations": int(candidates["dnn_evaluations"]), "final_physical_reevaluations": int(dnn_bounds["final_physical_reevaluations"])})
    for row in rows:
        row["mean_boundary_error"] = mean_boundary_error(row, ref)
        row.setdefault("offline_training_s", 0.0)
        row["physical_evaluations"] = row["physical_search_evaluations"] + row["final_physical_reevaluations"]
    return rows


def fixed_budget_same_instance(final_refs: dict[int, dict]) -> pd.DataFrame:
    rows = []
    for seed, pack in final_refs.items():
        problem = pack["problem"]
        assignment = pack["assignment"]
        ref = pack["ref"]
        xi_pool = pack["xi_pool"]
        for budget in BUDGETS:
            for row in evaluate_methods(problem, assignment, seed, ref, budget, xi_pool):
                row.update({"seed": seed, "task_num": len(assignment), "evaluation_budget": budget, "reference_sample_size": 100000})
                rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "tables" / "fixed_budget_same_instance_by_seed.csv", index=False, encoding="utf-8-sig")
    shutil.copy2(OUT / "tables" / "fixed_budget_same_instance_by_seed.csv", OUT / "02_fixed_budget_same_instance" / "fixed_budget_same_instance_by_seed.csv")
    summary = summarize(df, ["evaluation_budget", "method"], ["mean_boundary_error", "online_search_s", "total_runtime_s", "physical_search_evaluations", "surrogate_evaluations", "final_physical_reevaluations", "physical_evaluations"])
    summary.to_csv(OUT / "tables" / "fixed_budget_same_instance_summary.csv", index=False, encoding="utf-8-sig")
    shutil.copy2(OUT / "tables" / "fixed_budget_same_instance_summary.csv", OUT / "02_fixed_budget_same_instance" / "fixed_budget_same_instance_summary.csv")
    return df


def scale_extension_v2(dense_stable: bool) -> pd.DataFrame:
    rows = []
    if not dense_stable:
        pd.DataFrame(rows).to_csv(OUT / "tables" / "scale_extension_v2_by_seed.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame(rows).to_csv(OUT / "tables" / "scale_extension_v2_summary.csv", index=False, encoding="utf-8-sig")
        return pd.DataFrame(rows)
    for task_num in TASK_NUMS:
        for seed in SEEDS:
            problem = make_problem(task_num, seed)
            assignment = representative_assignment(task_num)
            dimension = task_num * 5
            pool, method = nested_xi_pool(100000, dimension, 66000 + task_num * 17 + seed)
            start = time.perf_counter()
            ref = compute_bounds(problem, assignment, pool)
            dense_runtime = time.perf_counter() - start
            rows.append({"task_num": task_num, "seed": seed, "method": "Dense-MC", **ref, "mean_boundary_error": 0.0, "online_search_s": dense_runtime, "offline_training_s": 0.0, "total_runtime_s": dense_runtime, "physical_search_evaluations": 100000, "surrogate_evaluations": 0, "final_physical_reevaluations": 0, "physical_evaluations": 100000, "reference_sample_size": 100000, "sample_method": method, "dnn_reused_across_outer_candidates": False})
            for row in evaluate_methods(problem, assignment, seed + task_num * 100, ref, 512, pool):
                row.update({"task_num": task_num, "seed": seed, "reference_sample_size": 100000, "sample_method": method, "dnn_reused_across_outer_candidates": False})
                rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "tables" / "scale_extension_v2_by_seed.csv", index=False, encoding="utf-8-sig")
    shutil.copy2(OUT / "tables" / "scale_extension_v2_by_seed.csv", OUT / "03_scale_extension" / "scale_extension_v2_by_seed.csv")
    summary = summarize(df, ["task_num", "method"], ["mean_boundary_error", "online_search_s", "offline_training_s", "total_runtime_s", "physical_evaluations", "surrogate_evaluations", "final_physical_reevaluations"])
    summary.to_csv(OUT / "tables" / "scale_extension_v2_summary.csv", index=False, encoding="utf-8-sig")
    shutil.copy2(OUT / "tables" / "scale_extension_v2_summary.csv", OUT / "03_scale_extension" / "scale_extension_v2_summary.csv")
    return df


def dnn_physical_reevaluation_v2() -> tuple[pd.DataFrame, pd.DataFrame]:
    records = []
    for seed in SEEDS:
        task_num = 8
        problem = make_problem(task_num, seed)
        assignment = representative_assignment(task_num)
        dimension = task_num * 5
        model, x_scaler, y_scaler = train_dnn_boundary_proxy(problem, assignment, dimension, np.random.default_rng(71000 + seed), DNN_TRAIN_SAMPLES, DNN_HIDDEN, DNN_MAX_ITER)
        def pred(batch: np.ndarray) -> np.ndarray:
            return y_scaler.inverse_transform(model.predict(x_scaler.transform(batch)))
        pool, _ = nested_xi_pool(512, dimension, 72000 + seed)
        pred_pool = pred(pool)
        phys_pool = np.array([evaluate_solution(problem, assignment, xi) for xi in pool], dtype=float)
        candidates = inner_ga_dnn(dimension, np.random.default_rng(73000 + seed), 16, 8, model, x_scaler, y_scaler)
        for idx, (boundary_type, target_idx, minimize) in enumerate([("delay_lower", 0, True), ("delay_upper", 0, False), ("energy_lower", 1, True), ("energy_upper", 1, False)]):
            xi = candidates[f"{boundary_type}_xi"]
            prediction = pred(np.array([xi]))[0]
            physical = evaluate_solution(problem, assignment, xi)
            pred_vals = np.concatenate([pred_pool[:, target_idx], [prediction[target_idx]]])
            phys_vals = np.concatenate([phys_pool[:, target_idx], [physical[target_idx]]])
            pos = len(pred_vals) - 1
            pred_order = np.argsort(pred_vals if minimize else -pred_vals)
            phys_order = np.argsort(phys_vals if minimize else -phys_vals)
            rank_before = int(np.where(pred_order == pos)[0][0] + 1)
            rank_after = int(np.where(phys_order == pos)[0][0] + 1)
            pred_boundary = float(prediction[target_idx])
            physical_boundary = float(physical[target_idx])
            abs_error = abs(pred_boundary - physical_boundary)
            records.append({
                "seed": seed,
                "candidate_id": idx,
                "boundary_type": boundary_type,
                "target": "delay" if target_idx == 0 else "energy",
                "dnn_delay_prediction": float(prediction[0]),
                "physical_delay_value": float(physical[0]),
                "dnn_energy_prediction": float(prediction[1]),
                "physical_energy_value": float(physical[1]),
                "absolute_error": abs_error,
                "relative_error": abs_error / max(abs(physical_boundary), 1e-8),
                "rank_before_reevaluation": rank_before,
                "rank_after_reevaluation": rank_after,
                "ranking_flipped": rank_before != rank_after,
                "boundary_value_change_after_reevaluation": physical_boundary - pred_boundary,
                "physical_reevaluation_improved_boundary": (physical_boundary < pred_boundary) if minimize else (physical_boundary > pred_boundary),
            })
    rec = pd.DataFrame(records)
    rec.to_csv(OUT / "tables" / "dnn_physical_reevaluation_records_v2.csv", index=False, encoding="utf-8-sig")
    shutil.copy2(OUT / "tables" / "dnn_physical_reevaluation_records_v2.csv", OUT / "04_physical_reevaluation" / "dnn_physical_reevaluation_records_v2.csv")
    rows = []
    for keys, part in rec.groupby(["boundary_type", "target"]):
        rows.append({
            "boundary_type": keys[0],
            "target": keys[1],
            "MAE": float(part["absolute_error"].mean()),
            "RMSE": float(np.sqrt(np.mean(part["absolute_error"].to_numpy(float) ** 2))),
            "WMAPE": float(part["absolute_error"].sum() / max(part.apply(lambda r: abs(r["physical_delay_value"] if r["target"] == "delay" else r["physical_energy_value"]), axis=1).sum(), 1e-8)),
            "ranking_flip_rate": float(part["ranking_flipped"].mean()),
            "physical_reevaluation_improvement_rate": float(part["physical_reevaluation_improved_boundary"].mean()),
            "avg_correction_magnitude": float(part["boundary_value_change_after_reevaluation"].abs().mean()),
            "Top1_preservation": float((part["rank_after_reevaluation"] == 1).mean()),
            "Top5_preservation": float((part["rank_after_reevaluation"] <= 5).mean()),
        })
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "tables" / "dnn_physical_reevaluation_summary_v2.csv", index=False, encoding="utf-8-sig")
    shutil.copy2(OUT / "tables" / "dnn_physical_reevaluation_summary_v2.csv", OUT / "04_physical_reevaluation" / "dnn_physical_reevaluation_summary_v2.csv")
    return rec, summary


def make_plots(dense_summary: pd.DataFrame, budget_summary: pd.DataFrame, scale_summary: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    style(ax)
    ax.errorbar(dense_summary["sample_size"], dense_summary["adjacent_boundary_change_rate_mean"], yerr=dense_summary["adjacent_boundary_change_rate_std"], marker="o", color="#1F4E79", capsize=3)
    ax.axhline(0.01, color="#D9822B", linestyle="--", linewidth=1.1, label="1% gate")
    ax.set_xscale("log")
    ax.set_xlabel("Nested Dense-MC sample size")
    ax.set_ylabel("Adjacent boundary change rate")
    ax.legend()
    save_fig(fig, "fig_dense_reference_nested_convergence")
    if not budget_summary.empty:
        for metric, ylabel, name in [
            ("mean_boundary_error_mean", "Mean boundary error", "fig_boundary_error_vs_budget_same_instance"),
            ("online_search_s_mean", "Online search time (s)", "fig_online_time_vs_budget_same_instance"),
            ("physical_evaluations_mean", "Physical evaluations", "fig_physical_calls_vs_budget_same_instance"),
        ]:
            fig, ax = plt.subplots(figsize=(6.8, 4.3))
            style(ax)
            for method, part in budget_summary.groupby("method"):
                ax.errorbar(part["evaluation_budget"], part[metric], yerr=part[metric.replace("_mean", "_std")], marker="o", capsize=3, label=method)
            ax.set_xscale("log", base=2)
            ax.set_xlabel("Evaluation budget")
            ax.set_ylabel(ylabel)
            ax.legend(fontsize=8.5)
            save_fig(fig, name)
    if not scale_summary.empty:
        fig, ax = plt.subplots(figsize=(6.8, 4.3))
        style(ax)
        for method, part in scale_summary.groupby("method"):
            if method == "Dense-MC":
                continue
            ax.errorbar(part["task_num"], part["mean_boundary_error_mean"], yerr=part["mean_boundary_error_std"], marker="o", capsize=3, label=method)
        ax.set_xlabel("Number of tasks")
        ax.set_ylabel("Mean boundary error")
        ax.legend(fontsize=8.5)
        save_fig(fig, "fig_scale_extension_v2_boundary_error")


def qa_figures() -> None:
    rows = []
    for p in sorted((OUT / "figures").glob("*")):
        if p.suffix.lower() == ".png":
            img = Image.open(p).convert("L")
            std = ImageStat.Stat(img).stddev[0]
            rows.append({"file": str(p.relative_to(OUT)), "status": "pass" if std > 1 else "fail", "note": f"std={std:.3f}"})
        elif p.suffix.lower() in [".pdf", ".svg"]:
            rows.append({"file": str(p.relative_to(OUT)), "status": "pass" if p.stat().st_size > 1000 else "fail", "note": f"bytes={p.stat().st_size}"})
    write_csv(rows, OUT / "logs" / "figure_qa.csv")


def write_reports(dense_stable: bool, budget_df: pd.DataFrame, scale_df: pd.DataFrame, ree_summary: pd.DataFrame) -> None:
    dense = pd.read_csv(OUT / "tables" / "dense_reference_nested_summary.csv")
    last_change = float(dense.loc[dense["sample_size"] == 100000, "adjacent_boundary_change_rate_mean"].iloc[0])
    physical_rows = budget_df[budget_df["method"] == "Inner-GA-Physical"]
    dnn_rows = budget_df[budget_df["method"] == "Inner-GA-DNN"]
    merged = pd.merge(
        dnn_rows[["seed", "evaluation_budget", "mean_boundary_error", "online_search_s", "total_runtime_s"]],
        physical_rows[["seed", "evaluation_budget", "mean_boundary_error", "online_search_s", "total_runtime_s"]],
        on=["seed", "evaluation_budget"],
        suffixes=("_dnn", "_physical"),
    )
    simultaneous = int(((merged["mean_boundary_error_dnn"] < merged["mean_boundary_error_physical"]) & (merged["online_search_s_dnn"] < merged["online_search_s_physical"])).sum())
    time_improve = float(1 - dnn_rows["online_search_s"].mean() / max(physical_rows["online_search_s"].mean(), 1e-8))
    train_mean = float(dnn_rows["offline_training_s"].mean()) if "offline_training_s" in dnn_rows else float("nan")
    online_saved = float(physical_rows["online_search_s"].mean() - dnn_rows["online_search_s"].mean())
    break_even = train_mean / online_saved if online_saved > 0 and not math.isnan(train_mean) else float("nan")
    report = [
        "# SA-BLEA 5.6补充实验Preview-v2报告",
        "",
        f"- 输出目录：`{OUT.as_posix()}`",
        f"- 实际seeds：{SEEDS}",
        "- 本轮不是formal，未运行SA-BLEA外层多目标优化，未修改正式5.6表图。",
        "",
        "## 关键回答",
        "",
        "1. Preview-v1与正式Base-DNN配置是否一致：不一致。v1使用轻量边界proxy，不是5.2正式Base-DNN。",
        f"2. Dense嵌套参考是否达到<1%：{'通过' if dense_stable else '未通过'}，50000到100000平均四边界变化率为 {last_change:.4%}。",
        "3. 固定预算口径是否修复：已修复，同一seed使用同一SchedulingProblem、同一balanced assignment和同一Dense参考，不再使用seed + budget * 3。",
        f"4. DNN相对Physical同时降低误差和时间的记录数：{simultaneous}/{len(merged)} 个seed-budget组合。",
        f"5. DNN平均在线时间改善率：{time_improve:.2%}；total runtime包含offline_training_s。",
        f"6. 代理模型需要复用约 {break_even:.2f} 次才能抵消本轮平均离线训练时间（若为nan则表示在线节省不足或训练时间不可用）。",
        "7. 当前5.6建议：若DNN误差仍高于Physical，则应收缩为效率型结论，不声称双重改善。",
        f"8. 是否建议进入5 seeds formal：{'可以考虑' if dense_stable else '暂不建议'}。",
        "9. 现有正式5.6表图风险：需要注意Dense参考稳定性和固定预算同实例口径，建议正式替换前继续复核。",
        "",
        "## DNN物理复评摘要",
        "",
        "```csv",
        ree_summary.to_csv(index=False).strip(),
        "```",
    ]
    (OUT / "supplement_preview_v2_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    gate = [
        "# Preview-v2 Formal Gate Decision",
        "",
        f"- Dense 50000->100000稳定性门槛：{'PASS' if dense_stable else 'FAIL'} ({last_change:.4%})",
        f"- 原强准入：至少2/3 seeds同时降低误差和时间。本轮固定预算组合结果为 {simultaneous}/{len(merged)}，仅作preview参考。",
        f"- 平均在线时间改善率：{time_improve:.2%}",
        "- 结论：不得因时间优势而伪装误差优势；若进入正文，应采用效率型收缩表述。",
    ]
    (OUT / "formal_gate_decision.md").write_text("\n".join(gate) + "\n", encoding="utf-8")
    amort = [{
        "item": "boundary_proxy_offline_training_s_mean",
        "value": train_mean,
        "status": "preview_measured",
        "note": "Exp-10 boundary proxy training time, not Exp-8 Base-DNN persisted training time.",
    }, {
        "item": "online_time_saved_vs_physical_mean",
        "value": online_saved,
        "status": "preview_measured",
        "note": "Mean Inner-GA-Physical online time minus Inner-GA-DNN online time across fixed budget rows.",
    }, {
        "item": "break_even_reuse_count",
        "value": break_even,
        "status": "computed_if_positive_saving",
        "note": "Number of reuses needed to amortize boundary proxy offline training under preview conditions.",
    }]
    write_csv(amort, OUT / "tables" / "surrogate_amortization_v2.csv")
    shutil.copy2(OUT / "tables" / "surrogate_amortization_v2.csv", OUT / "05_amortization" / "surrogate_amortization_v2.csv")
    (OUT / "README.md").write_text("\n".join([
        "# SA-BLEA 5.6补充实验Preview-v2",
        "",
        "本目录为5.6区间边界搜索补充preview，不是formal结果。",
        "未运行SA-BLEA外层多目标优化，未接入T08/Safe配置，未覆盖旧outputs。",
        "",
        "核心修复：Dense-MC嵌套参考、固定预算同实例口径、Exp-10边界proxy配置对齐。",
    ]) + "\n", encoding="utf-8")
    shutil.copy2(Path(__file__), OUT / "logs" / Path(__file__).name)


def main() -> None:
    ensure_dirs()
    config = {
        "seeds": SEEDS,
        "dense_sample_sizes": DENSE_SIZES,
        "budgets": BUDGETS,
        "task_nums": TASK_NUMS,
        "dnn_boundary_proxy": {"train_samples": DNN_TRAIN_SAMPLES, "hidden_layer_sizes": DNN_HIDDEN, "max_iter": DNN_MAX_ITER},
        "not_formal": True,
    }
    (OUT / "configs" / "preview_v2_runtime_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    if (ROOT / "outputs/plan_sablea_ch5_stage2C_base_20260720_185135/frozen_config_template.json").exists():
        shutil.copy2(ROOT / "outputs/plan_sablea_ch5_stage2C_base_20260720_185135/frozen_config_template.json", OUT / "configs/frozen_config_template.json")
    final_refs, dense_stable = dense_reference_stability()
    budget_df = fixed_budget_same_instance(final_refs)
    scale_df = scale_extension_v2(dense_stable)
    _, ree_summary = dnn_physical_reevaluation_v2()
    dense_summary = pd.read_csv(OUT / "tables" / "dense_reference_nested_summary.csv")
    budget_summary = pd.read_csv(OUT / "tables" / "fixed_budget_same_instance_summary.csv")
    scale_summary = pd.read_csv(OUT / "tables" / "scale_extension_v2_summary.csv") if (OUT / "tables" / "scale_extension_v2_summary.csv").stat().st_size > 3 else pd.DataFrame()
    make_plots(dense_summary, budget_summary, scale_summary)
    qa_figures()
    write_reports(dense_stable, budget_df, scale_df, ree_summary)
    print(OUT)


if __name__ == "__main__":
    main()
