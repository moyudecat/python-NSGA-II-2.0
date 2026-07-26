from __future__ import annotations

import csv
import json
import math
import re
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageStat

from plot_style_sablea_ch5 import (
    ABLATION_COLORS,
    ALG_COLORS,
    BOUNDARY_COLORS,
    CN_FONT,
    EN_FONT,
    PALETTE,
    SOLUTION_COLORS,
    SOLUTION_NAME,
)


ROOT = Path.cwd()
TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
OUT = ROOT / "outputs" / "08_misc" / f"beautified_sablea_ch5_figures_bilingual_{TIMESTAMP}"
BASE = ROOT / "outputs" / "postprocess_sablea_ch5_base_dnn_20260720_190003"
TABLE_FINAL = BASE / "tables_final"

MAIN_PNG = OUT / "01_main_figures_png"
MAIN_PDF = OUT / "02_main_figures_pdf"
MAIN_SVG = OUT / "03_main_figures_svg"
APP_BASE = OUT / "04_appendix_candidates"
APP_PNG = APP_BASE / "png"
APP_PDF = APP_BASE / "pdf"
APP_SVG = APP_BASE / "svg"
SRC_DIR = OUT / "05_source_tables"
SCRIPT_DIR = OUT / "06_scripts"
LOG_DIR = OUT / "07_logs"

RECORDS: list["FigureRecord"] = []
QA_ROWS: list[dict[str, str]] = []


@dataclass
class FigureRecord:
    figure_id: str
    filename: str
    title_cn: str
    source_csv: str
    target_usage: str
    caption_suggestion: str
    text_interpretation_keypoint: str
    risk_note: str
    include_in_main_text: str
    png: str
    pdf: str
    svg: str


def require_file(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"Missing required source file: {path}")
    return path


def ensure_new_output_dir() -> None:
    if OUT.exists():
        raise FileExistsError(f"Output directory already exists: {OUT}")
    for path in [MAIN_PNG, MAIN_PDF, MAIN_SVG, APP_PNG, APP_PDF, APP_SVG, SRC_DIR, SCRIPT_DIR, LOG_DIR]:
        path.mkdir(parents=True, exist_ok=False)


def setup_style() -> None:
    matplotlib.rcParams.update(
        {
            "font.family": [EN_FONT, CN_FONT, "DejaVu Sans"],
            "axes.unicode_minus": False,
            "figure.dpi": 160,
            "savefig.dpi": 600,
            "axes.edgecolor": PALETTE["axis"],
            "axes.linewidth": 0.8,
            "axes.labelsize": 11,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9.2,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def style_axis(ax, grid_axis: str = "y") -> None:
    ax.set_facecolor("white")
    ax.grid(True, axis=grid_axis, color=PALETTE["grid"], linewidth=0.6, alpha=0.35)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_color(PALETTE["axis"])
        spine.set_linewidth(0.8)


def annotate_bars(ax, bars, values, fmt="{:.3f}", log=False, pad=0.025) -> None:
    values = list(values)
    ylim = ax.get_ylim()
    span = ylim[1] - ylim[0]
    for bar, val in zip(bars, values):
        plotted = bar.get_height()
        if log:
            y = plotted * 1.18
        else:
            y = plotted + span * pad
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            y,
            fmt.format(val),
            ha="center",
            va="bottom",
            fontsize=8.5,
            color="#222222",
        )


def save_all(fig, basename: str, main_text: bool = True) -> dict[str, Path]:
    png_dir, pdf_dir, svg_dir = (MAIN_PNG, MAIN_PDF, MAIN_SVG) if main_text else (APP_PNG, APP_PDF, APP_SVG)
    paths = {
        "png": png_dir / f"{basename}.png",
        "pdf": pdf_dir / f"{basename}.pdf",
        "svg": svg_dir / f"{basename}.svg",
    }
    fig.tight_layout()
    fig.savefig(paths["png"], dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(paths["pdf"], bbox_inches="tight", facecolor="white")
    fig.savefig(paths["svg"], bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return paths


def add_record(
    figure_id: str,
    filename: str,
    title_cn: str,
    source_csv: str,
    include: str,
    paths: dict[str, Path],
    keypoint: str,
    risk: str = "无",
) -> None:
    RECORDS.append(
        FigureRecord(
            figure_id=figure_id,
            filename=filename,
            title_cn=title_cn,
            source_csv=source_csv,
            target_usage="正文主图" if include == "yes" else "附录或备用",
            caption_suggestion=f"图5-x {title_cn}",
            text_interpretation_keypoint=keypoint,
            risk_note=risk,
            include_in_main_text=include,
            png=str(paths["png"].relative_to(OUT)).replace("\\", "/"),
            pdf=str(paths["pdf"].relative_to(OUT)).replace("\\", "/"),
            svg=str(paths["svg"].relative_to(OUT)).replace("\\", "/"),
        )
    )


def parse_mean_std(value) -> tuple[float, float]:
    text = str(value).replace("±", "+/-").replace("¡À", "+/-").strip()
    if "+/-" in text:
        a, b = text.split("+/-", 1)
        return float(a.strip()), float(b.strip())
    nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", text)
    if len(nums) >= 2:
        return float(nums[0]), float(nums[1])
    if len(nums) == 1:
        return float(nums[0]), 0.0
    return 0.0, 0.0


def copy_sources() -> None:
    sources = [
        ROOT / "outputs/tables/exp1_prediction_errors.csv",
        ROOT / "outputs/tables/exp5_hv_igd_summary.csv",
        ROOT / "outputs/tables/exp6_ablation_summary.csv",
        ROOT / "outputs/tables/exp5_nsga2_mec_pareto.csv",
        ROOT / "outputs/tables/exp11_representative_solutions.csv",
        ROOT / "outputs/tables/exp11_solution_task_detail.csv",
        TABLE_FINAL / "exp1_surrogate_metrics.csv",
        TABLE_FINAL / "exp1_error_percentiles.csv",
        TABLE_FINAL / "table_exp5_final_hv_igd_summary.csv",
        TABLE_FINAL / "table_exp6_ablation_summary.csv",
        TABLE_FINAL / "table_exp7_det_vs_sablea_tradeoff.csv",
        TABLE_FINAL / "table_exp10_boundary_multiseed.csv",
        TABLE_FINAL / "table_exp10_boundary_multiseed_parsed_for_pareto.csv",
        TABLE_FINAL / "table_exp11_representative_solutions.csv",
        TABLE_FINAL / "table_exp8_resource_scaling_summary.csv",
    ]
    for src in sources:
        require_file(src)
        shutil.copy2(src, SRC_DIR / src.name)


def plot_surrogate_cdf() -> None:
    df = pd.read_csv(require_file(ROOT / "outputs/tables/exp1_prediction_errors.csv"))
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    style_axis(ax, "both")
    specs = [
        ("total_delay_absolute_error", "Total delay", PALETTE["blue"], "o"),
        ("total_energy_absolute_error", "Total energy", PALETTE["orange"], "s"),
    ]
    for col, label, color, marker in specs:
        vals = np.sort(df[col].to_numpy(float))
        y = np.arange(1, len(vals) + 1) / len(vals)
        ax.plot(vals, y, color=color, linewidth=2.0, marker=marker, markevery=max(len(vals) // 12, 1), markersize=4.2, label=label)
    ax.set_xlabel("Absolute error")
    ax.set_ylabel("Cumulative probability")
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=True, edgecolor=PALETTE["light_gray"], loc="lower right")
    paths = save_all(fig, "fig_5_2_surrogate_error_cdf_bilingual")
    add_record("5.2-CDF", "fig_5_2_surrogate_error_cdf_bilingual", "代理模型系统总时延与系统总能耗绝对误差CDF", "exp1_prediction_errors.csv", "yes", paths, "展示Base-DNN在两个核心目标上的整体误差分布。")


def plot_surrogate_percentiles() -> None:
    df = pd.read_csv(require_file(ROOT / "outputs/tables/exp1_prediction_errors.csv"))
    labels = ["P50", "P75", "P90", "P95", "P99", "Max"]
    stats = {}
    for label, col in [("Total delay", "total_delay_absolute_error"), ("Total energy", "total_energy_absolute_error")]:
        vals = df[col].to_numpy(float)
        stats[label] = [np.percentile(vals, p) for p in [50, 75, 90, 95, 99]] + [vals.max()]
    x = np.arange(len(labels))
    width = 0.34
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    style_axis(ax)
    b1 = ax.bar(x - width / 2, stats["Total delay"], width, label="Total delay", color=PALETTE["blue"], edgecolor="#333333", linewidth=0.5)
    b2 = ax.bar(x + width / 2, stats["Total energy"], width, label="Total energy", color=PALETTE["orange"], edgecolor="#333333", linewidth=0.5)
    ax.set_xlabel("Percentile")
    ax.set_ylabel("Absolute error")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, max(max(stats["Total delay"]), max(stats["Total energy"])) * 1.20)
    annotate_bars(ax, b1, stats["Total delay"], "{:.2f}")
    annotate_bars(ax, b2, stats["Total energy"], "{:.2f}")
    ax.legend(frameon=True, edgecolor=PALETTE["light_gray"], loc="upper left")
    paths = save_all(fig, "fig_5_2_surrogate_error_percentiles_bilingual")
    add_record("5.2-PCT", "fig_5_2_surrogate_error_percentiles_bilingual", "代理模型绝对误差分位数对比", "exp1_prediction_errors.csv", "yes", paths, "补充说明中位数、高分位数和最大误差，避免仅依赖均值指标。")


def plot_hv_igd() -> None:
    df = pd.read_csv(require_file(ROOT / "outputs/tables/exp5_hv_igd_summary.csv"))
    df["method"] = df["method"].replace({"SA-BLEA-Lite": "SA-BLEA"})
    order = ["SA-BLEA", "NSGA-II", "MOEA/D", "AGE-MOEA-II", "C-TAEA"]
    for metric, basename, figid, title in [
        ("HV", "fig_5_3_hv_convergence_bilingual", "5.3-HV", "不同算法的HV收敛曲线"),
        ("IGD", "fig_5_3_igd_convergence_bilingual", "5.3-IGD", "不同算法的IGD收敛曲线"),
    ]:
        fig, ax = plt.subplots(figsize=(6.8, 4.2))
        style_axis(ax, "both")
        for method in order:
            part = df[df["method"] == method].sort_values("generation")
            if part.empty:
                continue
            x = part["generation"].to_numpy()
            mean = part[f"{metric}_mean"].to_numpy(float)
            std = part[f"{metric}_std"].to_numpy(float)
            ax.plot(x, mean, label=method, color=ALG_COLORS[method], linewidth=2.4 if method == "SA-BLEA" else 1.75, marker="o", markersize=4.5)
            ax.fill_between(x, mean - std, mean + std, color=ALG_COLORS[method], alpha=0.13)
        ax.set_xlabel("Generation")
        ax.set_ylabel(metric)
        ax.legend(frameon=True, edgecolor=PALETTE["light_gray"], ncol=2, loc="best")
        paths = save_all(fig, basename)
        add_record(figid, basename, title, "exp5_hv_igd_summary.csv", "yes", paths, f"比较多算法在{metric}指标上的收敛趋势。")

    fig, axes = plt.subplots(2, 1, figsize=(6.8, 7.0), sharex=True)
    for ax, metric in zip(axes, ["HV", "IGD"]):
        style_axis(ax, "both")
        for method in order:
            part = df[df["method"] == method].sort_values("generation")
            if part.empty:
                continue
            x = part["generation"].to_numpy()
            mean = part[f"{metric}_mean"].to_numpy(float)
            std = part[f"{metric}_std"].to_numpy(float)
            ax.plot(x, mean, label=method, color=ALG_COLORS[method], linewidth=2.4 if method == "SA-BLEA" else 1.75, marker="o", markersize=4.3)
            ax.fill_between(x, mean - std, mean + std, color=ALG_COLORS[method], alpha=0.13)
        ax.set_ylabel(metric)
    axes[-1].set_xlabel("Generation")
    axes[0].legend(frameon=True, edgecolor=PALETTE["light_gray"], ncol=2, loc="best")
    paths = save_all(fig, "fig_5_3_hv_igd_combined_bilingual", main_text=False)
    add_record("5.3-COMBINED", "fig_5_3_hv_igd_combined_bilingual", "不同算法HV与IGD收敛曲线组合版", "exp5_hv_igd_summary.csv", "appendix", paths, "组合版便于附录展示，不建议替代正文两张独立图。")


def final_ablation() -> pd.DataFrame:
    df = pd.read_csv(require_file(ROOT / "outputs/tables/exp6_ablation_summary.csv"))
    df = df[df["generation"] == df["generation"].max()].copy()
    df["variant"] = df["variant"].replace({"w/o Adaptive Gin": "w/o Adaptive Inner-GA"})
    order = ["SA-BLEA", "w/o Surrogate", "w/o Adaptive Inner-GA", "w/o Robust QoS", "w/o BELHS"]
    return df.set_index("variant").loc[order].reset_index()


def plot_ablation_core() -> None:
    df = final_ablation()
    labels = ["SA-BLEA", "w/o\nSurrogate", "w/o Adaptive\nInner-GA", "w/o Robust\nQoS", "w/o\nBELHS"]
    x = np.arange(len(df))
    colors = [ABLATION_COLORS[v] for v in df["variant"]]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6))
    specs = [
        ("HV_mean", "HV_std", "HV (higher is better)", "{:.3f}"),
        ("IGD_mean", "IGD_std", "IGD (lower is better)", "{:.3f}"),
        ("CVR_mean", "CVR_std", "CVR (lower is better)", "{:.3f}"),
    ]
    for ax, (mean_col, std_col, ylabel, fmt) in zip(axes, specs):
        style_axis(ax)
        vals = df[mean_col].to_numpy(float)
        std = df[std_col].to_numpy(float)
        bars = ax.bar(x, vals, yerr=std, capsize=3.5, color=colors, edgecolor="#333333", linewidth=0.55, ecolor="#555555")
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=24, ha="right")
        ax.set_ylim(0, max(vals + std) * 1.23)
        annotate_bars(ax, bars, vals, fmt)
    paths = save_all(fig, "fig_5_4_ablation_hv_igd_cvr_word")
    add_record("5.4-CORE", "fig_5_4_ablation_hv_igd_cvr_word", "SA-BLEA消融实验核心指标对比", "exp6_ablation_summary.csv", "yes", paths, "从HV、IGD与CVR三个维度解释各模块贡献。", "CVR受代表性方案保守程度影响，不作为唯一判据。")


def plot_ablation_runtime() -> None:
    df = final_ablation()
    labels = ["SA-BLEA", "w/o\nSurrogate", "w/o Adaptive\nInner-GA", "w/o Robust\nQoS", "w/o\nBELHS"]
    x = np.arange(len(df))
    fig, axes = plt.subplots(2, 1, figsize=(8.2, 6.8), sharex=True, gridspec_kw={"height_ratios": [1.0, 1.25]})
    for ax in axes:
        style_axis(ax)
    bars = axes[0].bar(x, df["online_runtime_s_mean"], yerr=df["online_runtime_s_std"], color=PALETTE["blue"], capsize=3.5, edgecolor="#333333", linewidth=0.55)
    axes[0].set_ylabel("Online runtime (s)")
    axes[0].set_ylim(0, max(df["online_runtime_s_mean"] + df["online_runtime_s_std"]) * 1.25)
    annotate_bars(axes[0], bars, df["online_runtime_s_mean"], "{:.2f}")
    width = 0.34
    physical = df["physical_evaluations_mean"].to_numpy(float)
    surrogate = df["dnn_evaluations_mean"].to_numpy(float)
    b1 = axes[1].bar(x - width / 2, np.maximum(physical, 1), width, label="Physical evaluations", color=PALETTE["orange"], edgecolor="#333333", linewidth=0.55)
    b2 = axes[1].bar(x + width / 2, np.maximum(surrogate, 1), width, label="Surrogate evaluations", color=PALETTE["green"], edgecolor="#333333", linewidth=0.55)
    axes[1].set_yscale("log")
    axes[1].set_ylim(0.75, max(physical.max(), surrogate.max()) * 22)
    axes[1].set_ylabel("Evaluation count")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    annotate_bars(axes[1], b1, physical, "{:.0f}", log=True)
    annotate_bars(axes[1], b2, surrogate, "{:.0f}", log=True)
    axes[1].legend(frameon=True, edgecolor=PALETTE["light_gray"], loc="upper right")
    paths = save_all(fig, "fig_5_4_ablation_online_eval_word")
    add_record("5.4-RUNTIME", "fig_5_4_ablation_online_eval_word", "SA-BLEA各消融版本的在线运行时间与模型评价次数", "exp6_ablation_summary.csv", "yes", paths, "说明代理评价机制对在线调用结构的影响。", "w/o Robust QoS的评价路径可能不同，应在正文说明而非写入图内。")


def plot_ablation_directional_scores() -> None:
    df = final_ablation()
    metrics = [
        ("HV_mean", "HV score", True),
        ("IGD_mean", "IGD score", False),
        ("CVR_mean", "CVR score", False),
        ("online_runtime_s_mean", "Runtime score", False),
    ]
    score_rows = []
    for _, row in df.iterrows():
        values = {"variant": row["variant"]}
        for col, label, higher_better in metrics:
            arr = df[col].to_numpy(float)
            denom = max(arr.max() - arr.min(), 1e-12)
            if higher_better:
                score = (row[col] - arr.min()) / denom
            else:
                score = (arr.max() - row[col]) / denom
            values[label] = score
        score_rows.append(values)
    scores = pd.DataFrame(score_rows)
    labels = ["SA-BLEA", "w/o\nSurrogate", "w/o Adaptive\nInner-GA", "w/o Robust\nQoS", "w/o\nBELHS"]
    x = np.arange(len(scores))
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    style_axis(ax, "both")
    for label, marker, color in [
        ("HV score", "o", PALETTE["blue"]),
        ("IGD score", "s", PALETTE["orange"]),
        ("CVR score", "^", PALETTE["green"]),
        ("Runtime score", "D", PALETTE["purple"]),
    ]:
        ax.plot(x, scores[label], label=label, marker=marker, linewidth=2.0, color=color)
    ax.set_ylabel("Normalized directional score")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(-0.05, 1.05)
    ax.legend(frameon=True, edgecolor=PALETTE["light_gray"], loc="best", ncol=2)
    paths = save_all(fig, "fig_5_4_ablation_directional_scores_bilingual", main_text=False)
    add_record("5.4-DIRECTIONAL", "fig_5_4_ablation_directional_scores_bilingual", "SA-BLEA消融实验方向性得分对比", "exp6_ablation_summary.csv", "appendix", paths, "仅作为内部分析或附录候选，归一化方向性得分不替代原始HV、IGD、CVR和时间指标。")


def plot_cvr() -> None:
    df = pd.read_csv(require_file(TABLE_FINAL / "table_exp7_det_vs_sablea_tradeoff.csv"))
    df = df[df["method"].isin(["Det-NSGA-II", "SA-BLEA"])].copy()
    df["method"] = pd.Categorical(df["method"], ["Det-NSGA-II", "SA-BLEA"], ordered=True)
    df = df.sort_values("method")
    x = np.arange(len(df))
    width = 0.34
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    style_axis(ax)
    b1 = ax.bar(x - width / 2, df["random_CVR"], width, label="Random disturbance", color=PALETTE["blue"], edgecolor="#333333", linewidth=0.55)
    b2 = ax.bar(x + width / 2, df["boundary_CVR"], width, label="Boundary disturbance", color=PALETTE["orange"], edgecolor="#333333", linewidth=0.55)
    ax.set_ylabel("QoS violation rate (CVR)")
    ax.set_xticks(x)
    ax.set_xticklabels(df["method"])
    ax.set_ylim(0, 1.08)
    annotate_bars(ax, b1, df["random_CVR"], "{:.3f}")
    annotate_bars(ax, b2, df["boundary_CVR"], "{:.3f}")
    ax.legend(frameon=True, edgecolor=PALETTE["light_gray"], loc="upper right")
    paths = save_all(fig, "fig_5_5_posthoc_cvr_bilingual")
    add_record("5.5-CVR", "fig_5_5_posthoc_cvr_bilingual", "确定性优化与鲁棒优化的事后QoS违约率对比", "table_exp7_det_vs_sablea_tradeoff.csv", "yes", paths, "CVR越低表示事后QoS违约风险越小。")


def boundary_df() -> pd.DataFrame:
    df = pd.read_csv(require_file(TABLE_FINAL / "table_exp10_boundary_multiseed.csv"))
    rows = []
    for _, r in df.iterrows():
        e, es = parse_mean_std(r["avg_error_mean+/-std"])
        t, ts = parse_mean_std(r["online_search_s_mean+/-std"])
        rows.append({"method": r["method"], "E": e, "E_std": es, "T": t, "T_std": ts})
    return pd.DataFrame(rows)


def plot_boundary_etc_netp() -> None:
    df = boundary_df()
    e_norm = (df["E"] - df["E"].min()) / max(df["E"].max() - df["E"].min(), 1e-12)
    t_norm = (df["T"] - df["T"].min()) / max(df["T"].max() - df["T"].min(), 1e-12)
    df["ETC"] = 0.6 * e_norm + 0.4 * t_norm
    ref = df[df["method"] == "Inner-GA-Physical"].iloc[0]
    df["NETP"] = (df["E"] / max(ref["E"], 1e-12)) * (df["T"] / max(ref["T"], 1e-12))
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2))
    for ax in axes:
        style_axis(ax)
    x = np.arange(len(df))
    bars = axes[0].bar(x, df["ETC"], color=[BOUNDARY_COLORS[m] for m in df["method"]], edgecolor="#333333", linewidth=0.55)
    axes[0].set_ylabel("ETC (lower is better)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(df["method"], rotation=22, ha="right")
    axes[0].set_ylim(0, max(df["ETC"]) * 1.24)
    annotate_bars(axes[0], bars, df["ETC"], "{:.3f}")
    netp = df[df["method"] != "Dense-MC"].copy()
    x2 = np.arange(len(netp))
    bars = axes[1].bar(x2, netp["NETP"], color=[BOUNDARY_COLORS[m] for m in netp["method"]], edgecolor="#333333", linewidth=0.55)
    axes[1].axhline(1.0, color="#555555", linestyle="--", linewidth=1.0, label="Inner-GA-Physical reference")
    axes[1].set_ylabel("NETP (lower is better)")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(netp["method"], rotation=22, ha="right")
    axes[1].legend(frameon=True, edgecolor=PALETTE["light_gray"], loc="upper right")
    axes[1].set_ylim(0, max(netp["NETP"]) * 1.24)
    annotate_bars(axes[1], bars, netp["NETP"], "{:.3f}")
    paths = save_all(fig, "fig_5_6_boundary_etc_netp_bilingual")
    add_record("5.6-ETC-NETP", "fig_5_6_boundary_etc_netp_bilingual", "区间边界搜索方法的ETC与NETP对比", "table_exp10_boundary_multiseed.csv", "yes", paths, "Dense-MC仅作为高采样近似参考，NETP以Inner-GA-Physical为参照。")


def plot_boundary_pareto() -> None:
    df = boundary_df()
    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    style_axis(ax, "both")
    notes = {
        "Dense-MC": "High-sampling approximate reference",
        "LHS-Boundary": "Low-cost sampling",
        "Inner-GA-Physical": "Physical-model search",
        "Inner-GA-DNN": "Surrogate-assisted search",
    }
    offsets = {
        "Dense-MC": (0.018, 0.012),
        "LHS-Boundary": (0.018, 0.010),
        "Inner-GA-Physical": (-0.20, 0.014),
        "Inner-GA-DNN": (0.018, -0.030),
    }
    for _, r in df.iterrows():
        method = r["method"]
        ax.errorbar(r["T"], r["E"], xerr=r["T_std"], yerr=r["E_std"], fmt="o", color=BOUNDARY_COLORS[method], ecolor="#555555", capsize=3.5, markersize=7.5, markeredgecolor="#222222", markeredgewidth=0.5)
        dx, dy = offsets[method]
        ax.annotate(f"{method}\n{notes[method]}", (r["T"], r["E"]), xytext=(r["T"] + dx, r["E"] + dy), fontsize=8.4, ha="left" if dx > 0 else "right", va="center", arrowprops=dict(arrowstyle="-", color="#777777", lw=0.6))
    ax.set_xlabel("Online search time (s)")
    ax.set_ylabel("Average relative boundary error")
    ax.set_xlim(0, max(df["T"] + df["T_std"]) * 1.20)
    ax.set_ylim(0, max(df["E"] + df["E_std"]) * 1.25)
    paths = save_all(fig, "fig_5_6_boundary_error_time_pareto_bilingual")
    add_record("5.6-PARETO", "fig_5_6_boundary_error_time_pareto_bilingual", "区间边界搜索方法的误差—时间折中", "table_exp10_boundary_multiseed.csv", "yes", paths, "强调Inner-GA-DNN相对Inner-GA-Physical的误差—时间折中改善，同时保留LHS-Boundary的低成本优势。")


def plot_representative() -> None:
    pareto = pd.read_csv(require_file(ROOT / "outputs/tables/exp5_nsga2_mec_pareto.csv"))
    reps = pd.read_csv(require_file(ROOT / "outputs/tables/exp11_representative_solutions.csv"))
    fig, ax = plt.subplots(figsize=(6.3, 4.4))
    style_axis(ax, "both")
    ax.scatter(pareto["total_delay_s"], pareto["total_energy_j"], facecolors="none", edgecolors=PALETTE["light_gray"], s=46, label="Pareto solutions")
    markers = {"best-delay": "o", "best-energy": "s", "balanced": "^"}
    for _, r in reps.iterrows():
        label = SOLUTION_NAME[r["solution_type"]]
        ax.scatter(r["total_delay_s"], r["total_energy_j"], color=SOLUTION_COLORS[label], marker=markers[r["solution_type"]], s=90, edgecolor="#222222", linewidth=0.55, label=label, zorder=3)
    ax.set_xlabel("Total delay (s)")
    ax.set_ylabel("Total energy (J)")
    ax.legend(frameon=True, edgecolor=PALETTE["light_gray"], loc="best")
    paths = save_all(fig, "fig_5_7_representative_pareto_bilingual")
    add_record("5.7-PARETO", "fig_5_7_representative_pareto_bilingual", "代表性非支配解的时延—能耗分布", "exp5_nsga2_mec_pareto.csv; exp11_representative_solutions.csv", "yes", paths, "展示三类工程折中方案在Pareto解集中的位置。")

    table = pd.read_csv(require_file(TABLE_FINAL / "table_exp11_representative_solutions.csv"))
    delay = table["delay"].to_numpy(float)
    energy = table["energy"].to_numpy(float)
    local = table["local_ratio"].to_numpy(float)
    edge = table["edge_ratio"].to_numpy(float)
    delay_score = (delay.max() - delay) / max(delay.max() - delay.min(), 1e-12)
    energy_score = (energy.max() - energy) / max(energy.max() - energy.min(), 1e-12)
    balance_score = 1 - np.abs(delay_score - energy_score)
    mat = np.vstack([delay_score, energy_score, local, edge]).T
    dims = ["Delay score", "Energy score", "Local ratio", "Edge ratio"]
    x = np.arange(len(dims))
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    style_axis(ax, "both")
    for i, row in table.iterrows():
        label = SOLUTION_NAME[row["solution_type"]]
        ax.plot(x, mat[i], marker="o", linewidth=2.0, color=SOLUTION_COLORS[label], label=label)
    ax.set_xticks(x)
    ax.set_xticklabels(dims)
    ax.set_ylabel("Normalized score or ratio")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(frameon=True, edgecolor=PALETTE["light_gray"], loc="best")
    paths = save_all(fig, "fig_5_7_representative_parallel_bilingual")
    add_record("5.7-PARALLEL", "fig_5_7_representative_parallel_bilingual", "三类代表性方案的多维指标对比", "table_exp11_representative_solutions.csv", "yes", paths, "归一化得分仅用于可视化比较，不改变原始评价结果。")

    detail = pd.read_csv(require_file(ROOT / "outputs/tables/exp11_solution_task_detail.csv"))
    order = ["best-delay", "best-energy", "balanced"]
    pivot = detail.pivot(index="solution_type", columns="task_id", values="assignment").loc[order]
    data = pivot.to_numpy(float)
    fig, ax = plt.subplots(figsize=(7.3, 2.9))
    cmap = matplotlib.colors.ListedColormap(["#D9EAF7", PALETTE["blue"]])
    im = ax.imshow(data, aspect="auto", cmap=cmap, vmin=0, vmax=1)
    ax.set_xlabel("Task ID")
    ax.set_ylabel("Representative solution")
    ax.set_xticks(np.arange(data.shape[1]))
    ax.set_xticklabels([f"T{int(c)}" for c in pivot.columns])
    ax.set_yticks(np.arange(len(order)))
    ax.set_yticklabels([SOLUTION_NAME[o].replace(" solution", "") for o in order])
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            text = "Local" if data[i, j] == 0 else "Edge"
            ax.text(j, i, text, ha="center", va="center", fontsize=8.0, color="#111111" if data[i, j] == 0 else "white")
    cbar = fig.colorbar(im, ax=ax, fraction=0.026, pad=0.02, ticks=[0, 1])
    cbar.ax.set_yticklabels(["Local", "Edge"])
    paths = save_all(fig, "fig_5_7_representative_heatmap_bilingual")
    add_record("5.7-HEATMAP", "fig_5_7_representative_heatmap_bilingual", "三类代表性方案的任务卸载结构", "exp11_solution_task_detail.csv", "yes", paths, "展示各任务在不同代表性方案中的本地/边缘执行结构。")

    radar_labels = ["Delay advantage", "Energy advantage", "Local ratio", "Edge ratio", "Balance score"]
    radar = np.vstack([delay_score, energy_score, local, edge, balance_score]).T
    angles = np.linspace(0, 2 * np.pi, len(radar_labels), endpoint=False)
    closed = np.concatenate([angles, [angles[0]]])
    fig = plt.figure(figsize=(6.2, 5.8))
    ax = fig.add_subplot(111, polar=True)
    for i, row in table.iterrows():
        label = SOLUTION_NAME[row["solution_type"]]
        vals = np.concatenate([radar[i], [radar[i][0]]])
        ax.plot(closed, vals, linewidth=2.0, color=SOLUTION_COLORS[label], label=label)
        ax.fill(closed, vals, color=SOLUTION_COLORS[label], alpha=0.10)
    ax.set_xticks(angles)
    ax.set_xticklabels(radar_labels)
    ax.set_ylim(0, 1)
    ax.legend(frameon=True, edgecolor=PALETTE["light_gray"], loc="upper right", bbox_to_anchor=(1.25, 1.1))
    paths = save_all(fig, "fig_5_7_representative_radar_bilingual", main_text=False)
    add_record("5.7-RADAR", "fig_5_7_representative_radar_bilingual", "三类代表性方案的综合指标雷达图", "table_exp11_representative_solutions.csv", "appendix", paths, "可作为附录或备用图，不建议替代正文平行坐标图。")


def resource_df() -> pd.DataFrame:
    df = pd.read_csv(require_file(TABLE_FINAL / "table_exp8_resource_scaling_summary.csv"))
    for col in ["total_delay", "total_energy", "qos_rate", "local_ratio", "edge_ratio", "cloud_ratio", "online_runtime_s"]:
        means, stds = zip(*df[f"{col}_mean_std"].map(parse_mean_std))
        df[f"{col}_mean"] = means
        df[f"{col}_std"] = stds
    return df


def plot_resource() -> None:
    df = resource_df()
    x = df["edge_resource_scale"].to_numpy(float)
    fig, axes = plt.subplots(2, 1, figsize=(6.4, 5.8), sharex=True)
    for ax in axes:
        style_axis(ax, "both")
    axes[0].errorbar(x, df["total_delay_mean"], yerr=df["total_delay_std"], color=PALETTE["blue"], marker="o", linewidth=2.0, capsize=3.5)
    axes[0].set_ylabel("Total delay (s)")
    axes[1].errorbar(x, df["total_energy_mean"], yerr=df["total_energy_std"], color=PALETTE["orange"], marker="s", linewidth=2.0, capsize=3.5)
    axes[1].set_ylabel("Total energy (J)")
    axes[1].set_xlabel("Edge resource scale")
    axes[1].set_xticks(x)
    paths = save_all(fig, "fig_5_8_resource_delay_energy_bilingual")
    add_record("5.8-DELAY-ENERGY", "fig_5_8_resource_delay_energy_bilingual", "边缘资源缩放下的系统总时延与系统总能耗", "table_exp8_resource_scaling_summary.csv", "yes", paths, "说明资源增强对时延和能耗的总体影响。")

    for col, ylabel, color, marker, basename, title in [
        ("total_delay", "Total delay (s)", PALETTE["blue"], "o", "fig_5_8_resource_delay_bilingual", "边缘资源缩放下的系统总时延"),
        ("total_energy", "Total energy (J)", PALETTE["orange"], "s", "fig_5_8_resource_energy_bilingual", "边缘资源缩放下的系统总能耗"),
    ]:
        fig, ax = plt.subplots(figsize=(6.0, 3.8))
        style_axis(ax, "both")
        ax.errorbar(x, df[f"{col}_mean"], yerr=df[f"{col}_std"], color=color, marker=marker, linewidth=2.0, capsize=3.5)
        ax.set_xlabel("Edge resource scale")
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        paths = save_all(fig, basename, main_text=False)
        add_record(f"5.8-{col}", basename, title, "table_exp8_resource_scaling_summary.csv", "appendix", paths, "独立版本用于附录或后续排版。")

    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    style_axis(ax, "both")
    ax.errorbar(x, df["local_ratio_mean"], yerr=df["local_ratio_std"], color=PALETTE["blue"], marker="o", linewidth=2.0, capsize=3.5, label="Local ratio")
    ax.errorbar(x, df["edge_ratio_mean"], yerr=df["edge_ratio_std"], color=PALETTE["orange"], marker="s", linewidth=2.0, capsize=3.5, label="Edge ratio")
    ax.set_xlabel("Edge resource scale")
    ax.set_ylabel("Ratio")
    ax.set_xticks(x)
    ax.set_ylim(0, 1.0)
    ax.legend(frameon=True, edgecolor=PALETTE["light_gray"], loc="best")
    paths = save_all(fig, "fig_5_8_resource_offloading_ratio_bilingual")
    add_record("5.8-OFFLOAD", "fig_5_8_resource_offloading_ratio_bilingual", "边缘资源缩放下的本地执行比例与边缘卸载比例", "table_exp8_resource_scaling_summary.csv", "yes", paths, "当前实验为local/edge二元卸载，cloud_ratio仅作为兼容字段保留。")

    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    style_axis(ax, "both")
    ax.errorbar(x, df["qos_rate_mean"], yerr=df["qos_rate_std"], color=PALETTE["green"], marker="o", linewidth=2.0, capsize=3.5)
    ax.set_xlabel("Edge resource scale")
    ax.set_ylabel("QoS satisfaction rate")
    ax.set_xticks(x)
    ax.set_ylim(0.90, 1.00)
    paths = save_all(fig, "fig_5_8_resource_qos_rate_bilingual")
    add_record("5.8-QOS", "fig_5_8_resource_qos_rate_bilingual", "边缘资源缩放下的QoS满足率", "table_exp8_resource_scaling_summary.csv", "yes", paths, "纵轴采用0.90到1.00的局部范围，以呈现高QoS满足率区间内的变化。", "需在QA报告中说明局部纵轴范围。")


def write_mapping() -> None:
    with (OUT / "figure_mapping_final.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(FigureRecord.__dataclass_fields__.keys()))
        writer.writeheader()
        for record in RECORDS:
            writer.writerow(record.__dict__)


def write_style_config() -> None:
    config = {
        "language_policy": "Chinese thesis text with concise English technical labels inside figures",
        "font_english": EN_FONT,
        "font_chinese": CN_FONT,
        "dpi_png": 600,
        "output_formats": ["png", "pdf", "svg"],
        "palette": PALETTE,
        "mainline": {
            "algorithm": "SA-BLEA",
            "surrogate": "Base-DNN",
            "resource_scaling": "edge_resource_scale = [0.4, 0.6, 0.8, 1.0, 1.2]",
            "excluded": ["T08", "Safe-T01..Safe-T06", "Exp-12.3", "Exp-13", "Exp-14"],
        },
    }
    (OUT / "figure_style_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")


def write_label_map() -> None:
    rows = [
        ("all", "algorithm", "SA-BLEA", "SA-BLEA", "SA-BLEA", "yes", "本文方法名称保留英文缩写。"),
        ("5.2", "axis", "Cumulative probability", "累计概率", "Cumulative probability", "no", "图内保留英文技术标签。"),
        ("5.4", "legend", "Surrogate evaluations", "代理模型评价次数", "Surrogate evaluations", "no", "避免DNN与代理评价混用。"),
        ("5.5", "axis", "QoS violation rate (CVR)", "QoS违约率", "QoS violation rate (CVR)", "yes", "CVR越低越好。"),
        ("5.6", "method", "Dense-MC", "高采样近似参考", "Dense-MC", "yes", "不得称为true boundary。"),
        ("5.7", "solution", "Minimum-delay solution", "最小时延方案", "Minimum-delay solution", "no", "统一替代best-delay。"),
        ("5.7", "solution", "Minimum-energy solution", "最低能耗方案", "Minimum-energy solution", "no", "统一替代best-energy。"),
        ("5.7", "solution", "Balanced solution", "折中方案", "Balanced solution", "no", "统一代表性方案命名。"),
        ("5.8", "axis", "Edge resource scale", "边缘资源缩放系数", "Edge resource scale", "no", "不切换server_num实验。"),
    ]
    with (OUT / "label_translation_map.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["figure_id", "element_type", "current_figure_label", "chinese_caption_term", "future_english_label", "keep_as_acronym", "note"])
        writer.writerows(rows)


def qa_outputs() -> None:
    forbidden = ["T08", "Safe-T01", "Safe-T02", "Safe-T03", "Safe-T04", "Safe-T05", "Safe-T06", "NSGA-II-GA-BP", "A1-A5", "C/W/C-W", "SA-BLEA-Lite", "preview", "fixed", "smoke", "probe", "Exp-"]
    for record in RECORDS:
        png = OUT / record.png
        pdf = OUT / record.pdf
        svg = OUT / record.svg
        im = Image.open(png)
        std = ImageStat.Stat(im.convert("L")).stddev[0]
        bad = []
        if im.width < 1200 or im.height < 700:
            bad.append("尺寸偏小")
        if std < 1:
            bad.append("疑似空白")
        if not pdf.read_bytes().startswith(b"%PDF"):
            bad.append("PDF结构异常")
        svg_text = svg.read_text(encoding="utf-8", errors="ignore")
        if "<svg" not in svg_text[:300]:
            bad.append("SVG结构异常")
        hits = [token for token in forbidden if token in svg_text or token in png.name or token in pdf.name or token in svg.name]
        if hits:
            bad.append("图内或文件名禁用词:" + "|".join(hits))
        QA_ROWS.append(
            {
                "figure_id": record.figure_id,
                "source_csv": record.source_csv,
                "source_script": "06_scripts/beautify_sablea_ch5_figures.py",
                "output_png": record.png,
                "output_pdf": record.pdf,
                "output_svg": record.svg,
                "figure_size": f"{im.width} x {im.height}",
                "dpi": "600",
                "word_width_test": "按15.5 cm宽度导入时应可读；需Word中最终人工复核",
                "language_style": "图内优先使用英文技术标签，Word图题建议使用中文",
                "qa_status": "pass" if not bad else "review",
                "qa_notes": "结构检查通过" if not bad else "; ".join(bad),
            }
        )
    with (OUT / "visual_qa_report.md").open("w", encoding="utf-8") as f:
        f.write("# 视觉质量检查报告\n\n")
        f.write(f"- 英文字体：`{EN_FONT}`\n")
        f.write(f"- 中文备用字体：`{CN_FONT}`\n")
        f.write("- QA方式：文件存在性、PNG非空白、尺寸检查、PDF/SVG结构检查、图内禁用词扫描。\n")
        f.write("- 说明：15.5 cm Word宽度为版式适配目标，最终仍建议在Word中人工查看一次。\n\n")
        for row in QA_ROWS:
            f.write(f"## {row['figure_id']}\n")
            for key, value in row.items():
                if key != "figure_id":
                    f.write(f"- {key}: `{value}`\n")
            f.write("\n")
    with (OUT / "07_logs" / "visual_qa_rows.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(QA_ROWS[0].keys()))
        writer.writeheader()
        writer.writerows(QA_ROWS)


def write_reports() -> None:
    main = [r for r in RECORDS if r.include_in_main_text == "yes"]
    appendix = [r for r in RECORDS if r.include_in_main_text != "yes"]
    report = [
        "# SA-BLEA第五章图片美化、语言规范化与Word适配终审报告",
        "",
        f"输出目录：`{OUT.as_posix()}`",
        "",
        "## 执行边界",
        "",
        "- 未运行formal、preview、smoke或probe实验。",
        "- 未修改任何实验数据。",
        "- 未覆盖旧outputs；所有新增结果写入outputs/08_misc分类目录。",
        "- 未重新训练Base-DNN。",
        "- 未接入T08或Safe-T01至Safe-T06配置。",
        "- 未引入NSGA-II-GA-BP、10算法formal、C/W/C-W、A1-A5 BP消融等旧方向。",
        "- 未删除不利数据点，未调整误差棒，未修改数值以突出SA-BLEA。",
        "",
        "## 统计",
        "",
        f"- 重绘图片总数：{len(RECORDS)}",
        f"- 正文主图：{len(main)}",
        f"- 附录或备用图：{len(appendix)}",
        f"- PNG/PDF/SVG导出数量：{len(RECORDS)} / {len(RECORDS)} / {len(RECORDS)}",
        f"- 英文字体：`{EN_FONT}`",
        f"- 中文备用字体：`{CN_FONT}`",
        "",
        "## 正文主图",
        "",
    ]
    report += [f"- `{r.filename}`：{r.title_cn}" for r in main]
    report += ["", "## 附录或备用图", ""]
    report += [f"- `{r.filename}`：{r.title_cn}" for r in appendix]
    report += [
        "",
        "## 语言规范化结论",
        "",
        "- 图内保留SA-BLEA、HV、IGD、CVR、ETC、NETP、QoS、Pareto等技术英文标签。",
        "- 代表性方案统一为Minimum-delay solution、Minimum-energy solution和Balanced solution。",
        "- 消融版本统一为SA-BLEA、w/o Surrogate、w/o Adaptive Inner-GA、w/o Robust QoS和w/o BELHS。",
        "- CVR统一表示QoS violation rate，且越低越好；QoS satisfaction rate越高越好。",
        "- Dense-MC仅表述为high-sampling approximate reference，不作为绝对真值。",
        "",
        "## Word适配结论",
        "",
        "- 图内不放总标题，正式中文图题建议由Word题注放在图片下方。",
        "- 正文主图按约15.0至15.5 cm宽度设计，导出为600 dpi PNG。",
        "- PDF/SVG同步输出，便于后续英文论文和矢量排版。",
    ]
    (OUT / "beautification_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")

    captions = ["# 第五章图题与正文解释建议\n"]
    for record in RECORDS:
        captions += [
            f"## {record.figure_id}",
            f"- 建议图题：{record.caption_suggestion}",
            f"- 建议插入位置：{record.figure_id.split('-')[0]}节",
            f"- 正文或附录：{record.target_usage}",
            f"- 主要解释点：{record.text_interpretation_keypoint}",
            f"- 风险提醒：{record.risk_note}",
            "- Word建议宽度：约15.0--15.5 cm，插入后检查图例和刻度是否清晰。",
            "",
        ]
    (OUT / "figure_caption_suggestions_cn.md").write_text("\n".join(captions), encoding="utf-8")

    risks = [
        "# 风险与注意事项",
        "",
        "- 本目录是正式主线图表后处理包，不是formal重跑结果。",
        "- 5.8继续使用edge_resource_scale=0.4、0.6、0.8、1.0、1.2，不切换server_num实验。",
        "- 5.4中CVR受代表性方案选择和解集保守程度影响，正文解释应结合HV、IGD和在线时间。",
        "- 5.6中LHS-Boundary在当前小规模实验中具有较高性价比；Inner-GA-DNN的主要结论是相对Inner-GA-Physical改善误差与在线时间。",
        "- 图像插入Word后仍建议人工检查15.5 cm宽度下的可读性。",
    ]
    (OUT / "risk_and_notes.md").write_text("\n".join(risks) + "\n", encoding="utf-8")

    readme = [
        "# Base-DNN主线下的SA-BLEA第五章正式候选图终审包",
        "",
        "本目录仅包含第五章正式候选图的重绘、美化、语言规范化和Word适配检查结果。",
        "",
        "## 目录说明",
        "",
        "- `01_main_figures_png/`：正文主图PNG。",
        "- `02_main_figures_pdf/`：正文主图PDF。",
        "- `03_main_figures_svg/`：正文主图SVG。",
        "- `04_appendix_candidates/`：附录或备用图。",
        "- `05_source_tables/`：本轮使用的数据源副本。",
        "- `06_scripts/`：可复用绘图脚本。",
        "- `07_logs/`：QA明细日志。",
        "",
        "## 使用边界",
        "",
        "本包不包含T08、Safe配置、Exp-12.3、Exp-13、Exp-14或旧方向图表；不应被理解为formal实验重跑结果。",
    ]
    (OUT / "README.md").write_text("\n".join(readme) + "\n", encoding="utf-8")


def write_script_copies() -> None:
    shutil.copy2(ROOT / "scripts" / "beautify_sablea_ch5_figures.py", SCRIPT_DIR / "beautify_sablea_ch5_figures.py")
    shutil.copy2(ROOT / "scripts" / "plot_style_sablea_ch5.py", SCRIPT_DIR / "plot_style_sablea_ch5.py")


def main() -> None:
    ensure_new_output_dir()
    setup_style()
    copy_sources()
    plot_surrogate_cdf()
    plot_surrogate_percentiles()
    plot_hv_igd()
    plot_ablation_core()
    plot_ablation_runtime()
    plot_ablation_directional_scores()
    plot_cvr()
    plot_boundary_etc_netp()
    plot_boundary_pareto()
    plot_representative()
    plot_resource()
    write_mapping()
    write_style_config()
    write_label_map()
    qa_outputs()
    write_reports()
    write_script_copies()
    print(OUT)


if __name__ == "__main__":
    main()
