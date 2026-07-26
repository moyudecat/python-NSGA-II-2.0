from __future__ import annotations

import csv
import json
import re
import shutil
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageStat


ROOT = Path.cwd()
TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
OUT = ROOT / "outputs" / "08_misc" / f"belhs_interpretability_{TIMESTAMP}"
FIG_DIR = OUT / "figures"
TABLE_DIR = OUT / "source_tables"
LOG_DIR = OUT / "logs"

RAW = ROOT / "outputs" / "tables" / "exp6_ablation_raw.csv"
SUMMARY = ROOT / "outputs" / "tables" / "exp6_ablation_summary.csv"
PAPER_SUMMARY = ROOT / "outputs" / "tables" / "table_exp6_ablation_summary.csv"
SCRIPT = ROOT / "experiments" / "exp6_ablation_study.py"

PALETTE = {
    "SA-BLEA": "#4C78A8",
    "w/o Surrogate": "#F58518",
    "w/o Adaptive Inner-GA": "#54A24B",
    "w/o Robust QoS": "#E45756",
    "w/o BELHS": "#B279A2",
}
ORDER = ["SA-BLEA", "w/o Surrogate", "w/o Adaptive Inner-GA", "w/o Robust QoS", "w/o BELHS"]


def ensure_dirs() -> None:
    if OUT.exists():
        raise FileExistsError(f"Output exists: {OUT}")
    for path in [FIG_DIR, TABLE_DIR, LOG_DIR]:
        path.mkdir(parents=True, exist_ok=False)


def normalize_variant(series: pd.Series) -> pd.Series:
    return series.replace({"w/o Adaptive Gin": "w/o Adaptive Inner-GA"})


def style_axis(ax, both: bool = False) -> None:
    ax.set_facecolor("white")
    ax.grid(True, axis="both" if both else "y", color="#D9D9D9", linewidth=0.6, alpha=0.35)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_color("#333333")
        spine.set_linewidth(0.8)


def save_all(fig, basename: str) -> dict[str, Path]:
    paths = {
        "png": FIG_DIR / f"{basename}.png",
        "pdf": FIG_DIR / f"{basename}.pdf",
        "svg": FIG_DIR / f"{basename}.svg",
    }
    fig.tight_layout()
    fig.savefig(paths["png"], dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(paths["pdf"], bbox_inches="tight", facecolor="white")
    fig.savefig(paths["svg"], bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return paths


def final_summary() -> pd.DataFrame:
    df = pd.read_csv(SUMMARY)
    df["variant"] = normalize_variant(df["variant"])
    final_gen = int(df["generation"].max())
    out = df[df["generation"] == final_gen].copy()
    return out.set_index("variant").loc[ORDER].reset_index()


def plot_tradeoff() -> dict[str, Path]:
    df = final_summary()
    runtime = df["online_runtime_s_mean"].to_numpy(float)
    sizes = 150 + 720 * (runtime - runtime.min()) / max(runtime.max() - runtime.min(), 1e-12)
    fig, ax = plt.subplots(figsize=(7.7, 5.35))
    style_axis(ax, both=True)
    for i, row in df.iterrows():
        variant = row["variant"]
        ax.scatter(
            row["IGD_mean"],
            row["HV_mean"],
            s=sizes[i],
            color=PALETTE[variant],
            edgecolor="#222222",
            linewidth=0.6,
            alpha=0.88,
            label=variant,
        )
        if variant in ["SA-BLEA", "w/o BELHS"]:
            offset = (0.002, -0.014) if variant == "w/o BELHS" else (0.002, 0.010)
            ax.annotate(variant, (row["IGD_mean"], row["HV_mean"]), xytext=(row["IGD_mean"] + offset[0], row["HV_mean"] + offset[1]), fontsize=9.5)
    ax.annotate(
        "Better convergence and coverage",
        xy=(df["IGD_mean"].min(), df["HV_mean"].max()),
        xytext=(df["IGD_mean"].median() + 0.012, df["HV_mean"].min() + 0.045),
        arrowprops=dict(arrowstyle="->", color="#333333", lw=1.0),
        fontsize=9.2,
    )
    ax.set_xlabel("IGD")
    ax.set_ylabel("HV")
    ax.set_xlim(max(0, df["IGD_mean"].min() - 0.01), df["IGD_mean"].max() + 0.018)
    ax.set_ylim(df["HV_mean"].min() - 0.035, df["HV_mean"].max() + 0.045)
    handles, labels = ax.get_legend_handles_labels()
    size_handles = [
        ax.scatter([], [], s=150, color="#C7C7C7", edgecolor="#222222", label="shorter online runtime"),
        ax.scatter([], [], s=780, color="#C7C7C7", edgecolor="#222222", label="longer online runtime"),
    ]
    leg1 = ax.legend(handles, labels, frameon=True, edgecolor="#C7C7C7", loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, fontsize=8.6)
    ax.add_artist(leg1)
    ax.legend(handles=size_handles, frameon=True, edgecolor="#C7C7C7", loc="upper right", fontsize=8.2, title="Point size", title_fontsize=8.6)
    return save_all(fig, "fig_5_4_ablation_hv_igd_runtime_tradeoff")


def plot_convergence() -> dict[str, Path]:
    df = pd.read_csv(SUMMARY)
    df["variant"] = normalize_variant(df["variant"])
    keep = ["SA-BLEA", "w/o BELHS"]
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 6.4), sharex=True)
    for ax in axes:
        style_axis(ax, both=True)
    for variant in keep:
        part = df[df["variant"] == variant].sort_values("generation")
        x = part["generation"].to_numpy()
        hv = part["HV_mean"].to_numpy(float)
        hv_std = part["HV_std"].to_numpy(float)
        igd = part["IGD_mean"].to_numpy(float)
        igd_std = part["IGD_std"].to_numpy(float)
        color = PALETTE[variant]
        axes[0].plot(x, hv, color=color, marker="o", markersize=4.0, linewidth=2.0, label=variant)
        axes[0].fill_between(x, hv - hv_std, hv + hv_std, color=color, alpha=0.15)
        axes[1].plot(x, igd, color=color, marker="o", markersize=4.0, linewidth=2.0, label=variant)
        axes[1].fill_between(x, igd - igd_std, igd + igd_std, color=color, alpha=0.15)
    axes[0].set_ylabel("HV")
    axes[1].set_ylabel("IGD")
    axes[1].set_xlabel("Generation")
    axes[0].legend(frameon=True, edgecolor="#C7C7C7", loc="best")
    return save_all(fig, "fig_5_4_belhs_hv_igd_convergence")


def audit_files() -> list[dict]:
    candidates = [
        RAW,
        SUMMARY,
        PAPER_SUMMARY,
        ROOT / "outputs/postprocess_sablea_ch5_base_dnn_20260720_190003/tables_final/table_exp6_ablation_summary.csv",
        SCRIPT,
    ]
    rows = []
    for path in candidates:
        row = {"file": str(path), "exists": path.exists(), "fields": ""}
        if path.exists() and path.suffix == ".csv":
            df = pd.read_csv(path)
            row["fields"] = ", ".join(df.columns)
            shutil.copy2(path, TABLE_DIR / path.name)
        elif path.exists() and path.suffix == ".py":
            row["fields"] = "source code"
            shutil.copy2(path, TABLE_DIR / path.name)
        rows.append(row)
    with (LOG_DIR / "data_files_scanned.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["file", "exists", "fields"])
        writer.writeheader()
        writer.writerows(rows)
    return rows


def write_data_audit(rows: list[dict]) -> None:
    raw_cols = list(pd.read_csv(RAW).columns) if RAW.exists() else []
    summary_cols = list(pd.read_csv(SUMMARY).columns) if SUMMARY.exists() else []
    text = SCRIPT.read_text(encoding="utf-8") if SCRIPT.exists() else ""
    has_front_runtime = "fronts_by_generation" in text and "reference_front" in text and "reference_point" in text
    report = [
        "# BELHS消融结果可解释性数据审计",
        "",
        "## 已检查文件",
        "",
    ]
    for row in rows:
        report.append(f"- `{row['file']}`：存在={row['exists']}；字段={row['fields']}")
    report += [
        "",
        "## 数据可用性判断",
        "",
        f"- SA-BLEA和w/o BELHS每个seed最终非支配解目标坐标：未发现落盘CSV。`exp6_ablation_study.py`运行时生成`fronts_by_generation`，但正式输出只保存汇总指标，未保存逐解坐标。",
        "- 两个目标的统一归一化规则：未发现独立配置文件；源码中HV/IGD使用共同`low`、`reference_point`完成归一化。",
        "- HV统一参考点：源码中由所有方法、所有seed、所有代际front共同计算`high + 0.15 * max(high-low, 1.0)`，但数值未落盘。",
        "- IGD统一参考前沿：源码中由所有方法、所有seed最终代front合并后取非支配点得到`reference_front`，但坐标未落盘。",
        f"- 每一代HV和IGD历史数据：存在，字段为 `{', '.join(summary_cols)}`。",
        f"- 各seed在线时间：存在，字段为 `{', '.join(raw_cols)}`。",
        "",
        "## 可绘图性结论",
        "",
        "- 真实Pareto解集图：不能绘制。原因是缺少逐解非支配解目标坐标；禁止由HV/IGD汇总值伪造Pareto点。",
        "- 距离参考前沿分布：不能绘制。原因是缺少逐解目标坐标和参考前沿坐标；禁止伪造距离样本。",
        "- HV—IGD—时间权衡图：可以绘制。数据来自最终代`exp6_ablation_summary.csv`。",
        "- SA-BLEA与w/o BELHS收敛曲线：可以绘制。数据来自`exp6_ablation_summary.csv`全部代际均值和标准差。",
        "",
        "## 口径一致性风险",
        "",
        f"- 源码是否包含统一参考前沿/参考点计算逻辑：{has_front_runtime}。",
        "- 由于参考前沿和参考点未落盘，当前只能基于源码确认计算口径，不能复核具体数值。",
        "- 未发现每个方法单独归一化的证据；源码逻辑显示为全方法统一口径。",
        "- 是否存在极端点放大w/o BELHS HV：无法仅凭汇总CSV判断，需要逐解坐标或重新后处理保存front后才能确认。",
    ]
    (OUT / "belhs_interpretability_data_audit.md").write_text("\n".join(report) + "\n", encoding="utf-8")


def write_hv_audit() -> None:
    script = SCRIPT.read_text(encoding="utf-8")
    checks = {
        "shared_low_high": "low = all_points.min(axis=0)" in script and "high = all_points.max(axis=0)" in script,
        "shared_reference_point": "reference_point = high + 0.15" in script,
        "shared_reference_front": "reference_front = final_array[non_dominated_indices" in script,
        "hv_igd_same_fronts": "approximate_hv(front, reference_point, low)" in script and "igd(front, reference_front, low, reference_point)" in script,
    }
    report = [
        "# HV参考点与IGD参考前沿口径审计",
        "",
        "## 源码核验结果",
        "",
        f"- 五个消融版本是否使用相同归一化范围：{'是，源码使用所有front共同计算low/high' if checks['shared_low_high'] else '未确认'}。",
        f"- 是否使用同一HV参考点：{'是，源码使用统一reference_point' if checks['shared_reference_point'] else '未确认'}。",
        f"- 参考点是否由全部方法共同确定：{'是，reference_point由all_points的high/low计算' if checks['shared_reference_point'] and checks['shared_low_high'] else '未确认'}。",
        "- 是否因某些极端点导致w/o BELHS的HV被放大：无法从当前落盘CSV直接判断；需要逐解坐标和参考点数值。",
        "- 是否存在每个方法单独归一化错误：未发现。源码显示为全方法共享归一化口径。",
        f"- HV和IGD是否使用同一批最终非支配解：{'是，均从all_fronts中取front计算；IGD参考前沿由final_points构造' if checks['hv_igd_same_fronts'] else '未确认'}。",
        "",
        "## 审计结论",
        "",
        "当前正式表的HV/IGD口径从源码看是统一的，但关键中间产物（reference_point、reference_front、final nondominated fronts）没有落盘，因此无法进行几何层面的二次复核。",
        "",
        "## 建议",
        "",
        "- 不建议直接修改旧正式表。",
        "- 如需解释w/o BELHS高HV的几何原因，建议后续仅做统一参考点下的只读复算并保存逐解front、reference_front和reference_point；在未确认前，不应声称其覆盖更宽但离前沿更远。",
    ]
    (OUT / "hv_reference_point_audit.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    (LOG_DIR / "hv_reference_checks.json").write_text(json.dumps(checks, ensure_ascii=False, indent=2), encoding="utf-8")


def write_text_suggestion() -> None:
    df = final_summary().set_index("variant")
    sablea = df.loc["SA-BLEA"]
    belhs = df.loc["w/o BELHS"]
    hv_delta = belhs["HV_mean"] - sablea["HV_mean"]
    igd_delta = belhs["IGD_mean"] - sablea["IGD_mean"]
    time_delta = belhs["online_runtime_s_mean"] - sablea["online_runtime_s_mean"]
    supported = hv_delta > 0 and igd_delta > 0 and time_delta > 0
    text = [
        "# 5.4 BELHS消融可解释性正文建议",
        "",
        "## 可直接使用的谨慎表述",
        "",
        "由于当前落盘数据不包含逐解非支配解坐标和统一参考前沿坐标，本文不应直接声称w/o BELHS在目标空间中形成了更宽覆盖范围。基于现有HV、IGD和在线运行时间结果，可以从指标权衡角度进行解释：",
        "",
        f"在最终代结果中，w/o BELHS的HV为{belhs['HV_mean']:.4f}，高于SA-BLEA的{sablea['HV_mean']:.4f}；但其IGD为{belhs['IGD_mean']:.4f}，高于SA-BLEA的{sablea['IGD_mean']:.4f}，说明其相对于近似参考前沿的接近性较弱。同时，w/o BELHS的在线运行时间为{belhs['online_runtime_s_mean']:.4f}s，高于SA-BLEA的{sablea['online_runtime_s_mean']:.4f}s。由此可见，去除BELHS后虽然可能在HV指标上获得更大的目标空间覆盖，但这种覆盖并未同步转化为更好的前沿接近性和在线效率。因此，BELHS模块的贡献应结合HV、IGD和在线运行时间综合判断，而不宜仅凭单一HV指标得出结论。",
        "",
        "## 不建议写入正文的表述",
        "",
        "- 不建议写“w/o BELHS覆盖更宽但整体更偏离参考前沿”，除非后续保存并绘制真实逐解front和距离分布。",
        "- 不建议写“BELHS使所有指标最优”，因为当前HV指标并非最高。",
        "- 不建议将Dense/参考前沿称为真实Pareto前沿。",
        "",
        "## 数据支持状态",
        "",
        f"- 当前数据是否支持HV更高但IGD和时间更差的解释：{'支持' if supported else '需要谨慎'}。",
        "- 当前数据是否支持几何覆盖范围解释：不支持，缺少逐解坐标。",
    ]
    (OUT / "belhs_interpretability_text_cn.md").write_text("\n".join(text) + "\n", encoding="utf-8")


def qa_figures(paths: list[dict[str, Path]]) -> None:
    rows = []
    for group in paths:
        for fmt, path in group.items():
            status = "pass"
            notes = "ok"
            if fmt == "png":
                im = Image.open(path)
                std = ImageStat.Stat(im.convert("L")).stddev[0]
                if std < 1 or im.width < 1200 or im.height < 700:
                    status = "review"
                    notes = f"size={im.size}, std={std:.3f}"
            elif fmt == "pdf":
                if not path.read_bytes().startswith(b"%PDF"):
                    status = "review"
                    notes = "bad pdf header"
            elif fmt == "svg":
                if "<svg" not in path.read_text(encoding="utf-8", errors="ignore")[:300]:
                    status = "review"
                    notes = "bad svg"
            rows.append({"file": str(path.relative_to(OUT)), "format": fmt, "status": status, "notes": notes})
    with (LOG_DIR / "figure_qa.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["file", "format", "status", "notes"])
        writer.writeheader()
        writer.writerows(rows)


def write_readme() -> None:
    text = [
        "# BELHS消融结果可解释性后处理包",
        "",
        "本目录只包含已有Exp-6消融结果的只读审计和后处理绘图。",
        "",
        "## 生成内容",
        "",
        "- `belhs_interpretability_data_audit.md`：数据可用性审计。",
        "- `hv_reference_point_audit.md`：HV参考点与IGD参考前沿口径审计。",
        "- `belhs_interpretability_text_cn.md`：正文解释建议。",
        "- `figures/fig_5_4_ablation_hv_igd_runtime_tradeoff.*`：HV—IGD—时间权衡图。",
        "- `figures/fig_5_4_belhs_hv_igd_convergence.*`：SA-BLEA与w/o BELHS收敛曲线。",
        "",
        "## 未生成内容",
        "",
        "- 未生成`fig_5_4_belhs_front_geometry.*`，因为当前正式输出未保存逐解非支配解目标坐标和参考前沿坐标。",
        "",
        "## 边界",
        "",
        "未运行新实验，未修改旧结果，未修改HV、IGD、CVR和运行时间数据。",
    ]
    (OUT / "README.md").write_text("\n".join(text) + "\n", encoding="utf-8")


def main() -> None:
    ensure_dirs()
    rows = audit_files()
    tradeoff_paths = plot_tradeoff()
    conv_paths = plot_convergence()
    write_data_audit(rows)
    write_hv_audit()
    write_text_suggestion()
    write_readme()
    qa_figures([tradeoff_paths, conv_paths])
    print(OUT)


if __name__ == "__main__":
    main()
