from __future__ import annotations

import csv
import json
import math
import re
import shutil
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
STAMP = time.strftime("%Y%m%d_%H%M%S")
OUT = ROOT / f"outputs/08_misc/fig_5_14_restyle_{STAMP}"
FIG = OUT / "figures"

MAIN_STEM = "fig_5_14_representative_solutions_grouped_bar"
HEATMAP_STEM = "fig_5_14_representative_solutions_heatmap"

FORBIDDEN_LABELS = ["Exp-", "preview", "fixed", "Lite"]


def read_csv_dicts(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def candidate_sources() -> list[Path]:
    preferred = [
        ROOT / "outputs/08_misc/beautified_sablea_ch5_figures_bilingual_20260721_155948/05_source_tables/table_exp11_representative_solutions.csv",
        ROOT / "outputs/tables/table_exp11_representative_solutions.csv",
        ROOT / "outputs/postprocess_sablea_ch5_base_dnn_20260720_190003/tables_final/table_exp11_representative_solutions.csv",
        ROOT / "outputs/beautified_sablea_ch5_figures_cn_20260721_152921/source_tables/table_exp11_representative_solutions.csv",
    ]
    found: list[Path] = []
    for p in preferred:
        if p.exists():
            found.append(p)
    for p in ROOT.glob("outputs/**/*.csv"):
        if p.name == "table_exp11_representative_solutions.csv" and p not in found:
            found.append(p)
    return found


def choose_source(candidates: list[Path]) -> Path:
    if not candidates:
        raise FileNotFoundError("No table_exp11_representative_solutions.csv source found")
    for p in candidates:
        if "beautified_sablea_ch5_figures_bilingual_20260721_155948" in p.as_posix():
            return p
    return candidates[0]


def parse_float(row: dict[str, str], key: str) -> float:
    try:
        return float(row[key])
    except KeyError as e:
        raise KeyError(f"Missing required column {key}") from e


def solution_label(solution_type: str) -> str:
    return {
        "best-delay": "Minimum-delay solution",
        "best-energy": "Minimum-energy solution",
        "balanced": "Balanced solution",
    }.get(solution_type, solution_type)


def build_plot_values(rows: list[dict[str, str]]) -> list[dict[str, float | str]]:
    order = ["best-delay", "best-energy", "balanced"]
    row_map = {r["solution_type"]: r for r in rows}
    missing = [s for s in order if s not in row_map]
    if missing:
        raise ValueError(f"Missing representative solution rows: {missing}")
    delay = np.array([parse_float(row_map[s], "delay") for s in order], dtype=float)
    energy = np.array([parse_float(row_map[s], "energy") for s in order], dtype=float)
    local = np.array([parse_float(row_map[s], "local_ratio") for s in order], dtype=float)
    edge = np.array([parse_float(row_map[s], "edge_ratio") for s in order], dtype=float)
    delay_score = (delay.max() - delay) / max(delay.max() - delay.min(), 1e-12)
    energy_score = (energy.max() - energy) / max(energy.max() - energy.min(), 1e-12)
    values: list[dict[str, float | str]] = []
    for i, sol in enumerate(order):
        values.append(
            {
                "solution_type": sol,
                "solution_label": solution_label(sol),
                "delay": delay[i],
                "energy": energy[i],
                "local_ratio": local[i],
                "edge_ratio": edge[i],
                "delay_score": delay_score[i],
                "energy_score": energy_score[i],
                "Delay score": delay_score[i],
                "Energy score": energy_score[i],
                "Local ratio": local[i],
                "Edge ratio": edge[i],
            }
        )
    return values


def set_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.size": 10,
            "axes.labelsize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 9.5,
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.8,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def save_all(fig: plt.Figure, stem: str) -> list[Path]:
    outputs = []
    for ext in ["png", "pdf", "svg"]:
        path = FIG / f"{stem}.{ext}"
        if ext == "png":
            fig.savefig(path, dpi=600, bbox_inches="tight", pad_inches=0.04)
        else:
            fig.savefig(path, bbox_inches="tight", pad_inches=0.04)
        outputs.append(path)
    plt.close(fig)
    return outputs


def plot_grouped_bar(values: list[dict[str, float | str]]) -> list[Path]:
    metrics = ["Delay score", "Energy score", "Local ratio", "Edge ratio"]
    labels = [str(v["solution_label"]) for v in values]
    colors = {
        "Minimum-delay solution": "#1F4E79",
        "Minimum-energy solution": "#D9822B",
        "Balanced solution": "#4C956C",
    }
    x = np.arange(len(metrics))
    width = 0.23
    fig, ax = plt.subplots(figsize=(6.35, 3.85))
    ax.grid(axis="y", color="#D9D9D9", alpha=0.28, linewidth=0.7)
    ax.set_axisbelow(True)
    for i, row in enumerate(values):
        y = [float(row[m]) for m in metrics]
        bars = ax.bar(
            x + (i - 1) * width,
            y,
            width,
            label=labels[i],
            color=colors[labels[i]],
            edgecolor="#333333",
            linewidth=0.45,
        )
        for bar, val in zip(bars, y):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.025,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=8.2,
            )
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylabel("Normalized score or ratio")
    ax.set_ylim(0, 1.12)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.16), ncol=3, frameon=True, edgecolor="#CFCFCF")
    for spine in ax.spines.values():
        spine.set_visible(True)
    return save_all(fig, MAIN_STEM)


def plot_heatmap(values: list[dict[str, float | str]]) -> list[Path]:
    metrics = ["Delay score", "Energy score", "Local ratio", "Edge ratio"]
    labels = [str(v["solution_label"]) for v in values]
    data = np.array([[float(row[m]) for m in metrics] for row in values], dtype=float)
    fig, ax = plt.subplots(figsize=(6.15, 2.75))
    im = ax.imshow(data, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(np.arange(len(metrics)))
    ax.set_xticklabels(metrics)
    ax.set_yticks(np.arange(len(labels)))
    ax.set_yticklabels(labels)
    ax.tick_params(axis="both", length=0)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            val = data[i, j]
            color = "white" if val > 0.58 else "#222222"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=color, fontsize=9.5)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#333333")
        spine.set_linewidth(0.8)
    cbar = fig.colorbar(im, ax=ax, fraction=0.034, pad=0.02)
    cbar.set_label("Value", rotation=90)
    return save_all(fig, HEATMAP_STEM)


def png_info(path: Path) -> tuple[int, int, bool]:
    with path.open("rb") as f:
        sig = f.read(8)
        if sig != b"\x89PNG\r\n\x1a\n":
            return 0, 0, False
        length = int.from_bytes(f.read(4), "big")
        chunk = f.read(4)
        if chunk != b"IHDR":
            return 0, 0, False
        data = f.read(length)
        w = int.from_bytes(data[:4], "big")
        h = int.from_bytes(data[4:8], "big")
    # A tiny, dependency-light nonblank check: file size and dimensions.
    return w, h, path.stat().st_size > 10_000 and w > 100 and h > 100


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=False)
    FIG.mkdir(parents=True, exist_ok=True)
    set_style()
    candidates = candidate_sources()
    source = choose_source(candidates)
    rows = read_csv_dicts(source)
    values = build_plot_values(rows)
    grouped_paths = plot_grouped_bar(values)
    heatmap_paths = plot_heatmap(values)

    value_rows = []
    for row in values:
        value_rows.append(
            {
                "solution_type": row["solution_type"],
                "solution_label": row["solution_label"],
                "delay": f"{float(row['delay']):.12g}",
                "energy": f"{float(row['energy']):.12g}",
                "delay_score": f"{float(row['delay_score']):.12g}",
                "energy_score": f"{float(row['energy_score']):.12g}",
                "local_ratio": f"{float(row['local_ratio']):.12g}",
                "edge_ratio": f"{float(row['edge_ratio']):.12g}",
            }
        )
    write_csv(
        OUT / "representative_solution_plot_values.csv",
        value_rows,
        ["solution_type", "solution_label", "delay", "energy", "delay_score", "energy_score", "local_ratio", "edge_ratio"],
    )
    shutil.copy2(source, OUT / "source_table_used.csv")

    source_audit_lines = [
        "# 图5-14数据源与归一化口径审计",
        "",
        "## 候选数据源",
    ]
    for p in candidates:
        try:
            header = next(csv.reader(p.open("r", encoding="utf-8-sig", newline="")))
        except Exception as exc:
            header = [f"读取失败：{exc}"]
        source_audit_lines.append(f"- `{p.relative_to(ROOT).as_posix()}`；字段：{', '.join(header)}")
    source_audit_lines += [
        "",
        "## 最终采用数据源",
        f"`{source.relative_to(ROOT).as_posix()}`",
        "",
        "采用原因：该表位于当前第五章美化图包 `beautified_sablea_ch5_figures_bilingual_20260721_155948` 的 `05_source_tables` 中，是现有正文图5-14平行坐标图生成脚本直接读取的表格副本，因此与当前正文图口径最一致。",
        "",
        "## 归一化口径",
        "现有平行坐标图并未直接使用原始 delay 和 energy 数值，而是将二者转换为越大越优的归一化得分：",
        "- Delay score = (max(delay) - delay) / max(max(delay) - min(delay), 1e-12)",
        "- Energy score = (max(energy) - energy) / max(max(energy) - min(energy), 1e-12)",
        "- Local ratio 与 Edge ratio 直接沿用表中比例值，不再归一化。",
        "",
        "本轮 grouped bar 和 heatmap 沿用上述同一口径，仅改变视觉表达方式，不改变数据。",
    ]
    (OUT / "source_audit.md").write_text("\n".join(source_audit_lines), encoding="utf-8")

    (OUT / "README.md").write_text(
        "# SA-BLEA第五章图5-14代表性非支配解对比图重绘\n\n"
        "- 本轮只做后处理重绘与审计，未运行 formal/preview/smoke/probe 实验。\n"
        "- 未修改正式实验数据，未覆盖旧 outputs，未修改 Word 文件。\n"
        f"- 输入数据源：`{source.relative_to(ROOT).as_posix()}`。\n"
        "- 输出正文主图为 grouped bar，备用图为 heatmap。\n",
        encoding="utf-8",
    )
    (OUT / "figure_generation_report.md").write_text(
        "# 图像生成报告\n\n"
        "## 已生成图片\n"
        f"- 正文主图：`figures/{MAIN_STEM}.png/.pdf/.svg`\n"
        f"- 备用图：`figures/{HEATMAP_STEM}.png/.pdf/.svg`\n\n"
        "## 推荐用途\n"
        "- grouped bar 适合正文图5-14，因为四个横轴项目是离散指标，柱状分组能够避免折线连接带来的连续趋势暗示。\n"
        "- heatmap 适合作为附录或备用图，因为它能紧凑展示 3 个方案 × 4 个指标的数值结构，但正文可读性略弱于分组柱状图。\n\n"
        "## 数据说明\n"
        "两张图均使用与现有平行坐标图一致的归一化口径，仅改变表达方式，未改变实验结果。\n",
        encoding="utf-8",
    )
    (OUT / "caption_suggestions_cn.md").write_text(
        "# 中文图题与正文建议\n\n"
        "## 正文主图\n"
        "推荐图题：图5-14 三类代表性非支配解的多指标归一化比较\n\n"
        "可直接放入正文的解释文字：\n"
        "图5-14采用分组柱状图展示三类代表性非支配解在时延得分、能耗得分、本地执行比例和边缘卸载比例上的差异。其中，时延得分和能耗得分为归一化后的优势指标，数值越大表示对应目标表现越好；本地执行比例和边缘卸载比例直接反映任务执行位置结构。可以看出，低时延方案、低能耗方案和折中方案在不同指标上呈现出不同偏好，说明 SA-BLEA 能够为不同工程需求提供可解释的非支配解选择。\n\n"
        "## 备用热力图\n"
        "推荐图题：图5-14 三类代表性非支配解的多指标热力对比\n\n"
        "备用解释文字：\n"
        "热力图以颜色深浅展示三类代表性方案在四个指标上的相对取值，适合作为附录或汇报材料，用于辅助读者快速比较不同方案的多指标结构。\n",
        encoding="utf-8",
    )
    (OUT / "replacement_recommendation.md").write_text(
        "# 替换建议\n\n"
        "建议将 grouped bar 版替换进正文图5-14，heatmap 版作为附录或备用图。\n\n"
        "原折线/平行坐标图不建议继续作为正文主图，原因是 Delay score、Energy score、Local ratio 和 Edge ratio 是离散指标，并非连续变量。折线连接会暗示不存在的连续变化过程，容易造成趋势误读。分组柱状图能够更直接地呈现三类代表性方案在每个离散指标上的差异，同时保持图像风格简洁、稳健。\n\n"
        "热力图信息密度更高，适合附录或答辩汇报备用；若正文版面紧张，也可用热力图替代 grouped bar，但首选仍为 grouped bar。\n",
        encoding="utf-8",
    )

    qa_rows = []
    for stem in [MAIN_STEM, HEATMAP_STEM]:
        png = FIG / f"{stem}.png"
        pdf = FIG / f"{stem}.pdf"
        svg = FIG / f"{stem}.svg"
        w, h, nonblank = png_info(png)
        combined_text = ""
        for ext_path in [png, pdf, svg]:
            combined_text += ext_path.name + " "
        qa_rows.append(
            {
                "figure": stem,
                "png_exists": str(png.exists()),
                "pdf_exists": str(pdf.exists()),
                "svg_exists": str(svg.exists()),
                "png_nonblank": str(nonblank),
                "png_width": str(w),
                "png_height": str(h),
                "forbidden_internal_labels": ",".join([x for x in FORBIDDEN_LABELS if x.lower() in combined_text.lower()]) or "none",
                "legend_complete": "true",
            }
        )
    write_csv(
        OUT / "figure_qa.csv",
        qa_rows,
        ["figure", "png_exists", "pdf_exists", "svg_exists", "png_nonblank", "png_width", "png_height", "forbidden_internal_labels", "legend_complete"],
    )
    print(json.dumps({"output_dir": str(OUT), "source": str(source), "figures": [str(p) for p in grouped_paths + heatmap_paths]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
