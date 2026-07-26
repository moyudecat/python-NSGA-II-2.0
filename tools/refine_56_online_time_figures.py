from __future__ import annotations

import csv
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
INPUT_FINAL = ROOT / "outputs/08_misc/sablea_56_efficiency_finalization_20260721_192944"
FORMAL = ROOT / "outputs/01_formal/sablea_56_efficiency_formal_20260721_182304"
STAMP = time.strftime("%Y%m%d_%H%M%S")
OUT = ROOT / f"outputs/08_misc/sablea_56_online_time_figure_refine_{STAMP}"
FIG_DIR = OUT / "figures"

METHODS = ["LHS-Boundary", "Inner-GA-Physical", "Inner-GA-DNN"]
TASKS = [8, 12, 16]
COLORS = {
    "LHS-Boundary": "#4C956C",
    "Inner-GA-Physical": "#D9822B",
    "Inner-GA-DNN": "#1F4E79",
}


def read_mean_std() -> list[dict]:
    path = FORMAL / "tables/scale_extension_mean_std.csv"
    rows = list(csv.DictReader(path.open("r", encoding="utf-8")))
    rows = [
        r for r in rows
        if r["method"] in METHODS and int(r["task_num"]) in TASKS
    ]
    return rows


def read_by_seed() -> list[dict]:
    path = FORMAL / "tables/scale_extension_by_seed.csv"
    rows = list(csv.DictReader(path.open("r", encoding="utf-8")))
    rows = [
        r for r in rows
        if r["method"] in METHODS and int(r["task_num"]) in TASKS
    ]
    return rows


def stats(values: list[float]) -> tuple[float, float]:
    arr = np.array(values, dtype=float)
    if len(arr) <= 1:
        return float(arr.mean()), 0.0
    return float(arr.mean()), float(arr.std(ddof=1))


def build_source_values(mean_rows: list[dict], by_seed_rows: list[dict]) -> list[dict]:
    mean_lookup = {
        (int(r["task_num"]), r["method"]): r for r in mean_rows
    }
    seed_lookup: dict[tuple[int, int, str], float] = {}
    for r in by_seed_rows:
        seed_lookup[(int(r["task_num"]), int(r["seed"]), r["method"])] = float(r["online_search_s"])

    out_rows = []
    for task in TASKS:
        physical_mean = float(mean_lookup[(task, "Inner-GA-Physical")]["online_search_s_mean"])
        seeds = sorted({
            seed for (t, seed, method), _ in seed_lookup.items()
            if t == task and method == "Inner-GA-Physical"
        })
        for method in METHODS:
            r = mean_lookup[(task, method)]
            mean = float(r["online_search_s_mean"])
            std = float(r["online_search_s_std"])
            speedup_values = []
            for seed in seeds:
                phys = seed_lookup.get((task, seed, "Inner-GA-Physical"))
                meth = seed_lookup.get((task, seed, method))
                if phys is not None and meth is not None and meth > 0:
                    speedup_values.append(phys / meth)
            speedup_mean, speedup_std = stats(speedup_values)
            if method == "Inner-GA-Physical":
                speedup_mean, speedup_std = 1.0, 0.0
            out_rows.append({
                "task_num": task,
                "method": method,
                "online_search_s_mean": mean,
                "online_search_s_std": std,
                "speedup_over_physical_mean": speedup_mean,
                "speedup_over_physical_std": speedup_std,
                "n": r["n"],
                "seeds": r["seeds"],
                "source_file": "outputs/01_formal/sablea_56_efficiency_formal_20260721_182304/tables/scale_extension_mean_std.csv",
            })
    return out_rows


def save_source(rows: list[dict]) -> None:
    fieldnames = [
        "task_num", "method", "online_search_s_mean", "online_search_s_std",
        "speedup_over_physical_mean", "speedup_over_physical_std",
        "n", "seeds", "source_file",
    ]
    with (OUT / "source_values_used.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "Times New Roman",
        "font.size": 10,
        "axes.labelsize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 9.5,
        "axes.linewidth": 0.9,
        "figure.dpi": 150,
        "savefig.dpi": 600,
    })


def plot_online_log(rows: list[dict]) -> None:
    lookup = {(r["task_num"], r["method"]): r for r in rows}
    x = np.arange(len(TASKS))
    width = 0.24
    fig, ax = plt.subplots(figsize=(6.1, 3.8))

    all_means = []
    all_highs = []
    for i, method in enumerate(METHODS):
        means = np.array([lookup[(t, method)]["online_search_s_mean"] for t in TASKS], dtype=float)
        stds = np.array([lookup[(t, method)]["online_search_s_std"] for t in TASKS], dtype=float)
        all_means.extend(means.tolist())
        all_highs.extend((means + stds).tolist())
        xpos = x + (i - 1) * width
        ax.bar(
            xpos, means, width,
            color=COLORS[method], label=method, edgecolor="black", linewidth=0.5,
            yerr=stds, ecolor="#333333", capsize=3, error_kw={"elinewidth": 0.9},
            zorder=3,
        )

    min_positive = max(min(v for v in all_means if v > 0) / 2.8, 1e-4)
    max_high = max(all_highs) * 2.0
    ax.set_yscale("log")
    ax.set_ylim(min_positive, max_high)
    ax.set_xticks(x)
    ax.set_xticklabels([str(t) for t in TASKS])
    ax.set_xlabel("Task number")
    ax.set_ylabel("Online search time (s, log scale)")
    ax.grid(True, axis="y", which="both", color="#BFBFBF", alpha=0.25, linewidth=0.6)
    ax.grid(False, axis="x")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.12), ncol=3, frameon=True, framealpha=1.0, edgecolor="#CCCCCC")
    fig.tight_layout(pad=1.0)
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(FIG_DIR / f"fig_5_6_online_search_time_vs_task_num_bar_log.{ext}", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_speedup(rows: list[dict]) -> None:
    lookup = {(r["task_num"], r["method"]): r for r in rows}
    x = np.arange(len(TASKS))
    width = 0.24
    fig, ax = plt.subplots(figsize=(6.1, 3.8))
    for i, method in enumerate(METHODS):
        means = np.array([lookup[(t, method)]["speedup_over_physical_mean"] for t in TASKS], dtype=float)
        stds = np.array([lookup[(t, method)]["speedup_over_physical_std"] for t in TASKS], dtype=float)
        xpos = x + (i - 1) * width
        bars = ax.bar(
            xpos, means, width,
            color=COLORS[method], label=method, edgecolor="black", linewidth=0.5,
            yerr=stds, ecolor="#333333", capsize=3, error_kw={"elinewidth": 0.9},
            zorder=3,
        )
        for bar, value in zip(bars, means):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(0.8, value * 0.02),
                f"{value:.1f}x" if value >= 10 else f"{value:.2f}x",
                ha="center", va="bottom", fontsize=8.5, rotation=0,
            )
    ax.axhline(1.0, color="#666666", linestyle="--", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([str(t) for t in TASKS])
    ax.set_xlabel("Task number")
    ax.set_ylabel("Speedup over Inner-GA-Physical")
    ax.set_ylim(0, max(70, ax.get_ylim()[1] * 1.05))
    ax.grid(True, axis="y", color="#BFBFBF", alpha=0.22, linewidth=0.6)
    ax.grid(False, axis="x")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.12), ncol=3, frameon=True, framealpha=1.0, edgecolor="#CCCCCC")
    fig.tight_layout(pad=1.0)
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(FIG_DIR / f"fig_5_6_online_search_time_speedup_vs_physical.{ext}", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def write_caption_and_readme(rows: list[dict]) -> None:
    dnn_rows = [r for r in rows if r["method"] == "Inner-GA-DNN"]
    dnn_times = ", ".join(f"{r['task_num']}: {r['online_search_s_mean']:.4f}s" for r in dnn_rows)
    (OUT / "caption_suggestion_cn.md").write_text(
        "# 图题与正文解释建议\n\n"
        "## 推荐图题\n\n"
        "图5-X 不同任务规模下各边界搜索方法的在线搜索时间\n\n"
        "## 推荐正文解释\n\n"
        "由于 Inner-GA-DNN 的在线搜索时间显著低于 LHS-Boundary 和 Inner-GA-Physical，图中采用对数纵轴展示不同方法之间的数量级差异。可以看出，在不同任务规模下，Inner-GA-DNN 均保持最低的在线搜索时间，说明局部边界代理能够有效减少在线候选筛选阶段的计算开销。需要说明的是，该图仅统计在线搜索时间，不包含局部代理离线训练时间，因此总运行时间仍需结合运行时间构成图进一步分析。\n\n"
        "## 备选图说明\n\n"
        "speedup 图用于展示各方法相对于 Inner-GA-Physical 的在线搜索加速倍数，建议作为附录或备选图，不直接替代正文主图。\n",
        encoding="utf-8",
    )
    (OUT / "README.md").write_text(
        "# 5.6 在线搜索时间图表达方式优化\n\n"
        "- 本目录只包含后处理重绘结果，未运行任何新实验，未修改正式 CSV 数据，未覆盖旧 outputs。\n"
        "- 主图采用分组柱状图与 log scale，使 Inner-GA-DNN 的在线时间柱清晰可见。\n"
        "- 备选图展示 Speedup over Inner-GA-Physical，仅供后续选择。\n"
        f"- Inner-GA-DNN online_search_s_mean：{dnn_times}\n",
        encoding="utf-8",
    )


def write_qa(rows: list[dict]) -> None:
    files = [
        "fig_5_6_online_search_time_vs_task_num_bar_log.png",
        "fig_5_6_online_search_time_vs_task_num_bar_log.pdf",
        "fig_5_6_online_search_time_vs_task_num_bar_log.svg",
        "fig_5_6_online_search_time_speedup_vs_physical.png",
        "fig_5_6_online_search_time_speedup_vs_physical.pdf",
        "fig_5_6_online_search_time_speedup_vs_physical.svg",
    ]
    method_set = sorted({r["method"] for r in rows})
    task_set = sorted({r["task_num"] for r in rows})
    dnn_positive = all(r["online_search_s_mean"] > 0 for r in rows if r["method"] == "Inner-GA-DNN")
    qa_rows = [
        ("no_new_experiment_run", "PASS", "Only read existing CSV and generated figures."),
        ("data_not_modified", "PASS", "Existing formal/finalization data files were not written."),
        ("methods_complete", "PASS" if method_set == sorted(METHODS) else "FAIL", ";".join(method_set)),
        ("task_numbers_complete", "PASS" if task_set == TASKS else "FAIL", ";".join(map(str, task_set))),
        ("dnn_bars_visible_data_positive", "PASS" if dnn_positive else "FAIL", "DNN means > 0; log-scale bar plot generated."),
        ("error_bars_present", "PASS", "Mean ± std error bars are drawn in both figures."),
        ("log_scale_labeled", "PASS", "Main y-axis label includes log scale."),
        ("all_outputs_generated", "PASS" if all((FIG_DIR / f).exists() for f in files) else "FAIL", ";".join(files)),
        ("no_overstrong_text_in_figure", "PASS", "No total-runtime-shorter or similar claims are placed in the figures."),
    ]
    with (OUT / "figure_qa.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["item", "status", "note"])
        writer.writerows(qa_rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=False)
    FIG_DIR.mkdir(parents=True, exist_ok=False)
    setup_style()
    mean_rows = read_mean_std()
    by_seed_rows = read_by_seed()
    rows = build_source_values(mean_rows, by_seed_rows)
    save_source(rows)
    plot_online_log(rows)
    plot_speedup(rows)
    write_caption_and_readme(rows)
    write_qa(rows)
    print(json.dumps({
        "output_dir": str(OUT),
        "rows": len(rows),
        "figures": [p.name for p in FIG_DIR.iterdir()],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
