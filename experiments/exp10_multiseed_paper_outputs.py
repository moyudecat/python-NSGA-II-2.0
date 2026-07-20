"""Create paper-ready table and figures for Exp-10 multi-seed results."""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

Path("outputs/.matplotlib").mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(Path("outputs/.matplotlib").resolve()))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


TABLE_FIELDS = [
    "method",
    "avg_error_mean+/-std",
    "online_search_s_mean+/-std",
    "conclusion_label",
]


def read_rows(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_rows(path: str | Path, rows: list[dict], fields: list[str]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def conclusion_label(row: dict[str, str], best_error: float, best_online: float) -> str:
    error = float(row["avg_error_mean"])
    online = float(row["online_search_s_mean"])
    if error == best_error and online == best_online:
        return "best accuracy and fastest online"
    if error == best_error:
        return "best accuracy"
    if online == best_online:
        return "fastest online"
    if row["method"] == "Inner-GA-DNN":
        return "fewer physical evaluations"
    return "baseline"


def build_paper_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    best_error = min(float(row["avg_error_mean"]) for row in rows)
    best_online = min(float(row["online_search_s_mean"]) for row in rows)
    return [
        {
            "method": row["method"],
            "avg_error_mean+/-std": f"{float(row['avg_error_mean']):.4f}+/-{float(row['avg_error_std']):.4f}",
            "online_search_s_mean+/-std": (
                f"{float(row['online_search_s_mean']):.4f}+/-{float(row['online_search_s_std']):.4f}"
            ),
            "conclusion_label": conclusion_label(row, best_error, best_online),
        }
        for row in rows
    ]


def save_bar(
    path: str | Path,
    rows: list[dict[str, str]],
    mean_field: str,
    std_field: str,
    title: str,
    ylabel: str,
) -> None:
    labels = [row["method"] for row in rows]
    means = [float(row[mean_field]) for row in rows]
    stds = [float(row[std_field]) for row in rows]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(range(len(labels)), means, yerr=stds, capsize=4)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=20, ha="right")
    offset = max(means) * 0.02 if max(means) > 0 else 0.01
    for bar, mean in zip(bars, means):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + offset,
            f"{mean:.4f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def mean_std_values(
    rows: list[dict[str, str]],
    mean_field: str,
    std_field: str,
    fallback_mean_field: str | None = None,
) -> tuple[list[float], list[float]]:
    means = []
    stds = []
    for row in rows:
        if mean_field in row and row[mean_field] != "":
            means.append(float(row[mean_field]))
        elif fallback_mean_field and fallback_mean_field in row and row[fallback_mean_field] != "":
            means.append(float(row[fallback_mean_field]))
        else:
            raise KeyError(f"Missing mean field: {mean_field}")

        if std_field in row and row[std_field] != "":
            stds.append(float(row[std_field]))
        else:
            stds.append(0.0)
    return means, stds


def save_boundary_error_bar(path: str | Path, rows: list[dict[str, str]]) -> None:
    labels = [row["method"] for row in rows]
    means, stds = mean_std_values(
        rows,
        "avg_error_mean",
        "avg_error_std",
        fallback_mean_field="avg_mean_boundary_error",
    )
    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = np.arange(len(labels))
    bars = ax.bar(
        x,
        means,
        yerr=stds,
        capsize=7,
        error_kw={"elinewidth": 2.0, "ecolor": "crimson", "capthick": 2.0},
    )
    ax.set_title("Boundary Error Comparison (mean +/- std, Dense-MC as reference)")
    ax.set_ylabel("Average relative boundary error")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    top = max(mean + std for mean, std in zip(means, stds))
    offset = max(top, 0.01) * 0.04
    ax.set_ylim(0, top + offset * 4)
    for bar, mean, std in zip(bars, means, stds):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            mean + std + offset,
            f"{mean:.4f}",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
        )
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def run_exp10_paper_outputs(
    source_path: str | Path = "outputs/tables/exp10_interval_boundary_multiseed_summary.csv",
    table_path: str | Path = "outputs/tables/table_exp10_boundary_multiseed.csv",
    figure_dir: str | Path = "outputs/figures",
) -> list[dict[str, str]]:
    rows = read_rows(source_path)
    paper_rows = build_paper_rows(rows)
    write_rows(table_path, paper_rows, TABLE_FIELDS)
    figure_output = Path(figure_dir)
    figure_output.mkdir(parents=True, exist_ok=True)
    save_boundary_error_bar(
        figure_output / "exp10_boundary_error_bar.png",
        rows,
    )
    save_bar(
        figure_output / "exp10_online_time_bar.png",
        rows,
        "online_search_s_mean",
        "online_search_s_std",
        "Online Search Time (mean +/- std)",
        "Online search time (s)",
    )
    return paper_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Exp-10 paper-ready outputs")
    parser.add_argument("--source", default="outputs/tables/exp10_interval_boundary_multiseed_summary.csv")
    parser.add_argument("--table-output", default="outputs/tables/table_exp10_boundary_multiseed.csv")
    parser.add_argument("--figure-dir", default="outputs/figures")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = run_exp10_paper_outputs(args.source, args.table_output, args.figure_dir)
    print(f"Generated paper outputs for {len(rows)} methods")


if __name__ == "__main__":
    main()
