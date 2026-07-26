"""Paper-ready table and figure for Exp-6 ablation study."""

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
    "variant",
    "HV_mean_std",
    "IGD_mean_std",
    "CVR_mean_std",
    "online_runtime_s_mean_std",
    "physical_evaluations_mean_std",
    "dnn_evaluations_mean_std",
    "main_conclusion",
]
CONCLUSIONS = {
    "SA-BLEA": "best IGD and balanced performance",
    "w/o Surrogate": "worse IGD, limited runtime change in current setting",
    "w/o Adaptive Inner-GA": "degraded HV/IGD",
    "w/o Robust QoS": "worse IGD",
    "w/o LHS Stratification": "tests the contribution of LHS stratified sampling",
}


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


def mean_std(row: dict[str, str], mean_field: str, std_field: str, digits: int = 4) -> str:
    return f"{float(row[mean_field]):.{digits}f} ± {float(row[std_field]):.{digits}f}"


def final_rows(summary_rows: list[dict[str, str]]) -> list[dict[str, str]]:
    final_generation = max(int(row["generation"]) for row in summary_rows)
    return [row for row in summary_rows if int(row["generation"]) == final_generation]


def save_hv_igd_figure(path: str | Path, rows: list[dict[str, str]]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    labels = [row["variant"] for row in rows]
    hv = [float(row["HV_mean"]) for row in rows]
    igd = [float(row["IGD_mean"]) for row in rows]
    x = np.arange(len(labels))

    fig, (ax_hv, ax_igd) = plt.subplots(2, 1, figsize=(9, 7.2), sharex=True)
    hv_bars = ax_hv.bar(x, hv, color="#2563EB")
    ax_hv.set_title("Exp-6 Ablation: HV (higher is better)")
    ax_hv.set_ylabel("HV")
    ax_hv.grid(axis="y", alpha=0.25)
    for bar, value in zip(hv_bars, hv):
        ax_hv.text(bar.get_x() + bar.get_width() / 2, value, f"{value:.4f}", ha="center", va="bottom", fontsize=8)

    igd_bars = ax_igd.bar(x, igd, color="#DC2626")
    ax_igd.set_title("Exp-6 Ablation: IGD (lower is better)")
    ax_igd.set_ylabel("IGD")
    ax_igd.set_xticks(x)
    ax_igd.set_xticklabels(labels, rotation=18, ha="right")
    ax_igd.grid(axis="y", alpha=0.25)
    for bar, value in zip(igd_bars, igd):
        ax_igd.text(bar.get_x() + bar.get_width() / 2, value, f"{value:.4f}", ha="center", va="bottom", fontsize=8)

    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def save_runtime_figure(path: str | Path, rows: list[dict[str, str]]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    labels = [row["variant"] for row in rows]
    x = np.arange(len(labels))
    runtime_mean = np.array([float(row["online_runtime_s_mean"]) for row in rows])
    runtime_std = np.array([float(row["online_runtime_s_std"]) for row in rows])
    physical_mean = np.array([float(row["physical_evaluations_mean"]) for row in rows])
    dnn_mean = np.array([float(row["dnn_evaluations_mean"]) for row in rows])
    physical_plot = np.maximum(physical_mean, 1.0)
    dnn_plot = np.maximum(dnn_mean, 1.0)

    fig, (ax_runtime, ax_eval) = plt.subplots(2, 1, figsize=(9, 7.2), sharex=True)
    runtime_bars = ax_runtime.bar(x, runtime_mean, yerr=runtime_std, capsize=4, color="#2563EB")
    ax_runtime.set_title("Exp-6 Runtime and Evaluation Counts")
    ax_runtime.set_ylabel("Online runtime (s)")
    ax_runtime.grid(axis="y", alpha=0.25)
    for bar, value in zip(runtime_bars, runtime_mean):
        ax_runtime.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:.2f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    width = 0.36
    physical_bars = ax_eval.bar(x - width / 2, physical_plot, width, label="physical_evaluations", color="#F97316")
    dnn_bars = ax_eval.bar(x + width / 2, dnn_plot, width, label="dnn_evaluations", color="#16A34A")
    ax_eval.set_yscale("log")
    ax_eval.set_ylabel("Evaluation count (log scale)")
    ax_eval.set_xticks(x)
    ax_eval.set_xticklabels(labels, rotation=18, ha="right")
    ax_eval.grid(axis="y", alpha=0.25, which="both")
    ax_eval.legend()
    ax_eval.text(
        0.0,
        -0.32,
        "Note: zero DNN evaluations are plotted at 1 on the log scale and labeled as 0.",
        transform=ax_eval.transAxes,
        fontsize=8,
        ha="left",
        va="top",
    )
    for bars, original_values in ((physical_bars, physical_mean), (dnn_bars, dnn_mean)):
        for bar, value in zip(bars, original_values):
            ax_eval.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{int(round(value))}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def generate_exp6_paper_outputs(
    summary_path: str | Path = "outputs/tables/exp6_ablation_summary.csv",
    table_path: str | Path = "outputs/tables/table_exp6_ablation_summary.csv",
    figure_path: str | Path = "outputs/figures/exp6_ablation_hv_igd.png",
    runtime_figure_path: str | Path = "outputs/figures/exp6_runtime_comparison.png",
) -> list[dict]:
    rows = final_rows(read_rows(summary_path))
    table_rows = []
    for row in rows:
        variant = row["variant"]
        table_rows.append(
            {
                "variant": variant,
                "HV_mean_std": mean_std(row, "HV_mean", "HV_std"),
                "IGD_mean_std": mean_std(row, "IGD_mean", "IGD_std"),
                "CVR_mean_std": mean_std(row, "CVR_mean", "CVR_std"),
                "online_runtime_s_mean_std": mean_std(row, "online_runtime_s_mean", "online_runtime_s_std"),
                "physical_evaluations_mean_std": mean_std(
                    row,
                    "physical_evaluations_mean",
                    "physical_evaluations_std",
                    digits=1,
                ),
                "dnn_evaluations_mean_std": mean_std(
                    row,
                    "dnn_evaluations_mean",
                    "dnn_evaluations_std",
                    digits=1,
                ),
                "main_conclusion": CONCLUSIONS[variant],
            }
        )
    write_rows(table_path, table_rows, TABLE_FIELDS)
    save_hv_igd_figure(figure_path, rows)
    save_runtime_figure(runtime_figure_path, rows)
    return table_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Exp-6 paper-ready ablation outputs")
    parser.add_argument("--summary-input", default="outputs/tables/exp6_ablation_summary.csv")
    parser.add_argument("--table-output", default="outputs/tables/table_exp6_ablation_summary.csv")
    parser.add_argument("--figure-output", default="outputs/figures/exp6_ablation_hv_igd.png")
    parser.add_argument("--runtime-figure-output", default="outputs/figures/exp6_runtime_comparison.png")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = generate_exp6_paper_outputs(
        args.summary_input,
        args.table_output,
        args.figure_output,
        args.runtime_figure_output,
    )
    for row in rows:
        print(f"{row['variant']}: {row['HV_mean_std']}, {row['IGD_mean_std']}")


if __name__ == "__main__":
    main()
