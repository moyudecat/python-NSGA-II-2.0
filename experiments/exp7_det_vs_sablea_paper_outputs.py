"""Paper-ready Det-NSGA-II vs SA-BLEA outputs for Exp-7."""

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

from experiments.exp7_cvr_deterministic_counterexample import run_exp7_cvr


METHODS = ["Det-NSGA-II", "SA-BLEA"]
TABLE_FIELDS = [
    "method",
    "method_note",
    "local_ratio",
    "edge_ratio",
    "cloud_ratio",
    "nominal_total_delay",
    "nominal_total_energy",
    "random_CVR",
    "boundary_CVR",
    "delay_increase_vs_det_percent",
    "random_CVR_reduction_vs_det_percent",
    "boundary_CVR_reduction_vs_det_percent",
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


def percent_change(value: float, baseline: float) -> float:
    return (value - baseline) / max(abs(baseline), 1e-12) * 100.0


def percent_reduction(value: float, baseline: float) -> float:
    return (baseline - value) / max(abs(baseline), 1e-12) * 100.0


def build_tradeoff_rows(diagnostic_rows: list[dict[str, str]]) -> list[dict]:
    selected = {row["method"]: row for row in diagnostic_rows if row["method"] in METHODS}
    missing = [method for method in METHODS if method not in selected]
    if missing:
        raise ValueError(f"Missing diagnostics for methods: {missing}")

    det = selected["Det-NSGA-II"]
    det_delay = float(det["nominal_total_delay"])
    det_random_cvr = float(det["random_CVR"])
    det_boundary_cvr = float(det["boundary_CVR"])

    rows = []
    for method in METHODS:
        source = selected[method]
        delay = float(source["nominal_total_delay"])
        random_cvr = float(source["random_CVR"])
        boundary_cvr = float(source["boundary_CVR"])
        rows.append(
            {
                "method": method,
                "method_note": source["method_note"],
                "local_ratio": float(source["local_ratio"]),
                "edge_ratio": float(source["edge_ratio"]),
                "cloud_ratio": float(source["cloud_ratio"]),
                "nominal_total_delay": delay,
                "nominal_total_energy": float(source["nominal_total_energy"]),
                "random_CVR": random_cvr,
                "boundary_CVR": boundary_cvr,
                "delay_increase_vs_det_percent": percent_change(delay, det_delay),
                "random_CVR_reduction_vs_det_percent": percent_reduction(random_cvr, det_random_cvr),
                "boundary_CVR_reduction_vs_det_percent": percent_reduction(boundary_cvr, det_boundary_cvr),
            }
        )
    return rows


def save_cvr_tradeoff_plot(path: str | Path, rows: list[dict]) -> None:
    labels = [row["method"] for row in rows]
    random_values = [float(row["random_CVR"]) for row in rows]
    boundary_values = [float(row["boundary_CVR"]) for row in rows]
    x_positions = range(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    random_bars = ax.bar([x - width / 2 for x in x_positions], random_values, width, label="Random CVR")
    boundary_bars = ax.bar([x + width / 2 for x in x_positions], boundary_values, width, label="Boundary CVR")
    ax.set_title("Exp-7 Det-NSGA-II vs SA-BLEA CVR")
    ax.set_ylabel("Constraint violation rate (CVR)")
    ax.set_ylim(0, 1.08)
    ax.set_xticks(list(x_positions))
    ax.set_xticklabels(labels)
    ax.legend()

    for bars in (random_bars, boundary_bars):
        for bar in bars:
            value = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.025,
                f"{value:.3f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )
    fig.tight_layout()
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def run_exp7_tradeoff_outputs(
    diagnostics_path: str | Path = "outputs/tables/exp7_solution_diagnostics.csv",
    table_path: str | Path = "outputs/tables/table_exp7_det_vs_sablea_tradeoff.csv",
    figure_path: str | Path = "outputs/figures/exp7_det_vs_sablea_cvr.png",
) -> list[dict]:
    diagnostics = Path(diagnostics_path)
    if not diagnostics.exists():
        run_exp7_cvr(diagnostic_path=diagnostics)
    rows = build_tradeoff_rows(read_rows(diagnostics))
    write_rows(table_path, rows, TABLE_FIELDS)
    save_cvr_tradeoff_plot(figure_path, rows)
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Exp-7 paper tradeoff outputs")
    parser.add_argument("--diagnostics", default="outputs/tables/exp7_solution_diagnostics.csv")
    parser.add_argument("--table-output", default="outputs/tables/table_exp7_det_vs_sablea_tradeoff.csv")
    parser.add_argument("--figure-output", default="outputs/figures/exp7_det_vs_sablea_cvr.png")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = run_exp7_tradeoff_outputs(
        diagnostics_path=args.diagnostics,
        table_path=args.table_output,
        figure_path=args.figure_output,
    )
    for row in rows:
        print(
            f"{row['method']}: random_CVR={row['random_CVR']:.3f}, "
            f"boundary_CVR={row['boundary_CVR']:.3f}"
        )


if __name__ == "__main__":
    main()
