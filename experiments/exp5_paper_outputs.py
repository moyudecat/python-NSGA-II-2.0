"""Paper-ready outputs for Exp-5 HV/IGD convergence results."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


TABLE_FIELDS = [
    "method",
    "method_note",
    "HV_mean_std",
    "IGD_mean_std",
    "HV_rank",
    "IGD_rank",
    "HV_improvement_vs_NSGAII_percent",
    "IGD_change_vs_NSGAII_percent",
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


def rank_values(values: dict[str, float], reverse: bool) -> dict[str, int]:
    ordered = sorted(values.items(), key=lambda item: item[1], reverse=reverse)
    return {method: rank + 1 for rank, (method, _) in enumerate(ordered)}


def format_mean_std(mean: float, std: float) -> str:
    return f"{mean:.4f} ± {std:.4f}"


def generate_exp5_final_table(
    summary_path: str | Path = "outputs/tables/exp5_hv_igd_summary.csv",
    output_path: str | Path = "outputs/tables/table_exp5_final_hv_igd_summary.csv",
) -> list[dict]:
    rows = read_rows(summary_path)
    if not rows:
        raise ValueError("Exp-5 summary CSV is empty")
    final_generation = max(int(row["generation"]) for row in rows)
    final_rows = [row for row in rows if int(row["generation"]) == final_generation]
    if not any(row["method"] == "NSGA-II" for row in final_rows):
        raise ValueError("NSGA-II baseline is required for improvement calculations")

    hv_values = {row["method"]: float(row["HV_mean"]) for row in final_rows}
    igd_values = {row["method"]: float(row["IGD_mean"]) for row in final_rows}
    hv_rank = rank_values(hv_values, reverse=True)
    igd_rank = rank_values(igd_values, reverse=False)
    nsga_hv = hv_values["NSGA-II"]
    nsga_igd = igd_values["NSGA-II"]

    table_rows = []
    for row in final_rows:
        method = row["method"]
        hv_mean = float(row["HV_mean"])
        hv_std = float(row["HV_std"])
        igd_mean = float(row["IGD_mean"])
        igd_std = float(row["IGD_std"])
        hv_improvement = (hv_mean - nsga_hv) / max(abs(nsga_hv), 1e-12) * 100.0
        igd_reduction = (nsga_igd - igd_mean) / max(abs(nsga_igd), 1e-12) * 100.0
        table_rows.append(
            {
                "method": method,
                "method_note": row["method_note"],
                "HV_mean_std": format_mean_std(hv_mean, hv_std),
                "IGD_mean_std": format_mean_std(igd_mean, igd_std),
                "HV_rank": hv_rank[method],
                "IGD_rank": igd_rank[method],
                "HV_improvement_vs_NSGAII_percent": float(hv_improvement),
                "IGD_change_vs_NSGAII_percent": float(igd_reduction),
            }
        )
    table_rows.sort(key=lambda item: int(item["HV_rank"]))
    write_rows(output_path, table_rows, TABLE_FIELDS)
    return table_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate paper-ready Exp-5 final HV/IGD table")
    parser.add_argument("--summary-input", default="outputs/tables/exp5_hv_igd_summary.csv")
    parser.add_argument("--output", default="outputs/tables/table_exp5_final_hv_igd_summary.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = generate_exp5_final_table(args.summary_input, args.output)
    for row in rows:
        print(
            f"{row['method']}: HV {row['HV_mean_std']} rank={row['HV_rank']}, "
            f"IGD {row['IGD_mean_std']} rank={row['IGD_rank']}"
        )


if __name__ == "__main__":
    main()
