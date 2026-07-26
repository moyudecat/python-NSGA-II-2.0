"""Stage 2A post-processing for SA-BLEA Chapter 5 results.

This script reads existing CSV results only and writes all derived tables and
figures into a new timestamped output directory. It does not run experiments.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
from datetime import datetime
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path("outputs/.matplotlib").resolve()))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


TARGETS = [
    "total_delay_s",
    "total_energy_j",
    "total_qos_violation_s",
    "qos_satisfaction_rate",
]

DISPLAY_VARIANTS = {
    "SA-BLEA": "SA-BLEA",
    "w/o Surrogate": "w/o Surrogate",
    "w/o Adaptive Gin": "w/o Adaptive Inner-GA",
    "w/o Adaptive Inner-GA": "w/o Adaptive Inner-GA",
    "w/o Robust QoS": "w/o Robust QoS",
    "w/o BELHS": "w/o BELHS",
}
VARIANT_ORDER = [
    "SA-BLEA",
    "w/o Surrogate",
    "w/o Adaptive Inner-GA",
    "w/o Robust QoS",
    "w/o BELHS",
]


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_rows(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def to_float(value: str | float | int) -> float:
    return float(value)


def minmax_high(values: np.ndarray) -> np.ndarray:
    low = float(np.min(values))
    high = float(np.max(values))
    return (values - low) / max(high - low, 1e-12)


def minmax_low(values: np.ndarray) -> np.ndarray:
    low = float(np.min(values))
    high = float(np.max(values))
    return (high - values) / max(high - low, 1e-12)


def setup_matplotlib() -> None:
    matplotlib.rcParams["font.sans-serif"] = [
        "SimHei",
        "Microsoft YaHei",
        "Noto Sans CJK SC",
        "Arial Unicode MS",
        "DejaVu Sans",
    ]
    matplotlib.rcParams["axes.unicode_minus"] = False
    matplotlib.rcParams["figure.dpi"] = 120


def savefig(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()


def final_generation_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    final_generation = max(int(row["generation"]) for row in rows)
    return [row for row in rows if int(row["generation"]) == final_generation]


def process_exp8(input_dir: Path, table_dir: Path, figure_dir: Path, notes: list[str]) -> None:
    rows = read_rows(input_dir / "outputs/tables/exp8_dnn_prediction_errors.csv")
    metric_rows = []
    percentile_rows = []
    percentile_fields = ["target", "P50", "P75", "P90", "P95", "P99", "Max"]
    metric_fields = [
        "target",
        "sample_count",
        "MAE",
        "RMSE",
        "NRMSE_range",
        "NRMSE_mean",
        "true_min",
        "true_max",
        "true_mean_abs",
    ]

    for target in TARGETS:
        true_values = np.array([to_float(row[f"true_{target}"]) for row in rows], dtype=float)
        pred_values = np.array([to_float(row[f"pred_{target}"]) for row in rows], dtype=float)
        errors = np.abs(true_values - pred_values)
        rmse = float(np.sqrt(np.mean((true_values - pred_values) ** 2)))
        value_range = max(float(np.max(true_values) - np.min(true_values)), 1e-12)
        mean_abs = max(float(np.mean(np.abs(true_values))), 1e-12)
        metric_rows.append(
            {
                "target": target,
                "sample_count": len(rows),
                "MAE": float(np.mean(errors)),
                "RMSE": rmse,
                "NRMSE_range": rmse / value_range,
                "NRMSE_mean": rmse / mean_abs,
                "true_min": float(np.min(true_values)),
                "true_max": float(np.max(true_values)),
                "true_mean_abs": float(np.mean(np.abs(true_values))),
            }
        )
        percentile_rows.append(
            {
                "target": target,
                "P50": float(np.percentile(errors, 50)),
                "P75": float(np.percentile(errors, 75)),
                "P90": float(np.percentile(errors, 90)),
                "P95": float(np.percentile(errors, 95)),
                "P99": float(np.percentile(errors, 99)),
                "Max": float(np.max(errors)),
            }
        )

    write_rows(table_dir / "exp8_surrogate_extra_metrics.csv", metric_rows, metric_fields)
    write_rows(table_dir / "exp8_surrogate_error_percentiles.csv", percentile_rows, percentile_fields)

    labels = ["P50", "P75", "P90", "P95", "P99", "Max"]
    selected = [row for row in percentile_rows if row["target"] in {"total_delay_s", "total_energy_j"}]
    x = np.arange(len(labels))
    width = 0.36
    plt.figure(figsize=(8.2, 4.8))
    for offset, row in zip([-width / 2, width / 2], selected):
        values = [float(row[label]) for label in labels]
        name = "系统总时延" if row["target"] == "total_delay_s" else "系统总能耗"
        plt.bar(x + offset, values, width=width, label=name)
    plt.title("代理模型误差分位数对比")
    plt.xlabel("误差分位数")
    plt.ylabel("绝对误差")
    plt.xticks(x, labels)
    plt.legend()
    plt.grid(axis="y", alpha=0.25)
    savefig(figure_dir / "fig_surrogate_error_percentiles.png")

    plt.figure(figsize=(7.6, 4.8))
    for target, name in [
        ("total_delay_s", "系统总时延"),
        ("total_energy_j", "系统总能耗"),
    ]:
        errors = np.sort(np.array([to_float(row[f"abs_error_{target}"]) for row in rows], dtype=float))
        y = np.linspace(0, 1, len(errors), endpoint=True)
        plt.plot(errors, y, linewidth=2.0, label=name)
    plt.title("代理模型时延与能耗误差 CDF")
    plt.xlabel("绝对误差")
    plt.ylabel("累计比例")
    plt.grid(True, alpha=0.3)
    plt.legend()
    savefig(figure_dir / "fig_surrogate_error_cdf_delay_energy.png")

    if not any("region" in key.lower() or "boundary" in key.lower() for key in rows[0].keys()):
        notes.append(
            "Exp-8 逐样本预测文件不包含 sample_region、boundary 或 xi 等边界样本标识；本轮未生成边界测试集 MAE/RMSE，需后续增强代理模型 preview 重跑。"
        )


def process_exp6(input_dir: Path, table_dir: Path, figure_dir: Path) -> None:
    rows = final_generation_rows(read_rows(input_dir / "outputs/tables/exp6_ablation_summary.csv"))
    processed = []
    for row in rows:
        display = DISPLAY_VARIANTS.get(row["variant"], row["variant"])
        if display in VARIANT_ORDER:
            processed.append(
                {
                    "variant": display,
                    "source_variant": row["variant"],
                    "HV": to_float(row["HV_mean"]),
                    "IGD": to_float(row["IGD_mean"]),
                    "CVR": to_float(row["CVR_mean"]),
                    "online_runtime_s": to_float(row["online_runtime_s_mean"]),
                    "physical_evaluations": to_float(row["physical_evaluations_mean"]),
                    "dnn_evaluations": to_float(row["dnn_evaluations_mean"]),
                }
            )
    processed.sort(key=lambda item: VARIANT_ORDER.index(item["variant"]))

    hv = np.array([row["HV"] for row in processed], dtype=float)
    igd_values = np.array([row["IGD"] for row in processed], dtype=float)
    cvr = np.array([row["CVR"] for row in processed], dtype=float)
    runtime = np.array([row["online_runtime_s"] for row in processed], dtype=float)

    components = {
        "HV_norm": minmax_high(hv),
        "IGD_norm": minmax_low(igd_values),
        "CVR_norm": minmax_low(cvr),
        "runtime_norm": minmax_low(runtime),
    }
    weights = {
        "CES": (0.35, 0.25, 0.25, 0.15),
        "CES_quality_first": (0.40, 0.30, 0.20, 0.10),
        "CES_robust_first": (0.30, 0.20, 0.35, 0.15),
        "CES_time_aware": (0.30, 0.20, 0.20, 0.30),
    }

    for idx, row in enumerate(processed):
        row["HV_norm"] = float(components["HV_norm"][idx])
        row["IGD_norm"] = float(components["IGD_norm"][idx])
        row["CVR_norm"] = float(components["CVR_norm"][idx])
        row["runtime_norm"] = float(components["runtime_norm"][idx])
        for name, (w_hv, w_igd, w_cvr, w_time) in weights.items():
            row[name] = float(
                w_hv * row["HV_norm"]
                + w_igd * row["IGD_norm"]
                + w_cvr * row["CVR_norm"]
                + w_time * row["runtime_norm"]
            )

    fields = [
        "variant",
        "source_variant",
        "HV",
        "IGD",
        "CVR",
        "online_runtime_s",
        "physical_evaluations",
        "dnn_evaluations",
        "HV_norm",
        "IGD_norm",
        "CVR_norm",
        "runtime_norm",
        "CES",
        "CES_quality_first",
        "CES_robust_first",
        "CES_time_aware",
    ]
    write_rows(table_dir / "exp6_ablation_with_ces.csv", processed, fields)

    labels = [row["variant"] for row in processed]
    x = np.arange(len(labels))
    width = 0.26
    plt.figure(figsize=(10.5, 5.2))
    plt.bar(x - width, [row["HV"] for row in processed], width=width, label="HV")
    plt.bar(x, [row["IGD"] for row in processed], width=width, label="IGD")
    plt.bar(x + width, [row["CVR"] for row in processed], width=width, label="CVR")
    plt.title("SA-BLEA 消融版本 HV、IGD 与 CVR 对比")
    plt.xlabel("消融版本")
    plt.ylabel("指标值")
    plt.xticks(x, labels, rotation=18, ha="right")
    plt.grid(axis="y", alpha=0.25)
    plt.legend()
    savefig(figure_dir / "fig_ablation_hv_igd_cvr.png")

    plt.figure(figsize=(10.5, 5.2))
    ax1 = plt.gca()
    ax2 = ax1.twinx()
    bars = ax1.bar(x - 0.18, [row["online_runtime_s"] for row in processed], width=0.36, label="在线运行时间", color="#4C78A8")
    ax2.plot(x + 0.18, [row["physical_evaluations"] for row in processed], marker="o", linewidth=2, label="物理评价次数", color="#F58518")
    ax2.plot(x + 0.18, [row["dnn_evaluations"] for row in processed], marker="s", linewidth=2, label="代理评价次数", color="#54A24B")
    ax1.set_title("SA-BLEA 消融版本在线时间与评价次数对比")
    ax1.set_xlabel("消融版本")
    ax1.set_ylabel("在线运行时间（秒）")
    ax2.set_ylabel("评价次数")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=18, ha="right")
    ax1.grid(axis="y", alpha=0.25)
    legend_items = [bars, *ax2.lines]
    ax1.legend(legend_items, [item.get_label() for item in legend_items], loc="upper left")
    savefig(figure_dir / "fig_ablation_online_time_eval_count.png")

    plt.figure(figsize=(9.5, 4.8))
    plt.bar(x, [row["CES"] for row in processed], width=0.55, color="#4C78A8")
    plt.title("SA-BLEA 消融版本 CES 综合指标对比")
    plt.xlabel("消融版本")
    plt.ylabel("CES（越高越好）")
    plt.xticks(x, labels, rotation=18, ha="right")
    plt.ylim(0, max(1.0, max(row["CES"] for row in processed) * 1.12))
    plt.grid(axis="y", alpha=0.25)
    for idx, row in enumerate(processed):
        plt.text(idx, row["CES"] + 0.015, f"{row['CES']:.3f}", ha="center", va="bottom", fontsize=8)
    savefig(figure_dir / "fig_ablation_ces.png")


def process_exp10(input_dir: Path, table_dir: Path, figure_dir: Path) -> None:
    summary_rows = read_rows(input_dir / "outputs/tables/exp10_interval_boundary_multiseed_summary.csv")
    component_rows = read_rows(input_dir / "outputs/tables/exp10_interval_boundary_summary.csv")

    rows = []
    for row in summary_rows:
        rows.append(
            {
                "method": row["method"],
                "E": to_float(row["avg_error_mean"]),
                "E_std": to_float(row["avg_error_std"]),
                "T_online": to_float(row["online_search_s_mean"]),
                "T_online_std": to_float(row["online_search_s_std"]),
                "T_total": to_float(row["total_runtime_s_mean"]),
                "T_total_std": to_float(row["total_runtime_s_std"]),
                "physical_evaluations": to_float(row["physical_evaluations_mean"]),
                "dnn_evaluations": to_float(row["dnn_evaluations_mean"]),
            }
        )

    e_values = np.array([row["E"] for row in rows], dtype=float)
    online_values = np.array([row["T_online"] for row in rows], dtype=float)
    total_values = np.array([row["T_total"] for row in rows], dtype=float)
    e_norm = minmax_high(e_values)
    online_norm = minmax_high(online_values)
    total_norm = minmax_high(total_values)
    ref = next(row for row in rows if row["method"] == "Inner-GA-Physical")
    for idx, row in enumerate(rows):
        row["ETC_online"] = float(0.6 * e_norm[idx] + 0.4 * online_norm[idx])
        row["ETC_total"] = float(0.6 * e_norm[idx] + 0.4 * total_norm[idx])
        row["NETP_online"] = float((row["E"] / max(ref["E"], 1e-12)) * (row["T_online"] / max(ref["T_online"], 1e-12)))
        row["NETP_total"] = float((row["E"] / max(ref["E"], 1e-12)) * (row["T_total"] / max(ref["T_total"], 1e-12)))
        if row["method"] == "Dense-MC":
            row["role_note"] = "近似真值参考；不作为 NETP 分母"
        elif row["method"] == "Inner-GA-Physical":
            row["role_note"] = "NETP 参考方法"
        else:
            row["role_note"] = "边界搜索对比方法"

    fields = [
        "method",
        "E",
        "E_std",
        "T_online",
        "T_online_std",
        "T_total",
        "T_total_std",
        "physical_evaluations",
        "dnn_evaluations",
        "ETC_online",
        "ETC_total",
        "NETP_online",
        "NETP_total",
        "role_note",
    ]
    write_rows(table_dir / "exp10_boundary_with_etc_netp.csv", rows, fields)

    plt.figure(figsize=(7.5, 5.2))
    for row in rows:
        size = 80 if row["method"] != "Dense-MC" else 100
        plt.scatter(row["T_online"], row["E"], s=size, label=row["method"])
        plt.annotate(row["method"], (row["T_online"], row["E"]), xytext=(6, 5), textcoords="offset points", fontsize=8)
    plt.title("区间边界搜索误差—在线时间 Pareto 散点图")
    plt.xlabel("在线搜索时间（秒）")
    plt.ylabel("平均边界相对误差")
    plt.grid(True, alpha=0.3)
    savefig(figure_dir / "fig_boundary_error_time_pareto.png")

    methods = [row["method"] for row in rows]
    x = np.arange(len(methods))
    width = 0.35
    plt.figure(figsize=(9.0, 4.8))
    plt.bar(x - width / 2, [row["ETC_online"] for row in rows], width=width, label="ETC_online")
    plt.bar(x + width / 2, [row["NETP_online"] for row in rows], width=width, label="NETP_online")
    plt.title("区间边界搜索 ETC 与 NETP 对比")
    plt.xlabel("方法")
    plt.ylabel("综合指标值（越低越好）")
    plt.xticks(x, methods, rotation=18, ha="right")
    plt.grid(axis="y", alpha=0.25)
    plt.legend()
    savefig(figure_dir / "fig_boundary_etc_netp.png")

    comp_methods = [row["method"] for row in component_rows]
    comp_labels = [
        ("avg_delay_lower_error", "时延下界误差"),
        ("avg_delay_upper_error", "时延上界误差"),
        ("avg_energy_lower_error", "能耗下界误差"),
        ("avg_energy_upper_error", "能耗上界误差"),
    ]
    x = np.arange(len(comp_methods))
    width = 0.19
    plt.figure(figsize=(10.2, 5.0))
    for idx, (field, label) in enumerate(comp_labels):
        plt.bar(x + (idx - 1.5) * width, [to_float(row[field]) for row in component_rows], width=width, label=label)
    plt.title("区间边界搜索误差分解")
    plt.xlabel("方法")
    plt.ylabel("相对误差")
    plt.xticks(x, comp_methods, rotation=18, ha="right")
    plt.grid(axis="y", alpha=0.25)
    plt.legend(ncol=2)
    savefig(figure_dir / "fig_boundary_error_components.png")

    plt.figure(figsize=(9.0, 4.8))
    plt.bar(x - 0.16, [row["T_online"] for row in rows], width=0.32, label="在线搜索时间")
    plt.bar(x + 0.16, [row["T_total"] for row in rows], width=0.32, label="总运行时间")
    plt.title("区间边界搜索在线时间与总时间对比")
    plt.xlabel("方法")
    plt.ylabel("时间（秒）")
    plt.xticks(x, methods, rotation=18, ha="right")
    plt.grid(axis="y", alpha=0.25)
    plt.legend()
    savefig(figure_dir / "fig_boundary_online_total_time.png")


def parse_assignment(value: str) -> list[int]:
    return [int(item) for item in json.loads(value)]


def norm_values(values: np.ndarray, higher_is_better: bool) -> np.ndarray:
    normalized = minmax_high(values)
    return normalized if higher_is_better else 1.0 - normalized


def process_exp11(input_dir: Path, table_dir: Path, figure_dir: Path, notes: list[str]) -> None:
    representative = read_rows(input_dir / "outputs/tables/exp11_representative_solutions.csv")
    pareto_path = input_dir / "outputs/tables/exp5_nsga2_mec_pareto.csv"
    pareto = read_rows(pareto_path) if pareto_path.exists() else []

    fields = [
        "solution_type",
        "total_delay_s",
        "total_energy_j",
        "total_qos_violation_s",
        "qos_satisfaction_rate",
        "local_ratio",
        "edge_ratio",
        "assignment",
    ]
    plot_rows = [{field: row[field] for field in fields} for row in representative]
    write_rows(table_dir / "representative_plot_data_used.csv", plot_rows, fields)

    if pareto:
        delay = np.array([to_float(row.get("total_delay_s") or row.get("objective_delay")) for row in pareto], dtype=float)
        energy = np.array([to_float(row.get("total_energy_j") or row.get("objective_energy")) for row in pareto], dtype=float)
        qos = np.array([to_float(row.get("qos_satisfaction_rate", 1.0)) for row in pareto], dtype=float)
        penalty = np.array([to_float(row.get("total_qos_violation_s", row.get("objective_penalty", 0.0))) for row in pareto], dtype=float)
        plt.figure(figsize=(7.2, 5.2))
        scatter = plt.scatter(delay, energy, c=qos, s=70 + 55 * minmax_high(penalty), cmap="viridis", edgecolors="black", alpha=0.85)
        for row in representative:
            plt.scatter(to_float(row["total_delay_s"]), to_float(row["total_energy_j"]), s=130, marker="*", edgecolors="black", label=row["solution_type"])
        plt.title("代表性非支配解多维 Pareto 前沿")
        plt.xlabel("系统总时延（秒）")
        plt.ylabel("系统总能耗（焦耳）")
        cbar = plt.colorbar(scatter)
        cbar.set_label("QoS 满足率")
        plt.grid(True, alpha=0.3)
        plt.legend(loc="best")
        savefig(figure_dir / "fig_representative_pareto_multidim.png")
    else:
        notes.append("Exp-11 未找到 Pareto 明细文件，无法生成多维 Pareto 前沿图。")

    labels = [row["solution_type"] for row in representative]
    metric_specs = [
        ("total_delay_s", "时延", False),
        ("total_energy_j", "能耗", False),
        ("total_qos_violation_s", "QoS违反", False),
        ("qos_satisfaction_rate", "QoS满足率", True),
        ("local_ratio", "本地比例", True),
        ("edge_ratio", "边缘比例", True),
    ]
    matrix = []
    for field, _, high in metric_specs:
        values = np.array([to_float(row[field]) for row in representative], dtype=float)
        matrix.append(norm_values(values, high))
    matrix_np = np.array(matrix).T

    plt.figure(figsize=(8.8, 4.8))
    x = np.arange(len(metric_specs))
    for idx, row in enumerate(matrix_np):
        plt.plot(x, row, marker="o", linewidth=2, label=labels[idx])
    plt.title("代表性方案平行坐标图")
    plt.xlabel("归一化指标（仅用于视觉比较）")
    plt.ylabel("归一化值")
    plt.xticks(x, [spec[1] for spec in metric_specs], rotation=15)
    plt.ylim(-0.05, 1.05)
    plt.grid(True, alpha=0.25)
    plt.legend()
    savefig(figure_dir / "fig_representative_parallel_coordinates.png")

    assignments = np.array([parse_assignment(row["assignment"]) for row in representative], dtype=float)
    plt.figure(figsize=(8.8, 3.8))
    image = plt.imshow(assignments, aspect="auto", cmap="Blues", vmin=0, vmax=1)
    plt.title("代表性方案用户卸载决策热力图")
    plt.xlabel("任务编号")
    plt.ylabel("代表性方案")
    plt.xticks(range(assignments.shape[1]), range(assignments.shape[1]))
    plt.yticks(range(len(labels)), labels)
    cbar = plt.colorbar(image)
    cbar.set_label("0=本地执行，1=边缘卸载")
    savefig(figure_dir / "fig_representative_assignment_heatmap_cn.png")

    radar_labels = [spec[1] for spec in metric_specs]
    angles = np.linspace(0, 2 * np.pi, len(radar_labels), endpoint=False)
    closed_angles = np.concatenate([angles, [angles[0]]])
    fig = plt.figure(figsize=(6.8, 6.2))
    ax = fig.add_subplot(111, polar=True)
    for idx, row in enumerate(matrix_np):
        values = np.concatenate([row, [row[0]]])
        ax.plot(closed_angles, values, linewidth=2, label=labels[idx])
        ax.fill(closed_angles, values, alpha=0.12)
    ax.set_title("代表性方案雷达图")
    ax.set_xticks(angles)
    ax.set_xticklabels(radar_labels)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper right", bbox_to_anchor=(1.28, 1.12))
    savefig(figure_dir / "fig_representative_radar.png")


def run_git_status(root: Path) -> str:
    result = subprocess.run(
        ["git", "status", "--short"],
        cwd=root,
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if result.returncode != 0:
        return "git status 未成功，可能原因是 dubious ownership；本脚本未修改 Git 配置。错误信息：\n\n" + result.stderr.strip()
    return result.stdout.strip() or "工作区无短状态输出。"


def write_reports(root: Path, out_dir: Path, generated_tables: list[str], generated_figures: list[str], notes: list[str]) -> None:
    readme = """# SA-BLEA 第五章阶段2A后处理结果

本目录为 SA-BLEA 第五章实验优化阶段2A的后处理输出，仅基于已有 CSV 结果新增指标统计和图表。

本轮没有运行 Exp-6、Exp-8、Exp-10、Exp-11 正式实验，没有覆盖旧 `outputs/tables` 和 `outputs/figures`，所有新增结果均保存在本时间戳目录。

## 目录结构

- `generated_tables/`：新增 CSV 表。
- `generated_figures/`：新增 PNG 图，dpi=300。
- `stage2A_report.md`：后处理报告。
- `missing_data_report.md`：缺失数据说明。
- `figure_insert_recommendation.md`：图表插入建议。
"""
    (out_dir / "README.md").write_text(readme, encoding="utf-8-sig")

    report = f"""# SA-BLEA 第五章实验优化阶段2A后处理报告

## 1. 本轮范围

本轮仅执行基于已有结果的指标统计与图表后处理，不运行正式实验，不重新跑 Exp-6/8/10/11，不覆盖旧结果目录。

## 2. 读取的已有文件

- `outputs/tables/exp8_dnn_prediction_errors.csv`
- `outputs/tables/exp6_ablation_summary.csv`
- `outputs/tables/exp10_interval_boundary_multiseed_summary.csv`
- `outputs/tables/exp10_interval_boundary_summary.csv`
- `outputs/tables/exp11_representative_solutions.csv`
- `outputs/tables/exp11_solution_task_detail.csv`
- `outputs/tables/exp5_nsga2_mec_pareto.csv`
- 参考方案目录：`outputs/plan_sablea_ch5_optimization_20260720_162517/`

## 3. 新增表格

{chr(10).join(f'- `{name}`' for name in generated_tables)}

## 4. 新增图片

{chr(10).join(f'- `{name}`' for name in generated_figures)}

## 5. 关键处理说明

- Exp-8 新增 NRMSE_range、NRMSE_mean 与误差分位数，重点绘制 total_delay_s 与 total_energy_j。
- Exp-6 保持 SA-BLEA 五版本主线，并仅在新表和新图中将 `w/o Adaptive Gin` 映射为 `w/o Adaptive Inner-GA`，未覆盖旧 CSV。
- Exp-6 CES 使用公式：`0.35*norm_high(HV)+0.25*norm_low(IGD)+0.25*norm_low(CVR)+0.15*norm_low(online_runtime_s)`。
- Exp-10 NETP 的参考方法固定为 `Inner-GA-Physical`，Dense-MC 仅作为近似真值参考，不作为 NETP 分母。
- Exp-11 新增图中的归一化指标仅用于视觉比较，不改变表5-7原始数据含义。

## 6. Git 状态

```text
{run_git_status(root)}
```
"""
    (out_dir / "stage2A_report.md").write_text(report, encoding="utf-8-sig")

    note_lines = "\n".join(f"- {note}" for note in notes) if notes else "- 本轮未发现除边界测试集之外的额外缺失项。"
    missing = f"""# 缺失数据与未生成内容说明

## 1. Exp-8 边界测试集误差

现有 `exp8_dnn_prediction_errors.csv` 含逐样本真实值、预测值和绝对误差，但不包含 `sample_region`、`boundary`、`xi` 或类似边界样本标识。因此本轮没有伪造 boundary 测试集，也没有生成边界测试集 MAE/RMSE/NRMSE。

后续若要生成边界测试集误差，需要在增强代理模型 preview 中重新采样并记录样本区域，例如 `global`、`boundary_xi`、`hard_delay`。

## 2. 基础代理模型 vs 增强代理模型对比

本轮不训练增强代理模型，因此没有生成基础代理模型与增强代理模型的正式对比表和图。该内容应进入阶段2B preview。

## 3. 正式实验结果

本目录不是 formal 正式实验结果目录，所有结果均为已有 CSV 的后处理统计与绘图。

## 4. 其他说明

{note_lines}
"""
    (out_dir / "missing_data_report.md").write_text(missing, encoding="utf-8-sig")

    rec = """# 新图插入建议

## 5.2 代理模型全局预测精度验证

- `fig_surrogate_error_percentiles.png`：建议作为表5-2附近的补充图，用于展示时延和能耗误差分位数。
- `fig_surrogate_error_cdf_delay_energy.png`：建议作为代理模型误差 CDF 图，可替换或补充原有误差 CDF。

## 5.4 SA-BLEA 模块消融实验与在线时间开销分析

- `fig_ablation_hv_igd_cvr.png`：建议放在消融表之后，展示五版本核心指标。
- `fig_ablation_online_time_eval_count.png`：建议用于在线开销分析，可补充原运行时间图。
- `fig_ablation_ces.png`：建议作为综合指标辅助图，不建议替代 HV/IGD/CVR 原始指标。

## 5.6 区间边界搜索精度与在线效率分析

- `fig_boundary_error_time_pareto.png`：建议作为新增重点图，说明误差—时间权衡。
- `fig_boundary_etc_netp.png`：建议作为综合指标辅助图，强调 NETP 参考方法为 Inner-GA-Physical。
- `fig_boundary_error_components.png`：建议用于解释上下边界误差来源。
- `fig_boundary_online_total_time.png`：建议用于区分在线搜索时间与总运行时间。

## 5.7 代表性非支配解与工程折中方案分析

- `fig_representative_pareto_multidim.png`：建议补充原时延—能耗散点图，展示 QoS 维度。
- `fig_representative_parallel_coordinates.png`：建议作为工程解释图，说明归一化仅用于视觉比较。
- `fig_representative_assignment_heatmap_cn.png`：建议替换原英文热力图。
- `fig_representative_radar.png`：建议作为代表性方案折中关系的补充图。
"""
    (out_dir / "figure_insert_recommendation.md").write_text(rec, encoding="utf-8-sig")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SA-BLEA Chapter 5 stage 2A post-processing")
    parser.add_argument("--root", default=".")
    parser.add_argument("--timestamp", default=datetime.now().strftime("%Y%m%d_%H%M%S"))
    return parser.parse_args()


def main() -> None:
    setup_matplotlib()
    args = parse_args()
    root = Path(args.root).resolve()
    out_dir = root / "outputs" / f"postprocess_sablea_ch5_stage2A_{args.timestamp}"
    table_dir = out_dir / "generated_tables"
    figure_dir = out_dir / "generated_figures"
    table_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    notes: list[str] = []
    process_exp8(root, table_dir, figure_dir, notes)
    process_exp6(root, table_dir, figure_dir)
    process_exp10(root, table_dir, figure_dir)
    process_exp11(root, table_dir, figure_dir, notes)

    generated_tables = sorted(path.name for path in table_dir.glob("*.csv"))
    generated_figures = sorted(path.name for path in figure_dir.glob("*.png"))
    write_reports(root, out_dir, generated_tables, generated_figures, notes)

    print(out_dir)
    print("tables:", ", ".join(generated_tables))
    print("figures:", ", ".join(generated_figures))


if __name__ == "__main__":
    main()
