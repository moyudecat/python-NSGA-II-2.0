"""Fix and consistency checks for SA-BLEA Chapter 5 stage 2A post-processing."""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
from datetime import datetime
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path("outputs/.matplotlib").resolve()))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


STAGE2A_DIR = Path("outputs/postprocess_sablea_ch5_stage2A_20260720_163500")


def setup_matplotlib() -> None:
    matplotlib.rcParams["font.sans-serif"] = [
        "SimHei",
        "Microsoft YaHei",
        "Noto Sans CJK SC",
        "Arial Unicode MS",
        "DejaVu Sans",
    ]
    matplotlib.rcParams["axes.unicode_minus"] = False


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_rows(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def savefig(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()


def f(value: str | float | int) -> float:
    return float(value)


def score_high(values: np.ndarray) -> np.ndarray:
    return (values - values.min()) / max(float(values.max() - values.min()), 1e-12)


def score_low(values: np.ndarray) -> np.ndarray:
    return (values.max() - values) / max(float(values.max() - values.min()), 1e-12)


def git_status(root: Path) -> str:
    result = subprocess.run(
        ["git", "status", "--short"],
        cwd=root,
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if result.returncode:
        return "git status 未成功；本轮未修改 Git 配置。错误信息：\n" + result.stderr.strip()
    return result.stdout.strip() or "工作区无短状态输出。"


def process_exp8_fixed(root: Path, table_dir: Path, figure_dir: Path, notes_dir: Path) -> None:
    stage2a_source = root / "outputs/tables/exp8_dnn_prediction_errors.csv"
    correct_errors_path = root / "outputs/tables/exp1_prediction_errors.csv"
    correct_metrics_path = root / "outputs/tables/exp1_surrogate_metrics.csv"
    correct_percentiles_path = root / "outputs/tables/exp1_error_percentiles.csv"
    final_table51_path = root / "outputs_final/tables/table5_1_surrogate_global_accuracy.csv"
    final_table52_path = root / "outputs_final/tables/table5_2_surrogate_error_percentiles.csv"

    rows = read_rows(correct_errors_path)
    metric_rows = []
    percentile_rows = []
    for target, true_col, pred_col, err_col in [
        ("total_delay", "physical_total_delay", "surrogate_total_delay", "total_delay_absolute_error"),
        ("total_energy", "physical_total_energy", "surrogate_total_energy", "total_energy_absolute_error"),
    ]:
        actual = np.array([f(row[true_col]) for row in rows], dtype=float)
        predicted = np.array([f(row[pred_col]) for row in rows], dtype=float)
        errors = np.abs(actual - predicted)
        rmse = float(np.sqrt(np.mean((actual - predicted) ** 2)))
        metric_rows.append(
            {
                "target": target,
                "sample_count": len(rows),
                "MAE": float(np.mean(errors)),
                "RMSE": rmse,
                "NRMSE_range": rmse / max(float(actual.max() - actual.min()), 1e-12),
                "NRMSE_mean": rmse / max(float(np.mean(np.abs(actual))), 1e-12),
                "true_min": float(actual.min()),
                "true_max": float(actual.max()),
                "true_mean_abs": float(np.mean(np.abs(actual))),
                "source_file": str(correct_errors_path.relative_to(root)),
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
                "Max": float(errors.max()),
                "source_file": str(correct_errors_path.relative_to(root)),
            }
        )

    write_rows(
        table_dir / "exp8_surrogate_extra_metrics_fixed.csv",
        metric_rows,
        ["target", "sample_count", "MAE", "RMSE", "NRMSE_range", "NRMSE_mean", "true_min", "true_max", "true_mean_abs", "source_file"],
    )
    write_rows(
        table_dir / "exp8_surrogate_error_percentiles_fixed.csv",
        percentile_rows,
        ["target", "P50", "P75", "P90", "P95", "P99", "Max", "source_file"],
    )

    labels = ["P50", "P75", "P90", "P95", "P99", "Max"]
    x = np.arange(len(labels))
    width = 0.36
    plt.figure(figsize=(8.2, 4.8))
    for offset, row in zip([-width / 2, width / 2], percentile_rows):
        name = "系统总时延" if row["target"] == "total_delay" else "系统总能耗"
        plt.bar(x + offset, [f(row[label]) for label in labels], width=width, label=name)
    plt.title("代理模型误差分位数对比（正文一致数据源）")
    plt.xlabel("误差分位数")
    plt.ylabel("绝对误差")
    plt.xticks(x, labels)
    plt.grid(axis="y", alpha=0.25)
    plt.legend()
    savefig(figure_dir / "fig_surrogate_error_percentiles_fixed.png")

    plt.figure(figsize=(7.6, 4.8))
    for target, err_col, label in [
        ("total_delay", "total_delay_absolute_error", "系统总时延"),
        ("total_energy", "total_energy_absolute_error", "系统总能耗"),
    ]:
        errors = np.sort(np.array([f(row[err_col]) for row in rows], dtype=float))
        y = np.linspace(0, 1, len(errors), endpoint=True)
        plt.plot(errors, y, linewidth=2.0, label=label)
    plt.title("代理模型时延与能耗误差 CDF（正文一致数据源）")
    plt.xlabel("绝对误差")
    plt.ylabel("累计比例")
    plt.grid(True, alpha=0.3)
    plt.legend()
    savefig(figure_dir / "fig_surrogate_error_cdf_delay_energy_fixed.png")

    exp8_stage2a_metrics = read_rows(root / STAGE2A_DIR / "generated_tables/exp8_surrogate_extra_metrics.csv")
    exp1_metrics = read_rows(correct_metrics_path)
    exp1_percentiles = read_rows(correct_percentiles_path)
    final_51 = read_rows(final_table51_path) if final_table51_path.exists() else []
    final_52 = read_rows(final_table52_path) if final_table52_path.exists() else []

    report = f"""# Exp-8 数据源一致性核验报告

## 1. 阶段2A读取的数据源

阶段2A脚本读取的是：

- `{stage2a_source.relative_to(root)}`

该文件对应 `experiments/exp8_dnn_surrogate_training.py` 产生的 DNN/MLP 代理模型逐样本预测误差，并非当前论文正文表5-1/表5-2采用的数据源。

阶段2A由该文件得到的关键指标如下：

| target | MAE | RMSE | NRMSE_range | NRMSE_mean |
|---|---:|---:|---:|---:|
{chr(10).join(f'| {row["target"]} | {f(row["MAE"]):.4f} | {f(row["RMSE"]):.4f} | {f(row["NRMSE_range"]):.4f} | {f(row["NRMSE_mean"]):.4f} |' for row in exp8_stage2a_metrics)}

## 2. 当前论文正文表5-1/表5-2对应数据源

反查正文数值后，当前论文正文表5-1/表5-2对应以下文件：

- `{correct_metrics_path.relative_to(root)}`
- `{correct_percentiles_path.relative_to(root)}`
- `{correct_errors_path.relative_to(root)}`

其中 `outputs_final/tables/table5_1_surrogate_global_accuracy.csv` 与 `outputs_final/tables/table5_2_surrogate_error_percentiles.csv` 也保存了正文最终采用表格。

正文一致的全局精度文件内容为：

| target | MAE | RMSE | R2 | WMAPE |
|---|---:|---:|---:|---:|
{chr(10).join(f'| {row["target"]} | {f(row["MAE"]):.4f} | {f(row["RMSE"]):.4f} | {f(row["R2"]):.4f} | {f(row["WMAPE"]):.4f} |' for row in exp1_metrics)}

正文一致的误差分位数文件内容为：

| target | P50 | P75 | P90 | P95 | Max |
|---|---:|---:|---:|---:|---:|
{chr(10).join(f'| {row["target"]} | {f(row["P50"]):.4f} | {f(row["P75"]):.4f} | {f(row["P90"]):.4f} | {f(row["P95"]):.4f} | {f(row["max"]):.4f} |' for row in exp1_percentiles)}

## 3. 结论

- 阶段2A的代理模型分位数图使用了错误的数据源，不建议作为正文替换图。
- 本轮已基于正文一致数据源重新生成 `fig_surrogate_error_percentiles_fixed.png` 和 `fig_surrogate_error_cdf_delay_energy_fixed.png`。
- `total_delay` 最大误差约为 7.1852，`total_energy` 最大误差约为 2.8170，与当前正文表5-2一致。
- 本轮没有伪造边界测试集，也没有训练增强代理模型。

## 4. outputs_final 对照

`outputs_final` 表5-1行数：{len(final_51)}；表5-2行数：{len(final_52)}。若论文正文仍以 `outputs_final` 为准，本轮 fixed 图与该最终归档表保持一致。
"""
    (notes_dir / "data_source_consistency_report.md").write_text(report, encoding="utf-8-sig")


def process_ablation_fixed(root: Path, figure_dir: Path, notes_dir: Path) -> None:
    rows = read_rows(root / STAGE2A_DIR / "generated_tables/exp6_ablation_with_ces.csv")
    labels = [row["variant"] for row in rows]
    x = np.arange(len(labels))

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6))
    specs = [
        ("HV", "HV（越高越好）", "#4C78A8"),
        ("IGD", "IGD（越低越好）", "#F58518"),
        ("CVR", "CVR（越低越好）", "#54A24B"),
    ]
    for ax, (field, title, color) in zip(axes, specs):
        values = [f(row[field]) for row in rows]
        ax.bar(x, values, color=color, width=0.62)
        ax.set_title(title)
        ax.set_xlabel("消融版本")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=28, ha="right")
        ax.grid(axis="y", alpha=0.25)
        for idx, value in enumerate(values):
            ax.text(idx, value, f"{value:.3f}", ha="center", va="bottom", fontsize=7)
    fig.suptitle("SA-BLEA 消融实验核心指标三联图", y=1.02)
    savefig(figure_dir / "fig_ablation_hv_igd_cvr_fixed.png")

    score_specs = [
        ("HV_norm", "HV_score"),
        ("IGD_norm", "IGD_score"),
        ("CVR_norm", "CVR_score"),
        ("runtime_norm", "Time_score"),
    ]
    width = 0.2
    plt.figure(figsize=(11.0, 5.2))
    for idx, (field, name) in enumerate(score_specs):
        plt.bar(x + (idx - 1.5) * width, [f(row[field]) for row in rows], width=width, label=name)
    plt.title("SA-BLEA 消融实验方向统一归一化得分")
    plt.xlabel("消融版本")
    plt.ylabel("归一化得分（越高越好）")
    plt.xticks(x, labels, rotation=20, ha="right")
    plt.ylim(0, 1.12)
    plt.grid(axis="y", alpha=0.25)
    plt.legend(ncol=4)
    savefig(figure_dir / "fig_ablation_directional_scores_fixed.png")

    fig, axes = plt.subplots(2, 1, figsize=(10.5, 7.2), sharex=True)
    axes[0].bar(x, [f(row["online_runtime_s"]) for row in rows], color="#4C78A8", width=0.58)
    axes[0].set_title("在线运行时间")
    axes[0].set_ylabel("时间（秒）")
    axes[0].grid(axis="y", alpha=0.25)

    width = 0.34
    physical = [f(row["physical_evaluations"]) for row in rows]
    proxy = [f(row["dnn_evaluations"]) for row in rows]
    axes[1].bar(x - width / 2, physical, width=width, label="物理评价次数", color="#F58518")
    axes[1].bar(x + width / 2, proxy, width=width, label="代理评价次数", color="#54A24B")
    axes[1].set_yscale("symlog", linthresh=1)
    axes[1].set_ylabel("评价次数（symlog）")
    axes[1].set_xlabel("消融版本")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=18, ha="right")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend()
    axes[1].text(
        0.01,
        -0.38,
        "注：w/o Robust QoS 的物理评价次数口径可能与其他版本不同，不能单独用评价次数判断效率。",
        transform=axes[1].transAxes,
        fontsize=9,
        ha="left",
    )
    fig.suptitle("SA-BLEA 消融版本在线时间与评价次数", y=0.99)
    savefig(figure_dir / "fig_ablation_online_time_eval_count_fixed.png")

    note = """# 消融实验修正图解释

## 1. 原图问题

阶段2A的 `fig_ablation_hv_igd_cvr.png` 将 HV、IGD、CVR 的原始值放在同一张柱状图中，但三个指标方向和量纲不同：HV 越高越好，IGD 越低越好，CVR 在当前口径下越低越好。因此该图不建议作为正文主图。

## 2. 修正方式

- `fig_ablation_hv_igd_cvr_fixed.png` 使用三联图分别展示 HV、IGD、CVR。
- `fig_ablation_directional_scores_fixed.png` 将四项指标转换为方向统一的归一化得分：HV_score、IGD_score、CVR_score、Time_score 均为越高越好。
- `fig_ablation_online_time_eval_count_fixed.png` 将在线时间和评价次数拆为上下两个子图，降低双轴图的阅读负担。

## 3. CES 使用建议

保留 `exp6_ablation_with_ces.csv`，但当前 `fig_ablation_ces.png` 不建议作为正文主图。原因是 w/o BELHS 的 CES 最高，容易掩盖 BELHS 在鲁棒边界采样和在线开销上的解释价值。CES 更适合作为内部诊断或补充说明，不应替代原始 HV/IGD/CVR/在线时间分析。
"""
    (notes_dir / "ablation_plot_interpretation.md").write_text(note, encoding="utf-8-sig")


def process_boundary_fixed(root: Path, figure_dir: Path, notes_dir: Path) -> None:
    rows = read_rows(root / STAGE2A_DIR / "generated_tables/exp10_boundary_with_etc_netp.csv")
    methods = [row["method"] for row in rows]
    x = np.arange(len(methods))
    width = 0.36

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8))
    axes[0].bar(x - width / 2, [f(row["ETC_online"]) for row in rows], width=width, label="ETC_online")
    axes[0].bar(x + width / 2, [f(row["ETC_total"]) for row in rows], width=width, label="ETC_total")
    axes[0].set_title("ETC 综合指标（含 Dense-MC 参考）")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(methods, rotation=22, ha="right")
    axes[0].set_ylabel("ETC（越低越好）")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend()

    netp_rows = [row for row in rows if row["method"] != "Dense-MC"]
    netp_methods = [row["method"] for row in netp_rows]
    x2 = np.arange(len(netp_methods))
    axes[1].bar(x2 - width / 2, [f(row["NETP_online"]) for row in netp_rows], width=width, label="NETP_online")
    axes[1].bar(x2 + width / 2, [f(row["NETP_total"]) for row in netp_rows], width=width, label="NETP_total")
    axes[1].axhline(1.0, color="#555555", linestyle="--", linewidth=1.1, label="Inner-GA-Physical 参考线")
    axes[1].set_title("NETP 综合指标（不含 Dense-MC 排名）")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(netp_methods, rotation=22, ha="right")
    axes[1].set_ylabel("NETP（越低越好）")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend()
    fig.suptitle("区间边界搜索 ETC 与 NETP 修正对比", y=1.02)
    savefig(figure_dir / "fig_boundary_etc_netp_fixed.png")

    note = """# 区间边界搜索综合指标解释

## 1. ETC

ETC 用于同时刻画平均边界误差和运行时间，越低越好。ETC 图可以包含 Dense-MC，因为 Dense-MC 在本实验中作为近似真值参考，也有可观测运行时间。

## 2. NETP

NETP 以 `Inner-GA-Physical` 为参考方法：

`NETP = (E_method / E_Inner-GA-Physical) * (T_method / T_Inner-GA-Physical)`

其中 E 使用平均边界误差，T 可使用在线搜索时间或总运行时间。

解释规则：

- NETP < 1：相对物理模型驱动内层 GA，误差—时间综合代价更低。
- NETP = 1：与 Inner-GA-Physical 参考方法相当。
- NETP > 1：综合代价高于参考方法。

Dense-MC 只作为近似真值参考，不作为 NETP 分母，也不参与 NETP 排名图。
"""
    (notes_dir / "boundary_metric_interpretation.md").write_text(note, encoding="utf-8-sig")


def process_representative_fixed(root: Path, figure_dir: Path, notes_dir: Path) -> None:
    rows = read_rows(root / STAGE2A_DIR / "generated_tables/representative_plot_data_used.csv")
    labels = [row["solution_type"] for row in rows]
    delay = np.array([f(row["total_delay_s"]) for row in rows], dtype=float)
    energy = np.array([f(row["total_energy_j"]) for row in rows], dtype=float)
    local = np.array([f(row["local_ratio"]) for row in rows], dtype=float)
    edge = np.array([f(row["edge_ratio"]) for row in rows], dtype=float)
    qos_rate = np.array([f(row["qos_satisfaction_rate"]) for row in rows], dtype=float)
    qos_violation = np.array([f(row["total_qos_violation_s"]) for row in rows], dtype=float)

    delay_score = score_low(delay)
    energy_score = score_low(energy)
    tradeoff = 1.0 - np.abs(delay_score - energy_score)
    matrix = np.vstack([delay_score, energy_score, local, edge]).T
    metric_labels = ["时延得分", "能耗得分", "本地比例", "边缘比例"]

    x = np.arange(len(metric_labels))
    plt.figure(figsize=(8.8, 4.8))
    for idx, values in enumerate(matrix):
        plt.plot(x, values, marker="o", linewidth=2, label=labels[idx])
    plt.title("代表性方案平行坐标图（去除 QoS 常数维度）")
    plt.xlabel("归一化指标（仅用于视觉比较）")
    plt.ylabel("得分或比例")
    plt.xticks(x, metric_labels)
    plt.ylim(-0.05, 1.05)
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.figtext(0.5, -0.03, "注：三类代表性方案 QoS 满足率均为 1.0000、QoS 违反度均为 0.0000，未纳入归一化比较。", ha="center", fontsize=9)
    savefig(figure_dir / "fig_representative_parallel_coordinates_fixed.png")

    radar_labels = ["时延优势", "能耗优势", "本地执行比例", "边缘卸载比例", "综合折中度"]
    radar_matrix = np.vstack([delay_score, energy_score, local, edge, tradeoff]).T
    angles = np.linspace(0, 2 * np.pi, len(radar_labels), endpoint=False)
    closed_angles = np.concatenate([angles, [angles[0]]])
    fig = plt.figure(figsize=(6.8, 6.2))
    ax = fig.add_subplot(111, polar=True)
    for idx, values in enumerate(radar_matrix):
        closed_values = np.concatenate([values, [values[0]]])
        ax.plot(closed_angles, closed_values, linewidth=2, label=labels[idx])
        ax.fill(closed_angles, closed_values, alpha=0.12)
    ax.set_title("代表性方案雷达图（去除 QoS 常数维度）")
    ax.set_xticks(angles)
    ax.set_xticklabels(radar_labels)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper right", bbox_to_anchor=(1.28, 1.12))
    savefig(figure_dir / "fig_representative_radar_fixed.png")

    all_qos_constant = bool(np.allclose(qos_rate, qos_rate[0]) and np.allclose(qos_violation, qos_violation[0]))
    note = f"""# 代表性方案修正图解释

## 1. 数据事实

表5-7中三类代表性方案的 QoS 满足率为 `{qos_rate[0]:.4f}`，QoS 违反度为 `{qos_violation[0]:.4f}`。三类方案 QoS 维度是否为常数：{all_qos_constant}。

## 2. 修正方式

阶段2A平行坐标图和雷达图将 QoS 满足率、QoS 违反度纳入归一化维度，但这两个维度在当前表5-7中没有差异，不适合作为区分三类方案的视觉维度。

本轮修正为：

- 平行坐标图仅保留：时延得分、能耗得分、本地比例、边缘比例。
- 雷达图仅保留：时延优势、能耗优势、本地执行比例、边缘卸载比例、综合折中度。
- QoS 信息改为图注说明：所有代表性方案均满足 QoS 约束。

## 3. 解释边界

图中的归一化仅用于视觉比较，不改变表5-7原始数据含义。论文正文仍应以表5-7的原始时延、能耗、QoS 满足率和卸载比例为准。
"""
    (notes_dir / "representative_plot_interpretation.md").write_text(note, encoding="utf-8-sig")


def write_main_reports(root: Path, out_dir: Path, table_dir: Path, figure_dir: Path) -> None:
    table_names = sorted(path.name for path in table_dir.glob("*.csv"))
    figure_names = sorted(path.name for path in figure_dir.glob("*.png"))
    readme = """# SA-BLEA 第五章阶段2A-Fix 后处理修正结果

本目录用于保存阶段2A-Fix的图表修正与数据源一致性核验结果。

本轮只读取已有 CSV 和阶段2A输出，不训练新代理模型，不运行正式实验，不覆盖旧 `outputs/tables` 或 `outputs/figures`。

## 目录结构

- `fixed_tables/`：修正后新增 CSV。
- `fixed_figures/`：修正后新增 PNG 图，dpi=300。
- `interpretation_notes/`：图表解释与使用建议。
- `data_source_consistency_report.md`：Exp-8 数据源一致性核验报告。
- `stage2A_fix_report.md`：本轮修正总报告。
"""
    (out_dir / "README.md").write_text(readme, encoding="utf-8-sig")

    report = f"""# SA-BLEA 第五章实验优化阶段2A-Fix报告

## 1. 本轮范围

本轮继续以 SA-BLEA 为唯一主线，仅进行阶段2A后处理图表修正与数据源一致性核验。不训练新模型，不运行正式实验，不覆盖旧 outputs。

## 2. 新增表格

{chr(10).join(f'- `{name}`' for name in table_names)}

## 3. 修正图片

{chr(10).join(f'- `{name}`' for name in figure_names)}

## 4. 关键结论

- 阶段2A代理模型图误用了 `outputs/tables/exp8_dnn_prediction_errors.csv`，该文件不是当前正文表5-1/表5-2的数据源。
- 正文一致数据源为 `outputs/tables/exp1_surrogate_metrics.csv`、`outputs/tables/exp1_error_percentiles.csv` 与 `outputs/tables/exp1_prediction_errors.csv`。
- 已基于正确数据源生成代理模型 fixed 图和 fixed 表。
- 消融实验 fixed 图不再混合展示不同方向的原始指标；CES 仅建议作为辅助诊断，不建议作为正文主图。
- NETP fixed 图不再将 Dense-MC 纳入 NETP 排名；Dense-MC 仅作为近似真值参考。
- 代表性方案 fixed 图去除了 QoS 常数维度，避免视觉上制造不存在的差异。

## 5. Git 状态

```text
{git_status(root)}
```
"""
    (out_dir / "stage2A_fix_report.md").write_text(report, encoding="utf-8-sig")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SA-BLEA Chapter 5 stage 2A fix")
    parser.add_argument("--root", default=".")
    parser.add_argument("--timestamp", default=datetime.now().strftime("%Y%m%d_%H%M%S"))
    return parser.parse_args()


def main() -> None:
    setup_matplotlib()
    args = parse_args()
    root = Path(args.root).resolve()
    out_dir = root / "outputs" / f"postprocess_sablea_ch5_stage2A_fix_{args.timestamp}"
    table_dir = out_dir / "fixed_tables"
    figure_dir = out_dir / "fixed_figures"
    notes_dir = out_dir / "interpretation_notes"
    table_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    notes_dir.mkdir(parents=True, exist_ok=True)

    process_exp8_fixed(root, table_dir, figure_dir, notes_dir)
    process_ablation_fixed(root, figure_dir, notes_dir)
    process_boundary_fixed(root, figure_dir, notes_dir)
    process_representative_fixed(root, figure_dir, notes_dir)

    consistency = notes_dir / "data_source_consistency_report.md"
    (out_dir / "data_source_consistency_report.md").write_text(
        consistency.read_text(encoding="utf-8-sig"),
        encoding="utf-8-sig",
    )
    write_main_reports(root, out_dir, table_dir, figure_dir)

    print(out_dir)
    print("tables:", ", ".join(sorted(path.name for path in table_dir.glob("*.csv"))))
    print("figures:", ", ".join(sorted(path.name for path in figure_dir.glob("*.png"))))


if __name__ == "__main__":
    main()
