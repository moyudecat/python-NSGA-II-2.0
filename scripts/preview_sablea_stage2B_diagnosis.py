"""Diagnose T08 instability and preview fixed safe surrogate configs.

Preview only. This script does not run SA-BLEA, does not run formal
experiments, and writes only to a timestamped diagnosis directory.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", str(Path("outputs/.matplotlib").resolve()))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.preview_sablea_stage2B_stability import BASE_CONFIG, T08_CONFIG  # noqa: E402
from scripts.preview_sablea_stage2B_surrogate import (  # noqa: E402
    PreviewSurrogate,
    TrialConfig,
    evaluate_model,
    identify_hard_samples,
    make_rows,
    savefig,
    setup_matplotlib,
    target_weights,
)
from src.problem import SchedulingProblem  # noqa: E402


STABILITY_DIR = Path("outputs/preview_sablea_stage2B_stability_20260720_172950")
SAFE_CONFIGS = [
    replace(T08_CONFIG, trial_id="T08", model_version="T08", boundary_ratio=0.7, boundary_weight=3.0, hard_delay_weight=4.0, hard_energy_weight=2.0),
    replace(T08_CONFIG, trial_id="Safe-T01", model_version="Safe-T01", boundary_ratio=0.3, boundary_weight=1.5, hard_delay_weight=2.0, hard_energy_weight=1.5),
    replace(T08_CONFIG, trial_id="Safe-T02", model_version="Safe-T02", boundary_ratio=0.5, boundary_weight=1.5, hard_delay_weight=2.0, hard_energy_weight=1.5),
    replace(T08_CONFIG, trial_id="Safe-T03", model_version="Safe-T03", boundary_ratio=0.5, boundary_weight=2.0, hard_delay_weight=2.0, hard_energy_weight=1.5),
    replace(T08_CONFIG, trial_id="Safe-T04", model_version="Safe-T04", boundary_ratio=0.5, boundary_weight=2.0, hard_delay_weight=3.0, hard_energy_weight=1.5),
    replace(T08_CONFIG, trial_id="Safe-T05", model_version="Safe-T05", boundary_ratio=0.3, boundary_weight=2.0, hard_delay_weight=3.0, hard_energy_weight=1.5),
    replace(T08_CONFIG, trial_id="Safe-T06", model_version="Safe-T06", boundary_ratio=0.5, boundary_weight=2.0, hard_delay_weight=2.0, hard_energy_weight=2.0),
]

RESULT_FIELDS = [
    "seed",
    "config_id",
    "model_version",
    "boundary_ratio",
    "boundary_weight",
    "hard_delay_weight",
    "hard_energy_weight",
    "train_boundary_count",
    "train_hard_delay_count",
    "train_hard_energy_count",
    "global_total_delay_MAE",
    "global_total_delay_RMSE",
    "global_total_delay_WMAPE",
    "global_total_delay_NRMSE",
    "boundary_total_delay_MAE",
    "boundary_total_delay_RMSE",
    "boundary_total_delay_WMAPE",
    "boundary_total_delay_NRMSE",
    "boundary_total_delay_P90",
    "boundary_total_delay_P95",
    "boundary_total_delay_P99",
    "boundary_total_delay_Max",
    "global_total_energy_MAE",
    "global_total_energy_RMSE",
    "global_total_energy_WMAPE",
    "global_total_energy_NRMSE",
    "boundary_total_energy_MAE",
    "boundary_total_energy_RMSE",
    "boundary_total_energy_WMAPE",
    "boundary_total_energy_NRMSE",
]

IMPROVEMENT_FIELDS = [
    "config_id",
    "seed_count",
    "wmape_better_seed_count",
    "rmse_better_seed_count",
    "mean_boundary_delay_wmape_improvement_rate",
    "std_boundary_delay_wmape_improvement_rate",
    "mean_boundary_delay_rmse_improvement_rate",
    "std_boundary_delay_rmse_improvement_rate",
    "mean_global_delay_wmape_change_rate",
    "mean_boundary_energy_wmape_change_rate",
    "worst_boundary_delay_wmape_degradation_rate",
    "obvious_global_delay_worsening_seed_count",
    "obvious_energy_worsening_seed_count",
    "passes_fixed_selection_standard",
]


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_rows(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def run_git_status(root: Path) -> str:
    result = subprocess.run(["git", "status", "--short"], cwd=root, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if result.returncode:
        return "git status 未成功；本脚本未修改 Git 配置。错误信息：\n" + result.stderr.strip()
    return result.stdout.strip() or "工作区无短状态输出。"


def train_predict(
    problem: SchedulingProblem,
    config: TrialConfig,
    train_rows: list[dict[str, Any]],
    global_test_rows: list[dict[str, Any]],
    boundary_test_rows: list[dict[str, Any]],
    seed: int,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    weights = target_weights(train_rows, config)
    if config.trial_id == "Base":
        random_state = seed * 100
        fit_seed = seed + 9000
    elif config.trial_id == "T08":
        random_state = seed * 100 + 8
        fit_seed = seed + 9000
    else:
        random_state = seed * 1000 + sum(ord(ch) for ch in config.trial_id)
        fit_seed = seed + 7000 + sum(ord(ch) for ch in config.trial_id)
    surrogate = PreviewSurrogate(
        problem,
        config.hidden_layers,
        config.learning_rate,
        config.epochs,
        random_state=random_state,
        use_region_features=config.use_region_features,
    )
    surrogate.fit(train_rows, weights, np.random.default_rng(fit_seed))
    metrics, predictions = evaluate_model(surrogate, global_test_rows, boundary_test_rows)
    row = {
        "seed": seed,
        "config_id": config.trial_id,
        "model_version": config.model_version,
        "boundary_ratio": config.boundary_ratio,
        "boundary_weight": config.boundary_weight,
        "hard_delay_weight": config.hard_delay_weight,
        "hard_energy_weight": config.hard_energy_weight,
        "train_boundary_count": sum(1 for row in train_rows if row["region"] == "boundary_xi"),
        "train_hard_delay_count": sum(1 for row in train_rows if row["is_hard_delay"]),
        "train_hard_energy_count": sum(1 for row in train_rows if row["is_hard_energy"]),
        **metrics,
    }
    return row, predictions


def segment_diagnostics(
    seed: int,
    boundary_rows: list[dict[str, Any]],
    base_pred: dict[str, np.ndarray],
    t08_pred: dict[str, np.ndarray],
    success: bool,
) -> list[dict[str, Any]]:
    actual = t08_pred["boundary_actual"]
    xi = np.array([row["xi"] for row in boundary_rows], dtype=float)
    abs_xi_max = np.max(np.abs(xi), axis=1)
    delay = actual[:, 0]
    energy = actual[:, 1]
    base_err = np.abs(actual - base_pred["boundary_pred"])
    t08_err = np.abs(actual - t08_pred["boundary_pred"])
    delay_p75 = float(np.percentile(delay, 75))
    xi_p75 = float(np.percentile(abs_xi_max, 75))
    energy_delay_ratio = energy / np.maximum(delay, 1e-12)
    conflict_p75 = float(np.percentile(energy_delay_ratio, 75))
    masks = {
        "all_boundary": np.ones(len(delay), dtype=bool),
        "high_total_delay_p75": delay >= delay_p75,
        "high_abs_xi_p75": abs_xi_max >= xi_p75,
        "energy_delay_conflict_p75": energy_delay_ratio >= conflict_p75,
    }
    rows = []
    for segment, mask in masks.items():
        if not np.any(mask):
            continue
        base_delay_wmape = float(base_err[mask, 0].sum() / max(float(np.abs(actual[mask, 0]).sum()), 1e-12))
        t08_delay_wmape = float(t08_err[mask, 0].sum() / max(float(np.abs(actual[mask, 0]).sum()), 1e-12))
        base_energy_wmape = float(base_err[mask, 1].sum() / max(float(np.abs(actual[mask, 1]).sum()), 1e-12))
        t08_energy_wmape = float(t08_err[mask, 1].sum() / max(float(np.abs(actual[mask, 1]).sum()), 1e-12))
        rows.append(
            {
                "seed": seed,
                "t08_success": success,
                "segment": segment,
                "sample_count": int(mask.sum()),
                "delay_mean": float(np.mean(delay[mask])),
                "delay_p90": float(np.percentile(delay[mask], 90)),
                "abs_xi_max_mean": float(np.mean(abs_xi_max[mask])),
                "abs_xi_max_p90": float(np.percentile(abs_xi_max[mask], 90)),
                "base_delay_wmape": base_delay_wmape,
                "t08_delay_wmape": t08_delay_wmape,
                "delay_wmape_improvement": (base_delay_wmape - t08_delay_wmape) / max(base_delay_wmape, 1e-12),
                "base_energy_wmape": base_energy_wmape,
                "t08_energy_wmape": t08_energy_wmape,
                "energy_wmape_change": (t08_energy_wmape - base_energy_wmape) / max(base_energy_wmape, 1e-12),
            }
        )
    return rows


def mean_std(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    metric_fields = [field for field in RESULT_FIELDS if field.startswith(("global_", "boundary_"))]
    output = []
    for config_id in ["Base", "T08", "Safe-T01", "Safe-T02", "Safe-T03", "Safe-T04", "Safe-T05", "Safe-T06"]:
        config_rows = [row for row in rows if row["config_id"] == config_id]
        if not config_rows:
            continue
        result: dict[str, Any] = {"config_id": config_id, "seed_count": len(config_rows)}
        for field in metric_fields:
            values = np.array([float(row[field]) for row in config_rows], dtype=float)
            result[f"{field}_mean"] = float(np.mean(values))
            result[f"{field}_std"] = float(np.std(values, ddof=0))
            result[f"{field}_mean_std"] = f"{float(np.mean(values)):.6f} ± {float(np.std(values, ddof=0)):.6f}"
        output.append(result)
    return output


def improvement_summary(rows: list[dict[str, Any]], seeds: list[int]) -> list[dict[str, Any]]:
    output = []
    for config_id in ["T08", "Safe-T01", "Safe-T02", "Safe-T03", "Safe-T04", "Safe-T05", "Safe-T06"]:
        wmape_improvements = []
        rmse_improvements = []
        global_delay_changes = []
        energy_changes = []
        better_wmape = 0
        better_rmse = 0
        obvious_global = 0
        obvious_energy = 0
        worst_degradation = 0.0
        for seed in seeds:
            base = next(row for row in rows if row["seed"] == seed and row["config_id"] == "Base")
            candidate = next(row for row in rows if row["seed"] == seed and row["config_id"] == config_id)
            base_wmape = float(base["boundary_total_delay_WMAPE"])
            candidate_wmape = float(candidate["boundary_total_delay_WMAPE"])
            wmape_improvement = (base_wmape - candidate_wmape) / max(base_wmape, 1e-12)
            rmse_improvement = (
                float(base["boundary_total_delay_RMSE"]) - float(candidate["boundary_total_delay_RMSE"])
            ) / max(float(base["boundary_total_delay_RMSE"]), 1e-12)
            global_change = (
                float(candidate["global_total_delay_WMAPE"]) - float(base["global_total_delay_WMAPE"])
            ) / max(float(base["global_total_delay_WMAPE"]), 1e-12)
            energy_change = (
                float(candidate["boundary_total_energy_WMAPE"]) - float(base["boundary_total_energy_WMAPE"])
            ) / max(float(base["boundary_total_energy_WMAPE"]), 1e-12)
            wmape_improvements.append(wmape_improvement)
            rmse_improvements.append(rmse_improvement)
            global_delay_changes.append(global_change)
            energy_changes.append(energy_change)
            better_wmape += int(wmape_improvement > 0)
            better_rmse += int(rmse_improvement > 0)
            obvious_global += int(global_change > 0.10)
            obvious_energy += int(energy_change > 0.20)
            worst_degradation = max(worst_degradation, -wmape_improvement)
        passes = (
            better_wmape >= 4
            and float(np.mean(wmape_improvements)) > 0.03
            and float(np.mean(rmse_improvements)) > 0.03
            and float(np.mean(global_delay_changes)) <= 0.02
            and float(np.mean(energy_changes)) <= 0.03
            and worst_degradation <= 0.10
        )
        output.append(
            {
                "config_id": config_id,
                "seed_count": len(seeds),
                "wmape_better_seed_count": better_wmape,
                "rmse_better_seed_count": better_rmse,
                "mean_boundary_delay_wmape_improvement_rate": float(np.mean(wmape_improvements)),
                "std_boundary_delay_wmape_improvement_rate": float(np.std(wmape_improvements, ddof=0)),
                "mean_boundary_delay_rmse_improvement_rate": float(np.mean(rmse_improvements)),
                "std_boundary_delay_rmse_improvement_rate": float(np.std(rmse_improvements, ddof=0)),
                "mean_global_delay_wmape_change_rate": float(np.mean(global_delay_changes)),
                "mean_boundary_energy_wmape_change_rate": float(np.mean(energy_changes)),
                "worst_boundary_delay_wmape_degradation_rate": worst_degradation,
                "obvious_global_delay_worsening_seed_count": obvious_global,
                "obvious_energy_worsening_seed_count": obvious_energy,
                "passes_fixed_selection_standard": passes,
            }
        )
    return output


def plot_outputs(
    result_rows: list[dict[str, Any]],
    mean_rows: list[dict[str, Any]],
    improvements: list[dict[str, Any]],
    seeds: list[int],
    figure_dir: Path,
) -> None:
    configs = [row["config_id"] for row in mean_rows if row["config_id"] != "Base"]
    mean_by_config = {row["config_id"]: row for row in mean_rows}
    x = np.arange(len(configs))

    plt.figure(figsize=(10.2, 4.8))
    plt.bar(
        x,
        [float(mean_by_config[cfg]["boundary_total_delay_WMAPE_mean"]) for cfg in configs],
        yerr=[float(mean_by_config[cfg]["boundary_total_delay_WMAPE_std"]) for cfg in configs],
        capsize=4,
        color="#4C78A8",
    )
    plt.axhline(float(mean_by_config["Base"]["boundary_total_delay_WMAPE_mean"]), color="#555555", linestyle="--", label="Base-DNN mean")
    plt.title("温和增强配置 Boundary total_delay WMAPE mean±std")
    plt.xlabel("配置")
    plt.ylabel("WMAPE（越低越好）")
    plt.xticks(x, configs, rotation=20, ha="right")
    plt.grid(axis="y", alpha=0.25)
    plt.legend()
    savefig(figure_dir / "fig_safe_boundary_delay_wmape_mean_std.png")

    plt.figure(figsize=(10.2, 4.8))
    plt.bar(
        x,
        [float(mean_by_config[cfg]["boundary_total_delay_RMSE_mean"]) for cfg in configs],
        yerr=[float(mean_by_config[cfg]["boundary_total_delay_RMSE_std"]) for cfg in configs],
        capsize=4,
        color="#F58518",
    )
    plt.axhline(float(mean_by_config["Base"]["boundary_total_delay_RMSE_mean"]), color="#555555", linestyle="--", label="Base-DNN mean")
    plt.title("温和增强配置 Boundary total_delay RMSE mean±std")
    plt.xlabel("配置")
    plt.ylabel("RMSE（越低越好）")
    plt.xticks(x, configs, rotation=20, ha="right")
    plt.grid(axis="y", alpha=0.25)
    plt.legend()
    savefig(figure_dir / "fig_safe_boundary_delay_rmse_mean_std.png")

    imp_by_config = {row["config_id"]: row for row in improvements}
    base_by_seed = {int(row["seed"]): row for row in result_rows if row["config_id"] == "Base"}
    matrix = []
    for cfg in configs:
        row_values = []
        for seed in seeds:
            base = base_by_seed[seed]
            candidate = next(row for row in result_rows if row["config_id"] == cfg and int(row["seed"]) == seed)
            improvement = (
                float(base["boundary_total_delay_WMAPE"]) - float(candidate["boundary_total_delay_WMAPE"])
            ) / max(float(base["boundary_total_delay_WMAPE"]), 1e-12)
            row_values.append(improvement * 100)
        matrix.append(row_values)
    matrix_np = np.array(matrix, dtype=float)
    plt.figure(figsize=(8.8, 5.6))
    image = plt.imshow(matrix_np, aspect="auto", cmap="RdYlGn", vmin=-20, vmax=20)
    plt.yticks(np.arange(len(configs)), configs)
    plt.xticks(x, configs, rotation=20, ha="right")
    plt.xticks(np.arange(len(seeds)), [str(seed) for seed in seeds])
    for row_idx, cfg in enumerate(configs):
        for col_idx, seed in enumerate(seeds):
            plt.text(col_idx, row_idx, f"{matrix_np[row_idx, col_idx]:.1f}", ha="center", va="center", fontsize=8)
    plt.title("温和增强配置逐 seed Boundary total_delay WMAPE 改善率")
    plt.xlabel("seed")
    plt.ylabel("配置")
    cbar = plt.colorbar(image)
    cbar.set_label("改善率（%）")
    savefig(figure_dir / "fig_safe_improvement_by_seed_heatmap.png")

    plt.figure(figsize=(8.8, 5.2))
    plt.scatter(
        [float(imp_by_config[cfg]["mean_global_delay_wmape_change_rate"]) * 100 for cfg in configs],
        [float(imp_by_config[cfg]["mean_boundary_delay_wmape_improvement_rate"]) * 100 for cfg in configs],
        s=90,
    )
    for cfg in configs:
        plt.annotate(
            cfg,
            (
                float(imp_by_config[cfg]["mean_global_delay_wmape_change_rate"]) * 100,
                float(imp_by_config[cfg]["mean_boundary_delay_wmape_improvement_rate"]) * 100,
            ),
            xytext=(6, 5),
            textcoords="offset points",
            fontsize=8,
        )
    plt.axhline(3, color="#555555", linestyle="--", linewidth=1, label="边界改善 3%")
    plt.axvline(2, color="#999999", linestyle="--", linewidth=1, label="全局恶化 2%")
    plt.title("边界时延改善与全局时延代价权衡")
    plt.xlabel("Global total_delay WMAPE 平均变化率（%）")
    plt.ylabel("Boundary total_delay WMAPE 平均改善率（%）")
    plt.grid(True, alpha=0.3)
    plt.legend()
    savefig(figure_dir / "fig_safe_global_delay_tradeoff.png")

    plt.figure(figsize=(9.5, 4.8))
    plt.bar(x, [float(imp_by_config[cfg]["mean_boundary_energy_wmape_change_rate"]) * 100 for cfg in configs], color="#54A24B")
    plt.axhline(3, color="#555555", linestyle="--", linewidth=1, label="允许恶化 3%")
    plt.title("Boundary total_energy WMAPE 稳定性")
    plt.xlabel("配置")
    plt.ylabel("相对 Base 平均变化率（%）")
    plt.xticks(x, configs, rotation=20, ha="right")
    plt.grid(axis="y", alpha=0.25)
    plt.legend()
    savefig(figure_dir / "fig_safe_energy_stability.png")


def write_reports(
    root: Path,
    out_dir: Path,
    stability_rows: list[dict[str, str]],
    segment_rows: list[dict[str, Any]],
    improvements: list[dict[str, Any]],
    mean_rows: list[dict[str, Any]],
) -> None:
    successful = [row["seed"] for row in stability_rows if row["enhanced_better_wmape"] == "True"]
    failed = [row["seed"] for row in stability_rows if row["enhanced_better_wmape"] != "True"]
    best = max(improvements, key=lambda row: (int(row["wmape_better_seed_count"]), float(row["mean_boundary_delay_wmape_improvement_rate"])))
    passed = [row for row in improvements if row["passes_fixed_selection_standard"]]

    readme = """# SA-BLEA 第五章阶段2B-Diagnosis

本目录保存 T08 失效原因诊断与温和增强配置复核结果。

本轮只做代理模型内部诊断，不接入 SA-BLEA 主流程，不运行 formal，不覆盖旧 outputs。
"""
    (out_dir / "README.md").write_text(readme, encoding="utf-8-sig")

    failure_segments = [row for row in segment_rows if not row["t08_success"] and row["segment"] != "all_boundary"]
    high_delay_failure = np.mean([float(row["delay_wmape_improvement"]) for row in failure_segments if row["segment"] == "high_total_delay_p75"]) if any(row["segment"] == "high_total_delay_p75" for row in failure_segments) else float("nan")
    high_xi_failure = np.mean([float(row["delay_wmape_improvement"]) for row in failure_segments if row["segment"] == "high_abs_xi_p75"]) if any(row["segment"] == "high_abs_xi_p75" for row in failure_segments) else float("nan")

    diagnosis = f"""# T08 失效原因诊断报告

## 1. 阶段2B-Stability 读取结果

读取目录：`{STABILITY_DIR}`。

T08 优于 Base-DNN 的 seeds：{', '.join(map(str, successful)) or '无'}。

T08 劣于 Base-DNN 的 seeds：{', '.join(map(str, failed)) or '无'}。

## 2. 失败现象

T08 在多 seed 稳定性复核中只在 2/5 个 seeds 上降低边界 total_delay WMAPE/RMSE，平均改善率为负，且多个失败 seed 同时出现 global total_delay WMAPE 恶化。这说明单次 preview 中的 T08 表现具有偶然性，不能作为 formal 结论。

## 3. 样本分布与误差分段观察

本轮重新按相同规则生成每个 seed 的真实边界测试集，并比较 Base-DNN 与 T08 在分段样本上的误差。诊断分段包括：

- 全部边界样本；
- 高 total_delay 样本（P75 以上）；
- 高扰动样本（max(abs(xi)) 位于 P75 以上）；
- total_energy / total_delay 比值较高的潜在冲突样本。

失败 seeds 中，高 total_delay 分段的平均 delay WMAPE 改善率约为 `{high_delay_failure * 100:.2f}%`；高 abs(xi) 分段的平均 delay WMAPE 改善率约为 `{high_xi_failure * 100:.2f}%`。若该值为负，说明 T08 的劣化集中体现在尾部时延或高扰动边界区域。

## 4. 可能原因

1. `boundary_ratio=0.7` 使训练集边界样本占比过高，可能牺牲了全局分布拟合能力。
2. `hard_delay_weight=4.0` 与 `boundary_weight=3.0` 叠加后，对 hard_delay 样本的重采样过强，存在对部分困难样本过拟合的风险。
3. T08 对 total_delay 的强化可能改变了 delay/energy 双目标拟合平衡，虽然 energy 没有达到明显恶化阈值，但平均变化并不稳定。
4. 成功 seed 与失败 seed 的差异更像是训练样本与测试边界分布耦合造成的方差问题，而不是稳定泛化收益。

## 5. 结论

T08 的激进边界加权和 hard_delay 加权可能过强。`boundary_ratio=0.7` 与 `hard_delay_weight=4.0` 不建议直接接入 SA-BLEA 主流程，也不建议写成正式论文结论。
"""
    (out_dir / "t08_failure_diagnosis_report.md").write_text(diagnosis, encoding="utf-8-sig")

    selection_lines = []
    for row in improvements:
        selection_lines.append(
            f"| {row['config_id']} | {row['wmape_better_seed_count']}/5 | {float(row['mean_boundary_delay_wmape_improvement_rate']) * 100:.2f}% | {float(row['mean_boundary_delay_rmse_improvement_rate']) * 100:.2f}% | {float(row['mean_global_delay_wmape_change_rate']) * 100:.2f}% | {float(row['mean_boundary_energy_wmape_change_rate']) * 100:.2f}% | {float(row['worst_boundary_delay_wmape_degradation_rate']) * 100:.2f}% | {row['passes_fixed_selection_standard']} |"
        )
    selection = f"""# 温和增强配置选择报告

## 1. 固定选择标准

只有同时满足以下条件才允许推荐进入后续阶段：

1. Boundary total_delay WMAPE 至少在 4/5 seeds 上优于 Base-DNN；
2. Boundary total_delay WMAPE 平均改善率 > 3%；
3. Boundary total_delay RMSE 平均改善率 > 3%；
4. Global total_delay WMAPE 平均恶化不超过 2%；
5. Boundary total_energy WMAPE 平均恶化不超过 3%；
6. 任一 seed 的 Boundary total_delay WMAPE 恶化不超过 10%。

## 2. 结果汇总

| 配置 | WMAPE优于Base seed数 | Delay WMAPE平均改善 | Delay RMSE平均改善 | Global delay平均变化 | Energy平均变化 | 最坏WMAPE恶化 | 是否通过 |
|---|---:|---:|---:|---:|---:|---:|---|
{chr(10).join(selection_lines)}

## 3. 判断

通过固定标准的配置：{', '.join(row['config_id'] for row in passed) if passed else '无'}。

当前表现相对最好的配置为 `{best['config_id']}`，但是否满足固定标准：{best['passes_fixed_selection_standard']}。

如果没有配置满足标准，则正式论文继续使用 Base-DNN，增强代理作为探索性尝试或后续工作。
"""
    (out_dir / "safe_config_selection_report.md").write_text(selection, encoding="utf-8-sig")

    next_step = f"""# 推荐下一步

## 是否存在稳定增强配置

{'存在，配置为：' + ', '.join(row['config_id'] for row in passed) if passed else '不存在满足提前固定标准的稳定增强配置。'}

## 是否建议进入阶段2C

{'建议仅将通过配置进入阶段2C前置验证。' if passed else '不建议进入阶段2C。'}

## 正式论文处理建议

{'若进入阶段2C，必须继续固定通过配置，不再扩大参数搜索。' if passed else '正式论文继续使用 Base-DNN。增强代理实验可写为探索性分析：边界样本标识与样本加权在单 seed preview 中显示潜力，但多 seed 复核未达到稳定进入主流程的标准，因此作为后续工作保留。'}

## Git 状态

```text
{run_git_status(root)}
```
"""
    (out_dir / "recommended_next_step.md").write_text(next_step, encoding="utf-8-sig")


def main() -> None:
    setup_matplotlib()
    parser = argparse.ArgumentParser(description="Diagnose T08 and preview safe surrogate configs")
    parser.add_argument("--root", default=".")
    parser.add_argument("--timestamp", default=datetime.now().strftime("%Y%m%d_%H%M%S"))
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--tasks", type=int, default=8)
    parser.add_argument("--global-test-samples", type=int, default=400)
    parser.add_argument("--boundary-test-samples", type=int, default=400)
    args = parser.parse_args()

    root = Path(args.root).resolve()
    seeds = [int(value.strip()) for value in args.seeds.split(",") if value.strip()]
    out_dir = root / "outputs" / f"preview_sablea_stage2B_diagnosis_{args.timestamp}"
    figure_dir = out_dir / "generated_figures"
    figure_dir.mkdir(parents=True, exist_ok=True)

    stability_improvements = read_rows(root / STABILITY_DIR / "surrogate_stability_improvement_rates.csv")
    stability_pure = [row for row in stability_improvements if row["seed"] != "mean"]
    success_by_seed = {int(row["seed"]): row["enhanced_better_wmape"] == "True" for row in stability_pure}

    result_rows: list[dict[str, Any]] = []
    segment_rows: list[dict[str, Any]] = []
    for seed in seeds:
        problem = SchedulingProblem.random(args.tasks, np.random.default_rng(seed))
        global_test_rows = make_rows(problem, args.global_test_samples, 0.0, np.random.default_rng(seed + 2000))
        boundary_test_rows = make_rows(problem, args.boundary_test_samples, 1.0, np.random.default_rng(seed + 3000))
        base_train_rows = make_rows(problem, BASE_CONFIG.train_samples, T08_CONFIG.boundary_ratio, np.random.default_rng(seed + 1000))
        base_train_rows = [{**row, "is_hard_delay": False, "is_hard_energy": False} for row in base_train_rows]
        base_row, base_pred = train_predict(problem, BASE_CONFIG, base_train_rows, global_test_rows, boundary_test_rows, seed)
        base_row["config_id"] = "Base"
        result_rows.append(base_row)

        for config in SAFE_CONFIGS:
            train_rows = make_rows(problem, config.train_samples, config.boundary_ratio, np.random.default_rng(seed + 1000))
            train_rows = [{**row, "is_hard_delay": False, "is_hard_energy": False} for row in train_rows]
            identify_hard_samples(problem, train_rows, config.hidden_layers, config.learning_rate, min(config.epochs, 100), seed + 4000)
            row, pred = train_predict(problem, config, train_rows, global_test_rows, boundary_test_rows, seed)
            result_rows.append(row)
            if config.trial_id == "T08":
                segment_rows.extend(segment_diagnostics(seed, boundary_test_rows, base_pred, pred, success_by_seed.get(seed, False)))

    mean_rows = mean_std(result_rows)
    improvement_rows = improvement_summary(result_rows, seeds)
    mean_fields = ["config_id", "seed_count"]
    for key in mean_rows[0]:
        if key not in mean_fields:
            mean_fields.append(key)
    write_rows(out_dir / "safe_config_results_by_seed.csv", result_rows, RESULT_FIELDS)
    write_rows(out_dir / "safe_config_mean_std.csv", mean_rows, mean_fields)
    write_rows(out_dir / "safe_config_improvement_summary.csv", improvement_rows, IMPROVEMENT_FIELDS)
    write_rows(
        out_dir / "t08_segment_diagnostics.csv",
        segment_rows,
        [
            "seed",
            "t08_success",
            "segment",
            "sample_count",
            "delay_mean",
            "delay_p90",
            "abs_xi_max_mean",
            "abs_xi_max_p90",
            "base_delay_wmape",
            "t08_delay_wmape",
            "delay_wmape_improvement",
            "base_energy_wmape",
            "t08_energy_wmape",
            "energy_wmape_change",
        ],
    )
    plot_outputs(result_rows, mean_rows, improvement_rows, seeds, figure_dir)
    write_reports(root, out_dir, stability_pure, segment_rows, improvement_rows, mean_rows)

    best = max(improvement_rows, key=lambda row: (int(row["wmape_better_seed_count"]), float(row["mean_boundary_delay_wmape_improvement_rate"])))
    passed = [row["config_id"] for row in improvement_rows if row["passes_fixed_selection_standard"]]
    print(out_dir)
    print(f"best={best['config_id']}")
    print(f"best_passes={best['passes_fixed_selection_standard']}")
    print("passed=" + ",".join(passed))


if __name__ == "__main__":
    main()
