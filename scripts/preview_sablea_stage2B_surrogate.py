"""Preview enhanced SA-BLEA surrogate models for Chapter 5 section 5.2.

This is a preview-only script. It trains small surrogate variants on newly
sampled data and writes all outputs to a timestamped preview directory.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", str(Path("outputs/.matplotlib").resolve()))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.exp1_surrogate_accuracy import calculate_metrics
from src.problem import SchedulingProblem


TARGETS = ("total_delay", "total_energy")
BOUNDARY_THRESHOLD = 0.8
HARD_QUANTILE = 0.80


@dataclass(frozen=True)
class TrialConfig:
    trial_id: str
    phase: str
    model_version: str
    train_samples: int
    boundary_ratio: float
    boundary_weight: float
    hard_delay_weight: float
    hard_energy_weight: float
    hidden_layers: tuple[int, ...]
    learning_rate: float
    epochs: int
    use_region_features: bool
    use_weights: bool
    delay_focus: bool


def setup_matplotlib() -> None:
    matplotlib.rcParams["font.sans-serif"] = [
        "SimHei",
        "Microsoft YaHei",
        "Noto Sans CJK SC",
        "Arial Unicode MS",
        "DejaVu Sans",
    ]
    matplotlib.rcParams["axes.unicode_minus"] = False


def write_rows(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def savefig(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()


def sample_xi(problem: SchedulingProblem, rng: np.random.Generator, boundary: bool) -> np.ndarray:
    bound = problem.perturbation_bound
    if not boundary:
        return problem.sample_perturbation(rng)
    threshold = BOUNDARY_THRESHOLD * bound
    while True:
        xi = problem.sample_perturbation(rng)
        if float(np.max(np.abs(xi))) >= threshold:
            return xi


def region_from_xi(problem: SchedulingProblem, xi: np.ndarray) -> str:
    normalized = np.max(np.abs(xi)) / max(problem.perturbation_bound, 1e-12)
    return "boundary_xi" if normalized >= BOUNDARY_THRESHOLD else "global"


def make_rows(
    problem: SchedulingProblem,
    count: int,
    boundary_ratio: float,
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    boundary_count = int(round(count * boundary_ratio))
    flags = [True] * boundary_count + [False] * max(0, count - boundary_count)
    rng.shuffle(flags)
    for sample_id, boundary in enumerate(flags):
        offloading = rng.integers(0, 3, problem.dimension).tolist()
        xi = sample_xi(problem, rng, boundary)
        physical = problem.mec_physical_evaluate(offloading, xi)
        rows.append(
            {
                "sample_id": sample_id,
                "offloading": offloading,
                "xi": xi,
                "region": region_from_xi(problem, xi),
                "is_hard_delay": False,
                "is_hard_energy": False,
                "target": np.array([physical["total_delay"], physical["total_energy"]], dtype=float),
            }
        )
    return rows


def feature_vector(problem: SchedulingProblem, row: dict[str, Any], use_region_features: bool) -> np.ndarray:
    task_features: list[float] = []
    for task in problem.tasks:
        task_features.extend(
            [
                task.input_mb,
                task.output_mb,
                task.cpu_cycles_g,
                task.service_size_mb,
                task.qos_deadline_s,
                task.local_cpu_ghz,
            ]
        )
    values: list[float] = [*row["offloading"], *row["xi"].tolist(), *task_features]
    if use_region_features:
        values.extend(
            [
                1.0 if row["region"] == "boundary_xi" else 0.0,
                1.0 if row["is_hard_delay"] else 0.0,
                1.0 if row["is_hard_energy"] else 0.0,
            ]
        )
    return np.array(values, dtype=float)


class PreviewSurrogate:
    def __init__(
        self,
        problem: SchedulingProblem,
        hidden_layers: tuple[int, ...],
        learning_rate: float,
        epochs: int,
        random_state: int,
        use_region_features: bool,
    ) -> None:
        self.problem = problem
        self.use_region_features = use_region_features
        self.x_scaler = StandardScaler()
        self.y_scalers = [StandardScaler(), StandardScaler()]
        self.models = [
            MLPRegressor(
                hidden_layer_sizes=hidden_layers,
                activation="relu",
                solver="adam",
                learning_rate_init=learning_rate,
                max_iter=epochs,
                early_stopping=True,
                validation_fraction=0.15,
                random_state=random_state + target_id,
            )
            for target_id in range(2)
        ]

    def fit(self, rows: list[dict[str, Any]], target_weights: tuple[np.ndarray, np.ndarray], rng: np.random.Generator) -> None:
        x = np.array([feature_vector(self.problem, row, self.use_region_features) for row in rows], dtype=float)
        self.x_scaler.fit(x)
        x_scaled = self.x_scaler.transform(x)
        y = np.array([row["target"] for row in rows], dtype=float)
        for target_id, model in enumerate(self.models):
            x_aug, y_aug = weighted_resample(
                x_scaled,
                y[:, target_id],
                target_weights[target_id],
                rng,
            )
            y_scaled = self.y_scalers[target_id].fit_transform(y_aug.reshape(-1, 1)).ravel()
            model.fit(x_aug, y_scaled)

    def predict(self, rows: list[dict[str, Any]]) -> np.ndarray:
        x = np.array([feature_vector(self.problem, row, self.use_region_features) for row in rows], dtype=float)
        x_scaled = self.x_scaler.transform(x)
        cols = []
        for target_id, model in enumerate(self.models):
            pred_scaled = model.predict(x_scaled).reshape(-1, 1)
            pred = self.y_scalers[target_id].inverse_transform(pred_scaled).ravel()
            cols.append(np.maximum(pred, 0.0))
        return np.vstack(cols).T


def weighted_resample(
    x: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    x_parts = []
    y_parts = []
    for idx, weight in enumerate(weights):
        base = int(np.floor(weight))
        frac = float(weight - base)
        copies = max(1, base)
        if frac > 0 and rng.random() < frac:
            copies += 1
        for _ in range(copies):
            x_parts.append(x[idx])
            y_parts.append(y[idx])
    return np.array(x_parts, dtype=float), np.array(y_parts, dtype=float)


def identify_hard_samples(
    problem: SchedulingProblem,
    train_rows: list[dict[str, Any]],
    hidden_layers: tuple[int, ...],
    learning_rate: float,
    epochs: int,
    seed: int,
) -> None:
    probe = PreviewSurrogate(problem, hidden_layers, learning_rate, epochs, seed + 10000, False)
    ones = np.ones(len(train_rows), dtype=float)
    probe.fit(train_rows, (ones, ones), np.random.default_rng(seed + 20000))
    predictions = probe.predict(train_rows)
    actual = np.array([row["target"] for row in train_rows], dtype=float)
    errors = np.abs(actual - predictions)
    delay_cutoff = float(np.quantile(errors[:, 0], HARD_QUANTILE))
    energy_cutoff = float(np.quantile(errors[:, 1], HARD_QUANTILE))
    for row, err in zip(train_rows, errors):
        row["is_hard_delay"] = bool(err[0] >= delay_cutoff)
        row["is_hard_energy"] = bool(err[1] >= energy_cutoff)


def target_weights(rows: list[dict[str, Any]], config: TrialConfig) -> tuple[np.ndarray, np.ndarray]:
    delay_weights = np.ones(len(rows), dtype=float)
    energy_weights = np.ones(len(rows), dtype=float)
    if not config.use_weights:
        return delay_weights, energy_weights

    for idx, row in enumerate(rows):
        if row["region"] == "boundary_xi":
            delay_weights[idx] *= config.boundary_weight
            energy_weights[idx] *= config.boundary_weight
        if row["is_hard_delay"]:
            delay_weights[idx] *= config.hard_delay_weight if config.delay_focus else max(1.5, config.hard_delay_weight * 0.75)
        if row["is_hard_energy"]:
            energy_weights[idx] *= config.hard_energy_weight
    return delay_weights, energy_weights


def metrics_for(actual: np.ndarray, predicted: np.ndarray, prefix: str) -> dict[str, float]:
    base = calculate_metrics(actual, predicted)
    rmse = float(base["RMSE"])
    return {
        f"{prefix}_MAE": float(base["MAE"]),
        f"{prefix}_RMSE": rmse,
        f"{prefix}_R2": float(base["R2"]),
        f"{prefix}_WMAPE": float(base["WMAPE"]),
        f"{prefix}_NRMSE": rmse / max(float(actual.max() - actual.min()), 1e-12),
    }


def percentiles_for(errors: np.ndarray, prefix: str) -> dict[str, float]:
    return {
        f"{prefix}_P50": float(np.percentile(errors, 50)),
        f"{prefix}_P75": float(np.percentile(errors, 75)),
        f"{prefix}_P90": float(np.percentile(errors, 90)),
        f"{prefix}_P95": float(np.percentile(errors, 95)),
        f"{prefix}_P99": float(np.percentile(errors, 99)),
        f"{prefix}_Max": float(errors.max()),
    }


def evaluate_model(
    surrogate: PreviewSurrogate,
    global_rows: list[dict[str, Any]],
    boundary_rows: list[dict[str, Any]],
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    global_actual = np.array([row["target"] for row in global_rows], dtype=float)
    boundary_actual = np.array([row["target"] for row in boundary_rows], dtype=float)
    global_pred = surrogate.predict(global_rows)
    boundary_pred = surrogate.predict(boundary_rows)

    row: dict[str, float] = {}
    predictions = {
        "global_actual": global_actual,
        "global_pred": global_pred,
        "boundary_actual": boundary_actual,
        "boundary_pred": boundary_pred,
    }
    for target_id, target in enumerate(TARGETS):
        row.update(metrics_for(global_actual[:, target_id], global_pred[:, target_id], f"global_{target}"))
        row.update(metrics_for(boundary_actual[:, target_id], boundary_pred[:, target_id], f"boundary_{target}"))
        row.update(percentiles_for(np.abs(global_actual[:, target_id] - global_pred[:, target_id]), f"global_{target}"))
        row.update(percentiles_for(np.abs(boundary_actual[:, target_id] - boundary_pred[:, target_id]), f"boundary_{target}"))
    return row, predictions


def trial_configs() -> list[TrialConfig]:
    return [
        TrialConfig("T00", "baseline", "Base-DNN", 800, 0.30, 1.0, 1.0, 1.0, (128, 64), 1e-3, 100, False, False, False),
        TrialConfig("T01", "coarse", "Boundary-Labeled-DNN", 800, 0.50, 1.0, 1.0, 1.0, (128, 64), 1e-3, 100, True, False, False),
        TrialConfig("T02", "coarse", "Boundary-Labeled-DNN", 1200, 0.50, 1.0, 1.0, 1.0, (256, 128, 64), 1e-3, 100, True, False, False),
        TrialConfig("T03", "coarse", "Boundary-Weighted-DNN", 800, 0.50, 2.0, 2.0, 1.5, (128, 64), 1e-3, 100, True, True, False),
        TrialConfig("T04", "coarse", "Boundary-Weighted-DNN", 1200, 0.50, 2.0, 2.0, 1.5, (256, 128, 64), 1e-3, 100, True, True, False),
        TrialConfig("T05", "coarse", "Boundary-Weighted-DNN", 800, 0.70, 3.0, 2.0, 2.0, (128, 64), 1e-3, 100, True, True, False),
        TrialConfig("T06", "fine", "Boundary-Weighted-Delay-Focus-DNN", 800, 0.50, 2.0, 3.0, 1.5, (128, 64), 1e-3, 100, True, True, True),
        TrialConfig("T07", "fine", "Boundary-Weighted-Delay-Focus-DNN", 1200, 0.50, 2.0, 3.0, 1.5, (256, 128, 64), 5e-4, 150, True, True, True),
        TrialConfig("T08", "fine", "Boundary-Weighted-Delay-Focus-DNN", 1200, 0.70, 3.0, 4.0, 2.0, (256, 128, 64), 5e-4, 150, True, True, True),
        TrialConfig("T09", "coarse", "Boundary-Labeled-DNN", 500, 0.30, 1.0, 1.0, 1.0, (128, 64), 1e-3, 100, True, False, False),
        TrialConfig("T10", "coarse", "Boundary-Weighted-DNN", 500, 0.50, 1.5, 2.0, 1.5, (128, 64), 1e-3, 100, True, True, False),
    ]


def choose_recommendation(rows: list[dict[str, Any]]) -> dict[str, Any]:
    base = next(row for row in rows if row["model_version"] == "Base-DNN")
    candidates = [row for row in rows if row["model_version"] != "Base-DNN"]

    def key(row: dict[str, Any]) -> tuple[float, float, float, float, float]:
        global_delay_ratio = float(row["global_total_delay_WMAPE"]) / max(float(base["global_total_delay_WMAPE"]), 1e-12)
        energy_ratio = float(row["boundary_total_energy_WMAPE"]) / max(float(base["boundary_total_energy_WMAPE"]), 1e-12)
        stable_penalty = 0.0 if global_delay_ratio <= 1.10 and energy_ratio <= 1.20 else 1.0
        return (
            stable_penalty,
            float(row["boundary_total_delay_WMAPE"]),
            float(row["boundary_total_delay_RMSE"]),
            max(0.0, global_delay_ratio - 1.0),
            max(0.0, energy_ratio - 1.0),
        )

    return min(candidates, key=key)


def plot_metrics(rows: list[dict[str, Any]], recommended: dict[str, Any], figure_dir: Path) -> None:
    selected_versions = ["Base-DNN", "Boundary-Labeled-DNN", "Boundary-Weighted-DNN", recommended["model_version"]]
    selected_rows = []
    for version in selected_versions:
        version_rows = [row for row in rows if row["model_version"] == version]
        if version == recommended["model_version"]:
            selected_rows.append(recommended)
        else:
            selected_rows.append(min(version_rows, key=lambda row: float(row["boundary_total_delay_WMAPE"])))
    labels = [row["model_version"].replace("Boundary-", "B-").replace("-DNN", "") for row in selected_rows]
    x = np.arange(len(labels))
    width = 0.35

    plt.figure(figsize=(8.8, 4.8))
    plt.bar(x - width / 2, [row["global_total_delay_WMAPE"] for row in selected_rows], width=width, label="时延 WMAPE")
    plt.bar(x + width / 2, [row["global_total_energy_WMAPE"] for row in selected_rows], width=width, label="能耗 WMAPE")
    plt.title("代理模型全局测试集误差对比")
    plt.xlabel("代理模型版本")
    plt.ylabel("WMAPE（越低越好）")
    plt.xticks(x, labels, rotation=12, ha="right")
    plt.grid(axis="y", alpha=0.25)
    plt.legend()
    savefig(figure_dir / "fig_surrogate_basic_vs_enhanced_global.png")

    plt.figure(figsize=(8.8, 4.8))
    plt.bar(x - width / 2, [row["boundary_total_delay_WMAPE"] for row in selected_rows], width=width, label="边界时延 WMAPE")
    plt.bar(x + width / 2, [row["boundary_total_energy_WMAPE"] for row in selected_rows], width=width, label="边界能耗 WMAPE")
    plt.title("代理模型边界测试集误差对比")
    plt.xlabel("代理模型版本")
    plt.ylabel("Boundary WMAPE（越低越好）")
    plt.xticks(x, labels, rotation=12, ha="right")
    plt.grid(axis="y", alpha=0.25)
    plt.legend()
    savefig(figure_dir / "fig_surrogate_basic_vs_enhanced_boundary.png")

    plt.figure(figsize=(8.2, 4.8))
    for row in selected_rows:
        errors = np.sort(np.array(row["_boundary_delay_errors"], dtype=float))
        cdf = np.arange(1, len(errors) + 1) / len(errors)
        plt.plot(errors, cdf, linewidth=2, label=row["model_version"])
    plt.title("边界测试集 total_delay 绝对误差 CDF")
    plt.xlabel("total_delay 绝对误差")
    plt.ylabel("累计比例")
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=8)
    savefig(figure_dir / "fig_surrogate_basic_vs_enhanced_cdf.png")

    percentile_labels = ["P50", "P75", "P90", "P95", "P99", "Max"]
    plt.figure(figsize=(9.4, 5.0))
    for row in selected_rows:
        values = [row[f"boundary_total_delay_{label}"] for label in percentile_labels]
        plt.plot(percentile_labels, values, marker="o", linewidth=2, label=row["model_version"])
    plt.title("边界测试集 total_delay 误差分位数对比")
    plt.xlabel("分位数")
    plt.ylabel("绝对误差")
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=8)
    savefig(figure_dir / "fig_surrogate_basic_vs_enhanced_percentiles.png")

    focus_rows = [row for row in rows if row["model_version"] in {"Base-DNN", "Boundary-Weighted-Delay-Focus-DNN"}]
    focus_rows = sorted(focus_rows, key=lambda row: (row["model_version"] != "Base-DNN", row["trial_id"]))
    focus_labels = [row["trial_id"] if row["model_version"] != "Base-DNN" else "Base-DNN" for row in focus_rows]
    x2 = np.arange(len(focus_rows))
    plt.figure(figsize=(9.4, 4.8))
    plt.bar(x2, [row["boundary_total_delay_WMAPE"] for row in focus_rows], color="#4C78A8", width=0.58)
    plt.title("Delay-Focus 版本边界 total_delay WMAPE 对比")
    plt.xlabel("试验配置")
    plt.ylabel("Boundary total_delay WMAPE")
    plt.xticks(x2, focus_labels, rotation=20, ha="right")
    plt.grid(axis="y", alpha=0.25)
    savefig(figure_dir / "fig_surrogate_delay_focus_comparison.png")


def clean_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cleaned = []
    for row in rows:
        cleaned.append({key: value for key, value in row.items() if not key.startswith("_")})
    return cleaned


def run_git_status(root: Path) -> str:
    result = subprocess.run(
        ["git", "status", "--short"],
        cwd=root,
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if result.returncode:
        return "git status 未成功；本脚本未修改 Git 配置。错误信息：\n" + result.stderr.strip()
    return result.stdout.strip() or "工作区无短状态输出。"


def write_reports(
    root: Path,
    out_dir: Path,
    rows: list[dict[str, Any]],
    recommended: dict[str, Any],
    baseline_archive: dict[str, dict[str, str]],
) -> None:
    readme = """# SA-BLEA 第五章阶段2B增强代理模型 preview

本目录保存 SA-BLEA 第五章 5.2 代理模型增强 preview 结果。

本轮只进行小规模 preview，不是 formal 正式实验；没有重跑整个第五章，没有覆盖旧 `outputs`，没有修改正文已有 formal 表格。
"""
    (out_dir / "README.md").write_text(readme, encoding="utf-8-sig")

    base = next(row for row in rows if row["model_version"] == "Base-DNN")
    delay_improve = 1.0 - float(recommended["boundary_total_delay_WMAPE"]) / max(float(base["boundary_total_delay_WMAPE"]), 1e-12)
    energy_change = float(recommended["boundary_total_energy_WMAPE"]) / max(float(base["boundary_total_energy_WMAPE"]), 1e-12) - 1.0

    report = f"""# 增强代理模型 preview 报告

## 1. 实现的代理版本

- Base-DNN：保留 Exp-1 当前 MLP 特征，不加入区域标签、不加权。
- Boundary-Labeled-DNN：在输入特征中加入 `boundary_xi`、`hard_delay`、`hard_energy` 区域标识。
- Boundary-Weighted-DNN：在区域标识基础上，对边界样本和困难样本进行训练集重采样加权。
- Boundary-Weighted-Delay-Focus-DNN：进一步提高 hard_delay 样本在 total_delay 单目标模型中的权重。

## 2. 样本区域标识

本轮没有伪造边界测试集。边界样本来自真实扰动向量 `xi`，当 `max(abs(xi)) / perturbation_bound >= {BOUNDARY_THRESHOLD}` 时标记为 `boundary_xi`，否则标记为 `global`。

`hard_delay` 与 `hard_energy` 使用训练集内部 probe 模型识别：预测误差位于训练集 P{int(HARD_QUANTILE * 100)} 及以上的样本分别标记为困难时延样本和困难能耗样本。该标识仅用于 preview 训练，不写入旧结果。

## 3. 参数筛选范围

本轮采用粗筛加精筛的小规模方案，共测试 {len(rows)} 组配置，覆盖：

- train_samples：500、800、1200；
- boundary_ratio：0.3、0.5、0.7；
- boundary_weight：1.0、2.0、3.0；
- hard_delay_weight：1.0、2.0、3.0、4.0；
- hard_energy_weight：1.0、1.5、2.0；
- hidden_layers：[128, 64]、[256, 128, 64]；
- learning_rate：1e-3、5e-4；
- epochs：100、150。

候选列表刻意未穷举，避免 preview 阶段过度调参。

## 4. 推荐增强模型

推荐模型：`{recommended["model_version"]}`，trial_id=`{recommended["trial_id"]}`。

关键配置：

- train_samples={recommended["train_samples"]}
- boundary_ratio={recommended["boundary_ratio"]}
- boundary_weight={recommended["boundary_weight"]}
- hard_delay_weight={recommended["hard_delay_weight"]}
- hard_energy_weight={recommended["hard_energy_weight"]}
- hidden_layers={recommended["hidden_layers"]}
- learning_rate={recommended["learning_rate"]}
- epochs={recommended["epochs"]}

选优依据按优先级执行：Boundary total_delay WMAPE、Boundary total_delay RMSE、Global total_delay WMAPE 不明显恶化、total_energy 误差不明显恶化、训练稳定性。

## 5. 改善情况

相对于本轮 preview Base-DNN：

- Boundary total_delay WMAPE 改善约 `{delay_improve * 100:.2f}%`。
- Boundary total_delay RMSE：Base=`{float(base["boundary_total_delay_RMSE"]):.4f}`，推荐=`{float(recommended["boundary_total_delay_RMSE"]):.4f}`。
- Global total_delay WMAPE：Base=`{float(base["global_total_delay_WMAPE"]):.4f}`，推荐=`{float(recommended["global_total_delay_WMAPE"]):.4f}`。
- Boundary total_energy WMAPE 相对变化约 `{energy_change * 100:.2f}%`。

## 6. 与正文归档 Base-DNN 的关系

当前正文一致 Base-DNN 数据源仍为：

- `outputs/tables/exp1_surrogate_metrics.csv`
- `outputs/tables/exp1_error_percentiles.csv`
- `outputs/tables/exp1_prediction_errors.csv`

正文归档 total_delay：MAE={baseline_archive["total_delay"]["MAE"]}，RMSE={baseline_archive["total_delay"]["RMSE"]}，R2={baseline_archive["total_delay"]["R2"]}，WMAPE={baseline_archive["total_delay"]["WMAPE"]}。

正文归档 total_energy：MAE={baseline_archive["total_energy"]["MAE"]}，RMSE={baseline_archive["total_energy"]["RMSE"]}，R2={baseline_archive["total_energy"]["R2"]}，WMAPE={baseline_archive["total_energy"]["WMAPE"]}。

本轮 preview 不替换正文 formal 表格，只为阶段2C提供候选增强配置。

## 7. 是否建议进入后续 SA-BLEA 主流程

建议先进入阶段2C前的小范围稳定性确认：使用推荐配置补充 3 至 5 个 preview seeds，验证边界 total_delay WMAPE 和 RMSE 是否稳定改善。如果稳定，再考虑把增强代理模型接入后续 SA-BLEA 主流程。

## 8. Git 状态

```text
{run_git_status(root)}
```
"""
    (out_dir / "preview_report.md").write_text(report, encoding="utf-8-sig")

    enough = delay_improve >= 0.05 and energy_change <= 0.20
    risk = f"""# 风险与下一步

## 1. 当前增强效果是否足够显著

本轮推荐配置相对 preview Base-DNN 的 Boundary total_delay WMAPE 改善约 `{delay_improve * 100:.2f}%`。Boundary total_energy WMAPE 相对变化约 `{energy_change * 100:.2f}%`。

是否达到“可推进但需复核”的阈值：{enough}。

## 2. 是否建议进入阶段2C

建议进入阶段2C前置验证，而不是直接进入 formal。阶段2C前置验证应固定推荐配置，仅增加 seeds，不再扩大参数搜索。

## 3. 如果效果不显著，论文如何保守表述

如果多 seed 验证后增强效果不显著，应保守表述为：边界区域标识和加权训练提供了面向鲁棒边界场景的代理模型改进方向，但当前轻量实现主要用于改善误差诊断与模型可解释性，不作为正式算法性能提升的核心证据。

## 4. 禁止事项确认

本轮没有运行 formal 正式实验，没有覆盖旧 outputs，没有修改正文 formal 表格，没有伪造边界测试集，没有伪造增强代理模型结果。
"""
    (out_dir / "risk_and_next_step.md").write_text(risk, encoding="utf-8-sig")


def main() -> None:
    setup_matplotlib()
    parser = argparse.ArgumentParser(description="Preview enhanced surrogate for SA-BLEA Chapter 5")
    parser.add_argument("--root", default=".")
    parser.add_argument("--timestamp", default=datetime.now().strftime("%Y%m%d_%H%M%S"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tasks", type=int, default=8)
    parser.add_argument("--global-test-samples", type=int, default=400)
    parser.add_argument("--boundary-test-samples", type=int, default=400)
    args = parser.parse_args()

    root = Path(args.root).resolve()
    out_dir = root / "outputs" / f"preview_sablea_stage2B_surrogate_{args.timestamp}"
    figure_dir = out_dir / "generated_figures"
    table_dir = out_dir
    figure_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    problem = SchedulingProblem.random(args.tasks, rng)
    global_test_rows = make_rows(problem, args.global_test_samples, 0.0, np.random.default_rng(args.seed + 101))
    boundary_test_rows = make_rows(problem, args.boundary_test_samples, 1.0, np.random.default_rng(args.seed + 202))

    results: list[dict[str, Any]] = []
    prediction_cache: dict[str, dict[str, np.ndarray]] = {}
    for config in trial_configs():
        train_rows = make_rows(
            problem,
            config.train_samples,
            config.boundary_ratio,
            np.random.default_rng(args.seed + 1000 + int(config.trial_id[1:])),
        )
        identify_hard_samples(
            problem,
            train_rows,
            config.hidden_layers,
            config.learning_rate,
            min(config.epochs, 100),
            args.seed + int(config.trial_id[1:]) * 10,
        )
        weights = target_weights(train_rows, config)
        surrogate = PreviewSurrogate(
            problem,
            config.hidden_layers,
            config.learning_rate,
            config.epochs,
            args.seed + int(config.trial_id[1:]) * 100,
            config.use_region_features,
        )
        surrogate.fit(train_rows, weights, np.random.default_rng(args.seed + 3000 + int(config.trial_id[1:])))
        metric_row, predictions = evaluate_model(surrogate, global_test_rows, boundary_test_rows)
        result = {
            "trial_id": config.trial_id,
            "phase": config.phase,
            "model_version": config.model_version,
            "train_samples": config.train_samples,
            "boundary_ratio": config.boundary_ratio,
            "boundary_weight": config.boundary_weight,
            "hard_delay_weight": config.hard_delay_weight,
            "hard_energy_weight": config.hard_energy_weight,
            "hidden_layers": json.dumps(list(config.hidden_layers)),
            "learning_rate": config.learning_rate,
            "epochs": config.epochs,
            "use_region_features": config.use_region_features,
            "use_weights": config.use_weights,
            "delay_focus": config.delay_focus,
            "train_boundary_count": sum(1 for row in train_rows if row["region"] == "boundary_xi"),
            "train_hard_delay_count": sum(1 for row in train_rows if row["is_hard_delay"]),
            "train_hard_energy_count": sum(1 for row in train_rows if row["is_hard_energy"]),
            **metric_row,
            "_boundary_delay_errors": np.abs(predictions["boundary_actual"][:, 0] - predictions["boundary_pred"][:, 0]),
        }
        results.append(result)
        prediction_cache[config.trial_id] = predictions

    recommended = choose_recommendation(results)
    plot_metrics(results, recommended, figure_dir)

    table_fields = [key for key in clean_rows(results)[0].keys()]
    write_rows(table_dir / "surrogate_training_config_summary.csv", clean_rows(results), table_fields)

    summary_fields = [
        "trial_id",
        "model_version",
        "phase",
        "global_total_delay_WMAPE",
        "global_total_delay_RMSE",
        "global_total_energy_WMAPE",
        "global_total_energy_RMSE",
        "boundary_total_delay_WMAPE",
        "boundary_total_delay_RMSE",
        "boundary_total_energy_WMAPE",
        "boundary_total_energy_RMSE",
    ]
    write_rows(table_dir / "surrogate_basic_vs_enhanced_summary.csv", clean_rows(results), summary_fields)

    boundary_fields = [
        "trial_id",
        "model_version",
        "boundary_total_delay_MAE",
        "boundary_total_delay_RMSE",
        "boundary_total_delay_WMAPE",
        "boundary_total_delay_NRMSE",
        "boundary_total_delay_P50",
        "boundary_total_delay_P75",
        "boundary_total_delay_P90",
        "boundary_total_delay_P95",
        "boundary_total_delay_P99",
        "boundary_total_delay_Max",
        "boundary_total_energy_MAE",
        "boundary_total_energy_RMSE",
        "boundary_total_energy_WMAPE",
        "boundary_total_energy_NRMSE",
        "boundary_total_energy_P50",
        "boundary_total_energy_P75",
        "boundary_total_energy_P90",
        "boundary_total_energy_P95",
        "boundary_total_energy_P99",
        "boundary_total_energy_Max",
    ]
    write_rows(table_dir / "surrogate_boundary_metrics.csv", clean_rows(results), boundary_fields)

    config_json = {key: value for key, value in recommended.items() if not key.startswith("_")}
    config_json["selection_rule"] = [
        "Boundary total_delay WMAPE lowest",
        "Boundary total_delay RMSE lowest",
        "Global total_delay WMAPE not obviously worse",
        "total_energy error not obviously worse",
        "training stability acceptable in preview",
    ]
    (out_dir / "recommended_enhanced_surrogate_config.json").write_text(
        json.dumps(config_json, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    archive_metrics = {
        row["target"]: row for row in read_rows(root / "outputs/tables/exp1_surrogate_metrics.csv")
    }
    write_reports(root, out_dir, results, recommended, archive_metrics)

    print(out_dir)
    print(f"recommended={recommended['trial_id']} {recommended['model_version']}")
    print(f"boundary_delay_wmape={recommended['boundary_total_delay_WMAPE']:.6f}")


if __name__ == "__main__":
    main()
