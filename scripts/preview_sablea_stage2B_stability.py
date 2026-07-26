"""Stability preview for the fixed T08 enhanced SA-BLEA surrogate.

Preview only: trains Base-DNN and the fixed T08 enhanced model over several
seeds, then writes stability summaries to a timestamped output directory.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", str(Path("outputs/.matplotlib").resolve()))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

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


BASE_CONFIG = TrialConfig(
    trial_id="Base",
    phase="stability",
    model_version="Base-DNN",
    train_samples=1200,
    boundary_ratio=0.7,
    boundary_weight=1.0,
    hard_delay_weight=1.0,
    hard_energy_weight=1.0,
    hidden_layers=(256, 128, 64),
    learning_rate=5e-4,
    epochs=150,
    use_region_features=False,
    use_weights=False,
    delay_focus=False,
)

T08_CONFIG = TrialConfig(
    trial_id="T08",
    phase="stability",
    model_version="T08 Boundary-Weighted-Delay-Focus-DNN",
    train_samples=1200,
    boundary_ratio=0.7,
    boundary_weight=3.0,
    hard_delay_weight=4.0,
    hard_energy_weight=2.0,
    hidden_layers=(256, 128, 64),
    learning_rate=5e-4,
    epochs=150,
    use_region_features=True,
    use_weights=True,
    delay_focus=True,
)


SEED_RESULT_FIELDS = [
    "seed",
    "model_version",
    "train_samples",
    "boundary_ratio",
    "boundary_weight",
    "hard_delay_weight",
    "hard_energy_weight",
    "hidden_layers",
    "learning_rate",
    "epochs",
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
    "global_total_energy_RMSE",
    "global_total_energy_WMAPE",
    "boundary_total_energy_MAE",
    "boundary_total_energy_RMSE",
    "boundary_total_energy_WMAPE",
    "boundary_total_energy_NRMSE",
]

IMPROVEMENT_FIELDS = [
    "seed",
    "boundary_total_delay_WMAPE_base",
    "boundary_total_delay_WMAPE_enhanced",
    "boundary_total_delay_WMAPE_improvement_rate",
    "boundary_total_delay_RMSE_base",
    "boundary_total_delay_RMSE_enhanced",
    "boundary_total_delay_RMSE_improvement_rate",
    "global_total_delay_WMAPE_base",
    "global_total_delay_WMAPE_enhanced",
    "global_total_delay_WMAPE_change_rate",
    "boundary_total_energy_WMAPE_base",
    "boundary_total_energy_WMAPE_enhanced",
    "boundary_total_energy_WMAPE_change_rate",
    "enhanced_better_wmape",
    "enhanced_better_rmse",
    "obvious_global_delay_worsening",
    "obvious_energy_worsening",
]


def write_rows(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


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


def train_and_evaluate(
    problem: SchedulingProblem,
    config: TrialConfig,
    train_rows: list[dict[str, Any]],
    global_test_rows: list[dict[str, Any]],
    boundary_test_rows: list[dict[str, Any]],
    seed: int,
) -> dict[str, Any]:
    weights = target_weights(train_rows, config)
    surrogate = PreviewSurrogate(
        problem,
        config.hidden_layers,
        config.learning_rate,
        config.epochs,
        random_state=seed * 100 + (8 if config.trial_id == "T08" else 0),
        use_region_features=config.use_region_features,
    )
    surrogate.fit(train_rows, weights, np.random.default_rng(seed + 9000))
    metrics, _ = evaluate_model(surrogate, global_test_rows, boundary_test_rows)
    return {
        "seed": seed,
        "model_version": config.model_version,
        "train_samples": config.train_samples,
        "boundary_ratio": config.boundary_ratio,
        "boundary_weight": config.boundary_weight,
        "hard_delay_weight": config.hard_delay_weight,
        "hard_energy_weight": config.hard_energy_weight,
        "hidden_layers": json.dumps(list(config.hidden_layers)),
        "learning_rate": config.learning_rate,
        "epochs": config.epochs,
        **metrics,
    }


def improvement_rows(seed_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    seeds = sorted({int(row["seed"]) for row in seed_rows})
    for seed in seeds:
        base = next(row for row in seed_rows if int(row["seed"]) == seed and row["model_version"] == "Base-DNN")
        enhanced = next(row for row in seed_rows if int(row["seed"]) == seed and row["model_version"] != "Base-DNN")
        wmape_base = float(base["boundary_total_delay_WMAPE"])
        wmape_enhanced = float(enhanced["boundary_total_delay_WMAPE"])
        rmse_base = float(base["boundary_total_delay_RMSE"])
        rmse_enhanced = float(enhanced["boundary_total_delay_RMSE"])
        global_delay_base = float(base["global_total_delay_WMAPE"])
        global_delay_enhanced = float(enhanced["global_total_delay_WMAPE"])
        energy_base = float(base["boundary_total_energy_WMAPE"])
        energy_enhanced = float(enhanced["boundary_total_energy_WMAPE"])
        rows.append(
            {
                "seed": seed,
                "boundary_total_delay_WMAPE_base": wmape_base,
                "boundary_total_delay_WMAPE_enhanced": wmape_enhanced,
                "boundary_total_delay_WMAPE_improvement_rate": (wmape_base - wmape_enhanced) / max(wmape_base, 1e-12),
                "boundary_total_delay_RMSE_base": rmse_base,
                "boundary_total_delay_RMSE_enhanced": rmse_enhanced,
                "boundary_total_delay_RMSE_improvement_rate": (rmse_base - rmse_enhanced) / max(rmse_base, 1e-12),
                "global_total_delay_WMAPE_base": global_delay_base,
                "global_total_delay_WMAPE_enhanced": global_delay_enhanced,
                "global_total_delay_WMAPE_change_rate": (global_delay_enhanced - global_delay_base) / max(global_delay_base, 1e-12),
                "boundary_total_energy_WMAPE_base": energy_base,
                "boundary_total_energy_WMAPE_enhanced": energy_enhanced,
                "boundary_total_energy_WMAPE_change_rate": (energy_enhanced - energy_base) / max(energy_base, 1e-12),
                "enhanced_better_wmape": wmape_enhanced < wmape_base,
                "enhanced_better_rmse": rmse_enhanced < rmse_base,
                "obvious_global_delay_worsening": global_delay_enhanced > 1.10 * global_delay_base,
                "obvious_energy_worsening": energy_enhanced > 1.20 * energy_base,
            }
        )
    avg = {
        "seed": "mean",
        **{
            field: float(np.mean([float(row[field]) for row in rows]))
            for field in IMPROVEMENT_FIELDS
            if field != "seed" and not field.startswith("enhanced_") and not field.startswith("obvious_")
        },
        "enhanced_better_wmape": sum(bool(row["enhanced_better_wmape"]) for row in rows),
        "enhanced_better_rmse": sum(bool(row["enhanced_better_rmse"]) for row in rows),
        "obvious_global_delay_worsening": sum(bool(row["obvious_global_delay_worsening"]) for row in rows),
        "obvious_energy_worsening": sum(bool(row["obvious_energy_worsening"]) for row in rows),
    }
    rows.append(avg)
    return rows


def mean_std_rows(seed_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    metric_fields = [field for field in SEED_RESULT_FIELDS if field.startswith(("global_", "boundary_"))]
    rows = []
    for model_version in ["Base-DNN", T08_CONFIG.model_version]:
        model_rows = [row for row in seed_rows if row["model_version"] == model_version]
        output: dict[str, Any] = {"model_version": model_version, "seed_count": len(model_rows)}
        for field in metric_fields:
            values = np.array([float(row[field]) for row in model_rows], dtype=float)
            output[f"{field}_mean"] = float(np.mean(values))
            output[f"{field}_std"] = float(np.std(values, ddof=0))
            output[f"{field}_mean_std"] = f"{float(np.mean(values)):.6f} ± {float(np.std(values, ddof=0)):.6f}"
        rows.append(output)
    return rows


def plot_figures(seed_rows: list[dict[str, Any]], improvements: list[dict[str, Any]], figure_dir: Path) -> None:
    seeds = sorted({int(row["seed"]) for row in seed_rows})
    base_rows = [row for row in seed_rows if row["model_version"] == "Base-DNN"]
    enhanced_rows = [row for row in seed_rows if row["model_version"] != "Base-DNN"]
    base_rows.sort(key=lambda row: int(row["seed"]))
    enhanced_rows.sort(key=lambda row: int(row["seed"]))
    x = np.arange(len(seeds))
    width = 0.36

    plt.figure(figsize=(8.6, 4.8))
    plt.bar(x - width / 2, [row["boundary_total_delay_WMAPE"] for row in base_rows], width=width, label="Base-DNN")
    plt.bar(x + width / 2, [row["boundary_total_delay_WMAPE"] for row in enhanced_rows], width=width, label="T08 Enhanced-DNN")
    plt.title("多 seed 边界 total_delay WMAPE 稳定性")
    plt.xlabel("seed")
    plt.ylabel("Boundary total_delay WMAPE（越低越好）")
    plt.xticks(x, seeds)
    plt.grid(axis="y", alpha=0.25)
    plt.legend()
    savefig(figure_dir / "fig_stability_boundary_delay_wmape.png")

    plt.figure(figsize=(8.6, 4.8))
    plt.bar(x - width / 2, [row["boundary_total_delay_RMSE"] for row in base_rows], width=width, label="Base-DNN")
    plt.bar(x + width / 2, [row["boundary_total_delay_RMSE"] for row in enhanced_rows], width=width, label="T08 Enhanced-DNN")
    plt.title("多 seed 边界 total_delay RMSE 稳定性")
    plt.xlabel("seed")
    plt.ylabel("Boundary total_delay RMSE（越低越好）")
    plt.xticks(x, seeds)
    plt.grid(axis="y", alpha=0.25)
    plt.legend()
    savefig(figure_dir / "fig_stability_boundary_delay_rmse.png")

    pure_improvements = [row for row in improvements if row["seed"] != "mean"]
    plt.figure(figsize=(8.6, 4.8))
    plt.bar(x - width / 2, [100 * float(row["boundary_total_delay_WMAPE_improvement_rate"]) for row in pure_improvements], width=width, label="WMAPE 改善率")
    plt.bar(x + width / 2, [100 * float(row["boundary_total_delay_RMSE_improvement_rate"]) for row in pure_improvements], width=width, label="RMSE 改善率")
    plt.axhline(0, color="#555555", linewidth=1)
    plt.title("T08 相对 Base-DNN 的边界 total_delay 改善率")
    plt.xlabel("seed")
    plt.ylabel("改善率（%）")
    plt.xticks(x, seeds)
    plt.grid(axis="y", alpha=0.25)
    plt.legend()
    savefig(figure_dir / "fig_stability_delay_improvement_rate.png")

    plt.figure(figsize=(8.6, 4.8))
    plt.bar(x - width / 2, [row["boundary_total_energy_WMAPE"] for row in base_rows], width=width, label="Base-DNN")
    plt.bar(x + width / 2, [row["boundary_total_energy_WMAPE"] for row in enhanced_rows], width=width, label="T08 Enhanced-DNN")
    plt.title("多 seed 边界 total_energy WMAPE 稳定性")
    plt.xlabel("seed")
    plt.ylabel("Boundary total_energy WMAPE（越低越好）")
    plt.xticks(x, seeds)
    plt.grid(axis="y", alpha=0.25)
    plt.legend()
    savefig(figure_dir / "fig_stability_energy_wmape.png")


def write_reports(root: Path, out_dir: Path, seeds: list[int], improvements: list[dict[str, Any]], mean_rows: list[dict[str, Any]]) -> None:
    pure = [row for row in improvements if row["seed"] != "mean"]
    mean = next(row for row in improvements if row["seed"] == "mean")
    better_wmape = int(mean["enhanced_better_wmape"])
    better_rmse = int(mean["enhanced_better_rmse"])
    global_worse = int(mean["obvious_global_delay_worsening"])
    energy_worse = int(mean["obvious_energy_worsening"])
    wmape_improve = float(mean["boundary_total_delay_WMAPE_improvement_rate"])
    rmse_improve = float(mean["boundary_total_delay_RMSE_improvement_rate"])
    energy_change = float(mean["boundary_total_energy_WMAPE_change_rate"])
    recommend_stage2c = better_wmape >= max(2, len(seeds) // 2 + 1) and better_rmse >= max(2, len(seeds) // 2 + 1) and global_worse == 0 and energy_worse == 0

    readme = """# SA-BLEA 第五章阶段2B-Stability 稳定性复核

本目录保存固定 T08 增强代理模型配置的多 seed preview 稳定性复核结果。

本轮不是 formal 正式实验，没有扩大参数搜索，没有覆盖旧 `outputs`，没有修改正文已有 formal 表格。
"""
    (out_dir / "README.md").write_text(readme, encoding="utf-8-sig")

    report = f"""# 增强代理模型稳定性复核报告

## 1. 本轮设置

本轮固定阶段2B推荐配置 `T08 Boundary-Weighted-Delay-Focus-DNN`，不再测试其他参数组合。

复核 seeds：{', '.join(str(seed) for seed in seeds)}。

T08 固定配置：

- train_samples=1200
- boundary_ratio=0.7
- boundary_weight=3.0
- hard_delay_weight=4.0
- hard_energy_weight=2.0
- hidden_layers=[256, 128, 64]
- learning_rate=5e-4
- epochs=150

为保证对比公平，每个 seed 下 Base-DNN 与 T08 使用同一问题实例、同一训练样本规模、同一全局测试集和同一边界测试集。Base-DNN 不使用区域标签和样本加权，T08 使用固定区域标签、边界加权和 Delay-Focus 权重。

## 2. 稳定性结论

- T08 在 `{better_wmape}/{len(seeds)}` 个 seeds 上降低 Boundary total_delay WMAPE。
- T08 在 `{better_rmse}/{len(seeds)}` 个 seeds 上降低 Boundary total_delay RMSE。
- Boundary total_delay WMAPE 平均改善率：`{wmape_improve * 100:.2f}%`。
- Boundary total_delay RMSE 平均改善率：`{rmse_improve * 100:.2f}%`。
- 明显全局 total_delay WMAPE 恶化 seed 数：`{global_worse}`。
- 明显 boundary total_energy WMAPE 恶化 seed 数：`{energy_worse}`。
- Boundary total_energy WMAPE 平均变化率：`{energy_change * 100:.2f}%`。

## 3. 是否建议接入 SA-BLEA 主流程

阶段2B-Stability建议：{"建议进入阶段2C前置接入验证" if recommend_stage2c else "暂不建议直接进入阶段2C，应先保守分析原因"}。

如果进入阶段2C，应继续固定 T08 配置，不再根据稳定性结果调参；阶段2C也应仍标注为 preview-to-formal 前的候选验证，不能直接把本轮结果写作正式最终结论。

## 4. mean ± std 摘要

| model | Boundary delay WMAPE | Boundary delay RMSE | Global delay WMAPE | Boundary energy WMAPE |
|---|---:|---:|---:|---:|
{chr(10).join(f'| {row["model_version"]} | {row["boundary_total_delay_WMAPE_mean_std"]} | {row["boundary_total_delay_RMSE_mean_std"]} | {row["global_total_delay_WMAPE_mean_std"]} | {row["boundary_total_energy_WMAPE_mean_std"]} |' for row in mean_rows)}

## 5. Git 状态

```text
{run_git_status(root)}
```
"""
    (out_dir / "stability_report.md").write_text(report, encoding="utf-8-sig")

    next_step = f"""# 推荐下一步

## 是否进入阶段2C

{"建议进入阶段2C前置接入验证。" if recommend_stage2c else "不建议直接进入阶段2C。"}

理由：T08 在 `{better_wmape}/{len(seeds)}` 个 seeds 上改善边界 total_delay WMAPE，在 `{better_rmse}/{len(seeds)}` 个 seeds 上改善边界 total_delay RMSE；平均 WMAPE 改善率为 `{wmape_improve * 100:.2f}%`，平均 RMSE 改善率为 `{rmse_improve * 100:.2f}%`。

## 若进入阶段2C

固定使用以下配置，不再扩大参数搜索：

- `model_version`: T08 Boundary-Weighted-Delay-Focus-DNN
- `train_samples`: 1200
- `boundary_ratio`: 0.7
- `boundary_weight`: 3.0
- `hard_delay_weight`: 4.0
- `hard_energy_weight`: 2.0
- `hidden_layers`: [256, 128, 64]
- `learning_rate`: 5e-4
- `epochs`: 150

## 若不进入阶段2C

论文中应保守表述为：边界区域标识与 Delay-Focus 加权训练在 preview 中显示出改善边界 total_delay 预测误差的潜力，但多 seed 稳定性仍需进一步验证，因此当前正文可保留 Base-DNN 结果，并将增强代理模型作为后续优化方向。

## 重要边界

本轮仍然不是 formal 正式实验；不得直接把本轮 preview 稳定性结果写成最终论文结论。
"""
    (out_dir / "recommended_next_step.md").write_text(next_step, encoding="utf-8-sig")


def main() -> None:
    setup_matplotlib()
    parser = argparse.ArgumentParser(description="Stability preview for fixed T08 enhanced surrogate")
    parser.add_argument("--root", default=".")
    parser.add_argument("--timestamp", default=datetime.now().strftime("%Y%m%d_%H%M%S"))
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--tasks", type=int, default=8)
    parser.add_argument("--global-test-samples", type=int, default=400)
    parser.add_argument("--boundary-test-samples", type=int, default=400)
    args = parser.parse_args()

    root = Path(args.root).resolve()
    seeds = [int(value.strip()) for value in args.seeds.split(",") if value.strip()]
    out_dir = root / "outputs" / f"preview_sablea_stage2B_stability_{args.timestamp}"
    figure_dir = out_dir / "generated_figures"
    figure_dir.mkdir(parents=True, exist_ok=True)

    seed_results: list[dict[str, Any]] = []
    for seed in seeds:
        problem = SchedulingProblem.random(args.tasks, np.random.default_rng(seed))
        train_rows = make_rows(problem, T08_CONFIG.train_samples, T08_CONFIG.boundary_ratio, np.random.default_rng(seed + 1000))
        global_test_rows = make_rows(problem, args.global_test_samples, 0.0, np.random.default_rng(seed + 2000))
        boundary_test_rows = make_rows(problem, args.boundary_test_samples, 1.0, np.random.default_rng(seed + 3000))

        base_rows = [
            {
                **row,
                "is_hard_delay": False,
                "is_hard_energy": False,
            }
            for row in train_rows
        ]
        seed_results.append(train_and_evaluate(problem, BASE_CONFIG, base_rows, global_test_rows, boundary_test_rows, seed))

        enhanced_rows = [
            {
                **row,
                "is_hard_delay": False,
                "is_hard_energy": False,
            }
            for row in train_rows
        ]
        identify_hard_samples(
            problem,
            enhanced_rows,
            T08_CONFIG.hidden_layers,
            T08_CONFIG.learning_rate,
            min(T08_CONFIG.epochs, 100),
            seed + 4000,
        )
        seed_results.append(train_and_evaluate(problem, T08_CONFIG, enhanced_rows, global_test_rows, boundary_test_rows, seed))

    improvements = improvement_rows(seed_results)
    mean_rows = mean_std_rows(seed_results)
    mean_fields = ["model_version", "seed_count"]
    for key in mean_rows[0]:
        if key not in mean_fields:
            mean_fields.append(key)

    write_rows(out_dir / "surrogate_stability_seed_results.csv", seed_results, SEED_RESULT_FIELDS)
    write_rows(out_dir / "surrogate_stability_improvement_rates.csv", improvements, IMPROVEMENT_FIELDS)
    write_rows(out_dir / "surrogate_stability_mean_std.csv", mean_rows, mean_fields)
    plot_figures(seed_results, improvements, figure_dir)
    write_reports(root, out_dir, seeds, improvements, mean_rows)

    mean = next(row for row in improvements if row["seed"] == "mean")
    print(out_dir)
    print(f"seeds={len(seeds)}")
    print(f"better_wmape={mean['enhanced_better_wmape']}")
    print(f"better_rmse={mean['enhanced_better_rmse']}")
    print(f"wmape_improvement={float(mean['boundary_total_delay_WMAPE_improvement_rate']):.6f}")
    print(f"rmse_improvement={float(mean['boundary_total_delay_RMSE_improvement_rate']):.6f}")


if __name__ == "__main__":
    main()
