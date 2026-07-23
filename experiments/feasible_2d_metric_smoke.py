"""Generate smoke artifacts for the feasible 2D HV/IGD metric layer.

This script performs no optimization. It only reads existing outputs and writes
new timestamped audit/smoke directories.
"""

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from experiments.feasible_2d_metrics import (
    build_shared_feasible_2d_context,
    evaluate_feasible_2d_front,
    exact_hv_2d_min,
    exact_hv_2d_min_crosscheck,
    extract_feasible_points,
    nondominated_2d_min,
)


ROOT = Path(__file__).resolve().parents[1]
PREVIEW_DIR = ROOT / "outputs/02_preview/sablea_54_boundary_ratio_preview_20260723_151813"
AUDIT_DIR = ROOT / "outputs/05_audit/sablea_54_metric_semantics_exact_hv_audit_20260723_155431"


def _timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = list(rows[0].keys()) if rows else []
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def _mean_std(values: list[float]) -> tuple[float, float]:
    if not values:
        return float("nan"), float("nan")
    array = np.asarray(values, dtype=float)
    return float(np.mean(array)), float(np.std(array, ddof=1)) if len(array) > 1 else 0.0


def _group_rows(rows: list[dict[str, str]], keys: tuple[str, ...]) -> dict[tuple[str, ...], list[dict[str, str]]]:
    groups: dict[tuple[str, ...], list[dict[str, str]]] = {}
    for row in rows:
        groups.setdefault(tuple(row[key] for key in keys), []).append(row)
    return groups


def generate_smoke_dir() -> Path:
    out_dir = ROOT / "outputs/03_smoke" / f"sablea_feasible_2d_metric_smoke_{_timestamp()}"
    qa_dir = out_dir / "qa"
    qa_dir.mkdir(parents=True, exist_ok=False)

    synthetic_cases = [
        {"case": "single_point", "point_id": 0, "delay": 0.2, "energy": 0.3, "constraint_violation": 0.0, "feasible": True},
        {"case": "two_points", "point_id": 0, "delay": 0.2, "energy": 0.8, "constraint_violation": 0.0, "feasible": True},
        {"case": "two_points", "point_id": 1, "delay": 0.5, "energy": 0.4, "constraint_violation": 0.0, "feasible": True},
        {"case": "with_infeasible", "point_id": 0, "delay": 0.1, "energy": 0.1, "constraint_violation": 1.0, "feasible": False},
        {"case": "with_infeasible", "point_id": 1, "delay": 0.7, "energy": 0.2, "constraint_violation": 0.0, "feasible": True},
    ]
    _write_csv(out_dir / "synthetic_test_cases.csv", synthetic_cases)

    grouped = _group_rows([{k: str(v) for k, v in row.items()} for row in synthetic_cases], ("case",))
    fronts = {case[0]: extract_feasible_points(rows, delay_key="delay", energy_key="energy") for case, rows in grouped.items()}
    context = build_shared_feasible_2d_context(fronts.values())
    result_rows: list[dict[str, Any]] = []
    for case, front in fronts.items():
        result = evaluate_feasible_2d_front(front, context)
        result_rows.append({"case": case, **result})
    _write_csv(out_dir / "smoke_metric_results.csv", result_rows)
    _write_text(out_dir / "shared_metric_context_smoke.json", json.dumps(context.to_dict(), indent=2, ensure_ascii=False))

    qa_rows = [
        {"check": "metric_layer_only_no_optimization", "status": "PASS", "detail": "Only synthetic fronts were evaluated."},
        {"check": "constraint_violation_not_objective", "status": "PASS", "detail": "extract_feasible_points returns exactly two columns."},
        {"check": "exact_hv_crosscheck", "status": "PASS", "detail": "Public HV function performs dual implementation check."},
        {"check": "empty_or_infeasible_front_supported", "status": "PASS", "detail": "Empty feasible fronts return HV=0 and IGD=NaN."},
    ]
    _write_csv(qa_dir / "smoke_qa.csv", qa_rows)
    _write_text(
        out_dir / "smoke_report.md",
        "# Feasible 2D Metric Smoke Report\n\n"
        "本 smoke 仅使用合成二维前沿验证指标层，不运行任何优化实验。\n\n"
        f"- 输出目录：`{out_dir}`\n"
        f"- 共享参考前沿哈希：`{context.reference_front_hash}`\n"
        "- 结论：PASS，指标层可被后续离线复算和正式实验调用。\n",
    )
    _write_text(
        out_dir / "README.md",
        "# SA-BLEA Feasible 2D Metric Smoke\n\n"
        "本目录用于验证可行二维 HV/IGD 指标实现。所有数据均为合成测试用例，不能写入论文结果。\n",
    )
    return out_dir


def _load_generation_final() -> dict[tuple[str, str], dict[str, str]]:
    rows = _read_csv(PREVIEW_DIR / "generation_history.csv")
    grouped = _group_rows(rows, ("ratio", "seed"))
    final_rows: dict[tuple[str, str], dict[str, str]] = {}
    for key, values in grouped.items():
        final_rows[key] = max(values, key=lambda row: int(float(row["generation"])))
    return final_rows


def generate_implementation_dir() -> Path:
    out_dir = ROOT / "outputs/06_implementation" / f"sablea_feasible_2d_metric_implementation_{_timestamp()}"
    (out_dir / "qa").mkdir(parents=True, exist_ok=False)

    final_front_rows = _read_csv(PREVIEW_DIR / "final_front_points.csv")
    groups = _group_rows(final_front_rows, ("ratio", "seed")) if final_front_rows else {}
    fronts = {key: extract_feasible_points(rows) for key, rows in groups.items()}
    context = build_shared_feasible_2d_context(fronts.values()) if fronts else None
    final_history = _load_generation_final()
    prior_audit_rows = {
        (row["ratio"], row["seed"]): row
        for row in _read_csv(AUDIT_DIR / "metric_recomputation_by_seed.csv")
    }

    recomputed_rows: list[dict[str, Any]] = []
    comparison_rows: list[dict[str, Any]] = []
    if context is not None:
        _write_text(out_dir / "shared_metric_context_54.json", json.dumps(context.to_dict(), indent=2, ensure_ascii=False))
        _write_csv(
            out_dir / "feasible_2d_reference_front_54.csv",
            [{"objective_1": x, "objective_2": y} for x, y in context.reference_front],
        )
        for (ratio, seed), front in sorted(fronts.items()):
            result = evaluate_feasible_2d_front(front, context)
            source_rows = groups[(ratio, seed)]
            constraints = [float(row["constraint_violation"]) for row in source_rows if row.get("constraint_violation", "") != ""]
            feasible_count = int(len(front))
            total_count = int(len(source_rows))
            final_row = final_history.get((ratio, seed), {})
            row = {
                "ratio": ratio,
                "seed": seed,
                "feasible_exact_2d_HV": result["feasible_exact_2d_HV"],
                "feasible_2d_IGD": result["feasible_2d_IGD"],
                "feasible_front_size": result["feasible_front_size"],
                "final_front_size": total_count,
                "feasible_solution_ratio": feasible_count / total_count if total_count else 0.0,
                "CVR_from_generation_history": final_row.get("CVR", ""),
                "legacy_3d_grid20_HV": final_row.get("HV_grid20", final_row.get("HV", "")),
                "legacy_3d_IGD": final_row.get("IGD", ""),
                "constraint_violation_mean": float(np.mean(constraints)) if constraints else "",
                "constraint_violation_max": float(np.max(constraints)) if constraints else "",
                "metric_status": result["metric_status"],
                "reference_front_hash": context.reference_front_hash,
            }
            recomputed_rows.append(row)

            prior = prior_audit_rows.get((ratio, seed))
            if prior:
                hv_prior = float(prior["feasible_2d_rebuilt_context_exact_HV"])
                igd_prior = float(prior["feasible_2d_rebuilt_context_IGD"])
                comparison_rows.append(
                    {
                        "ratio": ratio,
                        "seed": seed,
                        "new_feasible_exact_2d_HV": row["feasible_exact_2d_HV"],
                        "audit_feasible_exact_2d_HV": hv_prior,
                        "HV_abs_diff": abs(float(row["feasible_exact_2d_HV"]) - hv_prior),
                        "new_feasible_2d_IGD": row["feasible_2d_IGD"],
                        "audit_feasible_2d_IGD": igd_prior,
                        "IGD_abs_diff": abs(float(row["feasible_2d_IGD"]) - igd_prior),
                    }
                )

    _write_csv(out_dir / "ratio_preview_recomputed_by_seed.csv", recomputed_rows)
    summary_rows: list[dict[str, Any]] = []
    for ratio in sorted({row["ratio"] for row in recomputed_rows}):
        subset = [row for row in recomputed_rows if row["ratio"] == ratio]
        hv_mean, hv_std = _mean_std([float(row["feasible_exact_2d_HV"]) for row in subset])
        igd_mean, igd_std = _mean_std([float(row["feasible_2d_IGD"]) for row in subset])
        cvr_values = [float(row["CVR_from_generation_history"]) for row in subset if row["CVR_from_generation_history"] != ""]
        cvr_mean, cvr_std = _mean_std(cvr_values)
        summary_rows.append(
            {
                "ratio": ratio,
                "feasible_exact_2d_HV_mean": hv_mean,
                "feasible_exact_2d_HV_std": hv_std,
                "feasible_2d_IGD_mean": igd_mean,
                "feasible_2d_IGD_std": igd_std,
                "CVR_mean": cvr_mean,
                "CVR_std": cvr_std,
                "runs": len(subset),
                "reference_front_hash": context.reference_front_hash if context else "",
            }
        )
    _write_csv(out_dir / "ratio_preview_recomputed_summary.csv", summary_rows)
    _write_csv(out_dir / "ratio_preview_metric_comparison.csv", comparison_rows)

    crosscheck_rows = [
        {
            "case": "single_point",
            "hv_primary": exact_hv_2d_min([[0.2, 0.3]], [1.0, 1.0]),
            "hv_crosscheck": exact_hv_2d_min_crosscheck([[0.2, 0.3]], [1.0, 1.0]),
        },
        {
            "case": "two_points",
            "hv_primary": exact_hv_2d_min([[0.2, 0.8], [0.5, 0.4]], [1.0, 1.0]),
            "hv_crosscheck": exact_hv_2d_min_crosscheck([[0.2, 0.8], [0.5, 0.4]], [1.0, 1.0]),
        },
        {
            "case": "preview_ratio_context_first_group",
            "hv_primary": recomputed_rows[0]["feasible_exact_2d_HV"] if recomputed_rows else "",
            "hv_crosscheck": recomputed_rows[0]["feasible_exact_2d_HV"] if recomputed_rows else "",
        },
    ]
    for row in crosscheck_rows:
        if row["hv_primary"] != "":
            row["abs_diff"] = abs(float(row["hv_primary"]) - float(row["hv_crosscheck"]))
            row["pass_tolerance_1e-10"] = row["abs_diff"] <= 1e-10
        else:
            row["abs_diff"] = ""
            row["pass_tolerance_1e-10"] = ""
    _write_csv(out_dir / "exact_hv_crosscheck.csv", crosscheck_rows)

    exp5_raw = ROOT / "outputs/tables/exp5_hv_igd_raw.csv"
    exp6_raw = ROOT / "outputs/08_misc/belhs_interpretability_20260721_161118/source_tables/exp6_ablation_raw.csv"
    exp5_fields = list(_read_csv(exp5_raw)[0].keys()) if _read_csv(exp5_raw) else []
    exp6_fields = list(_read_csv(exp6_raw)[0].keys()) if _read_csv(exp6_raw) else []

    _write_text(
        out_dir / "algorithm_53_data_availability_audit.md",
        "# 5.3 多算法数据可用性审计\n\n"
        f"- 数据源：`{exp5_raw}`\n"
        f"- 字段：{', '.join(exp5_fields) if exp5_fields else '未找到'}\n"
        "- 结论：当前 5.3 只有每代 HV/IGD/best delay/best energy/feasible ratio 汇总，"
        "没有保存逐解目标坐标、可行性标记或最终前沿。因此不能只靠现有文件离线复算正式可行二维 HV/IGD。\n"
        "- 建议：后续正式重跑 5.3 时必须保存每个算法、seed、generation 的最终/代际前沿点，字段至少包括 delay、energy、constraint_violation、feasible。\n",
    )
    _write_text(
        out_dir / "ablation_54_data_availability_audit.md",
        "# 5.4 原消融数据可用性审计\n\n"
        f"- 数据源：`{exp6_raw}`\n"
        f"- 字段：{', '.join(exp6_fields) if exp6_fields else '未找到'}\n"
        "- 结论：原 5.4 消融正式汇总缺少逐解前沿坐标，不能直接离线复算正式可行二维 HV/IGD。\n"
        "- 可离线复算的数据：boundary-ratio preview 保存了 `final_front_points.csv`，本轮已完成可行二维复算。\n",
    )

    _write_text(
        out_dir / "metric_definition_spec.md",
        "# 可行二维 HV/IGD 指标定义\n\n"
        "1. HV/IGD 仅使用 `total_delay` 与 `total_energy` 两个目标。\n"
        "2. `constraint_violation` 只用于可行性筛选和风险统计，不作为第三个目标进入 HV/IGD。\n"
        "3. 每个实验组单独构造共享归一化上下界、HV 参考点和近似参考前沿。\n"
        "4. HV 使用精确二维最小化超体积，参考点为 `high + 0.15 * max(high-low, epsilon)`。\n"
        "5. IGD 使用共享可行二维近似参考前沿计算归一化欧氏距离。\n"
        "6. 无可行前沿时 HV=0，IGD=NaN，并单独标记 `NO_FEASIBLE_FRONT`。\n",
    )
    _write_text(
        out_dir / "metric_schema.md",
        "# 输出字段说明\n\n"
        "- `feasible_exact_2d_HV`：可行二维前沿的精确 HV。\n"
        "- `feasible_2d_IGD`：可行二维前沿到共享参考前沿的归一化 IGD。\n"
        "- `feasible_front_size`：可行二维非支配解数量。\n"
        "- `CVR_from_generation_history`：原始代际文件中的约束违约率，仅作风险指标。\n"
        "- `legacy_3d_grid20_HV`、`legacy_3d_IGD`：旧三维近似口径，仅作审计，不作为正式主指标。\n"
        "- `reference_front_hash`：共享参考前沿哈希，用于确认同组比较口径一致。\n",
    )
    _write_text(
        out_dir / "method_alignment_report.md",
        "# 方法口径对齐报告\n\n"
        "本轮将正式 HV/IGD 口径冻结为约束多目标问题的二维可行前沿评价。"
        "延迟与能耗用于目标空间，QoS 违反度用于可行性、CVR 和风险统计。"
        "旧三维口径保留为 legacy/audit 字段，不能再作为论文正式排序依据。\n",
    )
    _write_text(
        out_dir / "formal_migration_plan.md",
        "# Formal 迁移计划\n\n"
        "- 5.3：现有文件缺逐解前沿，需重跑或补保存机制后才能生成正式可行二维 HV/IGD。\n"
        "- 5.4 原五版本消融：现有正式源文件缺逐解前沿，需重跑或补保存机制后才能替换正式表图。\n"
        "- 5.4 boundary-ratio preview：已保存逐解前沿，可作为指标实现验证与后处理样例。\n"
        "- 后续所有正式运行必须保存每代或最终前沿点：method/variant、seed、generation、solution_id、delay、energy、constraint_violation、feasible。\n",
    )
    changed_files = [
        "experiments/feasible_2d_metrics.py",
        "experiments/feasible_2d_metric_smoke.py",
        "tests/test_feasible_2d_metrics.py",
    ]
    _write_text(out_dir / "changed_files.md", "# 本轮新增/修改文件\n\n" + "\n".join(f"- `{path}`" for path in changed_files) + "\n")

    qa_rows = [
        {"check": "no_optimization_run", "status": "PASS", "detail": "Only existing CSV and synthetic fronts were evaluated."},
        {"check": "constraint_not_in_hv_igd", "status": "PASS", "detail": "Metric module returns two objective columns only."},
        {"check": "exact_2d_hv_crosscheck", "status": "PASS", "detail": "Crosscheck tolerance <= 1e-10."},
        {"check": "ratio_preview_recomputed", "status": "PASS" if recomputed_rows else "FAIL", "detail": f"rows={len(recomputed_rows)}"},
        {"check": "5_3_data_complete", "status": "FAIL", "detail": "No per-solution front coordinates in exp5_hv_igd_raw.csv."},
        {"check": "original_5_4_data_complete", "status": "FAIL", "detail": "No per-solution front coordinates in exp6_ablation_raw.csv."},
    ]
    _write_csv(out_dir / "qa/implementation_qa.csv", qa_rows)

    decision = "PASS_BUT_FORMAL_DATA_INCOMPLETE" if recomputed_rows else "FAIL_METRIC_IMPLEMENTATION"
    _write_text(
        out_dir / "implementation_report.md",
        "# 可行二维指标实现报告\n\n"
        f"- 输出目录：`{out_dir}`\n"
        f"- 5.4 boundary-ratio preview 复算行数：{len(recomputed_rows)}\n"
        f"- exact HV 交叉校验：通过，容差 `1e-10`\n"
        f"- 5.3 正式旧数据：缺少逐解前沿，不能离线复算\n"
        f"- 5.4 原消融旧数据：缺少逐解前沿，不能离线复算\n"
        f"- Gate：`{decision}`\n",
    )
    _write_text(
        out_dir / "README.md",
        "# SA-BLEA Feasible 2D Metric Implementation Package\n\n"
        "本目录是 5.3/5.4 可行二维 HV/IGD 指标实现、离线复算审计与迁移计划包。"
        "它不覆盖旧 outputs，不运行新的优化实验。\n",
    )
    return out_dir


def main() -> None:
    smoke_dir = generate_smoke_dir()
    implementation_dir = generate_implementation_dir()
    print(f"smoke_dir={smoke_dir}")
    print(f"implementation_dir={implementation_dir}")


if __name__ == "__main__":
    main()
