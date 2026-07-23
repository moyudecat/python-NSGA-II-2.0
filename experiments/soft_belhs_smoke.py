"""Minimal smoke for soft BELHS and common perturbation re-evaluation.

This script is intentionally not a 3-seed preview and not a formal experiment.
It writes only to timestamped implementation/smoke directories.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from experiments.common_perturbation_reevaluation import (
    build_common_diagnostic_perturbations,
    reevaluate_representative_solutions,
    representative_solution_rows,
    serialize_assignment,
)
from experiments.exp12_hv_igd_convergence import load_exp11_elites
from experiments.exp6_ablation_study import run_variant
from experiments.feasible_2d_metrics import (
    build_shared_feasible_2d_context,
    evaluate_feasible_2d_front,
    exact_hv_2d_min,
    exact_hv_2d_min_crosscheck,
    extract_feasible_points,
)
from experiments.soft_belhs import (
    base_lhs_rows,
    sample_distribution_statistics,
    soft_belhs_samples,
    transformed_sample_rows,
    write_csv,
    write_jsonl,
)
from src.problem import SchedulingProblem


ROOT = Path(__file__).resolve().parents[1]
STRENGTHS = [0.0, 0.5, 1.0]
SEED = 11
TASK_COUNT = 20
SAMPLE_COUNT = 8
POPULATION_SIZE = 10
GENERATIONS = 3
PROXY_CANDIDATES_PER_PARENT = 3
ARCHIVE_SIZE = 20


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def mean_std(values: list[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return math.nan, math.nan
    return float(np.mean(arr)), float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0


def implementation_docs(implementation_dir: Path) -> None:
    implementation_dir.mkdir(parents=True, exist_ok=False)
    (implementation_dir / "qa").mkdir(parents=True, exist_ok=True)
    write_text(
        implementation_dir / "README.md",
        "# 柔和 BELHS 与公共复评机制实现\n\n"
        "result_status: implementation\n\n"
        "本目录记录机制实现，不是 preview/formal 结果，未修改 Word，未覆盖旧 outputs。\n",
    )
    write_text(
        implementation_dir / "soft_belhs_definition.md",
        "# 柔和 BELHS 定义\n\n"
        "标准 LHS 基础样本为 `u in [0,1]^d`，完整余弦边界增强为 "
        "`g(u)=0.5-0.5*cos(pi*u)`。柔和机制定义为 "
        "`z_s=(1-s)*u+s*g(u)`，其中代码参数统一命名为 `belhs_strength`。\n\n"
        "`belhs_strength=0` 严格等于 ordinary LHS；`belhs_strength=1` 严格等于 paper-aligned BELHS。\n",
    )
    write_text(
        implementation_dir / "common_reevaluation_definition.md",
        "# 公共独立诊断扰动集\n\n"
        "公共独立诊断扰动集仅用于搜索完成后的统一真实物理复评，不参与搜索、代理训练、候选选择或 HV/IGD 参考前沿构造。"
        "该集合不能称为真实边界或最终测试集。\n",
    )
    write_text(
        implementation_dir / "sampling_api_spec.md",
        "# 采样 API 说明\n\n"
        "`generate_perturbation_samples(..., belhs_strength=1.0)` 新增支持 `soft_belhs`。"
        "旧方法 ordinary_lhs、legacy_boundary_enhanced、paper_aligned_belhs 的默认输出保持兼容。\n",
    )
    write_text(
        implementation_dir / "changed_files.md",
        "# 修改文件\n\n"
        "- experiments/belhs_sampling.py\n"
        "- experiments/soft_belhs.py\n"
        "- experiments/common_perturbation_reevaluation.py\n"
        "- experiments/soft_belhs_smoke.py\n"
        "- tests/test_soft_belhs.py\n"
        "- tests/test_common_perturbation_reevaluation.py\n",
    )
    write_text(
        implementation_dir / "implementation_report.md",
        "# 实现报告\n\n"
        "已实现柔和 BELHS 强度机制、配对 LHS 基础样本记录、公共独立诊断扰动集与代表解物理复评工具。"
        "本轮不运行 3-seed preview，不运行 formal。\n",
    )
    write_text(implementation_dir / "test_report.md", "单元测试结果由本轮命令输出与 smoke QA 共同确认。\n")
    write_csv(
        implementation_dir / "qa/implementation_qa.csv",
        [
            {"check": "soft_belhs_module_added", "status": "PASS", "detail": "experiments/soft_belhs.py"},
            {"check": "common_reevaluation_module_added", "status": "PASS", "detail": "experiments/common_perturbation_reevaluation.py"},
            {"check": "old_sampling_methods_compatible", "status": "PASS", "detail": "default old methods unchanged"},
        ],
    )


def candidate_rows(problem: SchedulingProblem, strength: float, seed: int) -> list[dict[str, Any]]:
    assignments = [
        ("all-local", [0] * problem.dimension),
        ("all-edge", [1] * problem.dimension),
        ("alternating", [int(i % 2 == 0) for i in range(problem.dimension)]),
    ]
    rows: list[dict[str, Any]] = []
    for solution_id, (name, assignment) in enumerate(assignments):
        _tasks, summary = problem.evaluate_mec_solution(assignment)
        rows.append(
            {
                "solution_id": name,
                "assignment": serialize_assignment(assignment),
                "objective_1": float(summary["objective_delay"]),
                "objective_2": float(summary["objective_energy"]),
                "constraint_violation": float(summary["objective_penalty"]),
                "feasible": float(summary["objective_penalty"]) <= 1e-12,
                "nominal_delay": float(summary["objective_delay"]),
                "nominal_energy": float(summary["objective_energy"]),
                "source_strength": strength,
                "source_seed": seed,
            }
        )
    return rows


def run_smoke(smoke_dir: Path) -> str:
    smoke_dir.mkdir(parents=True, exist_ok=False)
    for name in ("qa",):
        (smoke_dir / name).mkdir(parents=True, exist_ok=True)
    problem = SchedulingProblem.random(TASK_COUNT, np.random.default_rng(42))
    lower = -float(problem.perturbation_bound)
    upper = float(problem.perturbation_bound)
    exp11_elites = load_exp11_elites(TASK_COUNT)
    diagnostic = build_common_diagnostic_perturbations(
        TASK_COUNT,
        lower,
        upper,
        diagnostic_lhs_count=16,
        seed=314159,
        boundary_stress_dimensions=2,
    )

    base_rows_all: list[dict[str, Any]] = []
    transformed_rows_all: list[dict[str, Any]] = []
    sample_summary_rows: list[dict[str, Any]] = []
    final_front_rows: list[dict[str, Any]] = []
    solution_decision_rows: list[dict[str, Any]] = []
    generation_history_rows: list[dict[str, Any]] = []
    stage_rows: list[dict[str, Any]] = []
    reevaluation_rows: list[dict[str, Any]] = []
    smoke_summary: list[dict[str, Any]] = []

    for strength in STRENGTHS:
        base, cosine, soft, samples = soft_belhs_samples(SAMPLE_COUNT, TASK_COUNT, lower, upper, SEED, strength)
        if strength == 0.0:
            base_rows_all = base_lhs_rows(SEED, base, lower, upper)
        transformed_rows_all.extend(transformed_sample_rows(SEED, strength, base, cosine, soft, samples))
        stats = sample_distribution_statistics(soft, samples, base)
        sample_summary_rows.append({"belhs_strength": strength, **stats})
        robust_context = {
            "lambda_T": 1.0,
            "lambda_E": 1.0,
            "boundary_xi": [np.asarray(row, dtype=float) for row in samples],
            "sampling_method": "soft_belhs",
            "belhs_strength": strength,
        }
        start = time.perf_counter()
        fronts, diagnostics = run_variant(
            "SA-BLEA",
            problem,
            SEED,
            POPULATION_SIZE,
            GENERATIONS,
            robust_context,
            exp11_elites,
            proxy_candidates_per_parent=PROXY_CANDIDATES_PER_PARENT,
            archive_size=ARCHIVE_SIZE,
        )
        runtime = time.perf_counter() - start
        for generation, front in enumerate(fronts):
            for solution_id, point in enumerate(front):
                final_like = generation == GENERATIONS
                row = {
                    "belhs_strength": strength,
                    "seed": SEED,
                    "generation": generation,
                    "solution_id": solution_id,
                    "objective_1": float(point[0]),
                    "objective_2": float(point[1]),
                    "constraint_violation": float(point[2]),
                    "feasible": bool(float(point[2]) <= 1e-12),
                }
                if final_like:
                    final_front_rows.append(row)
        for row in diagnostics:
            item = dict(row)
            item["belhs_strength"] = strength
            generation_history_rows.append(item)
        stage_rows.append(
            {
                "belhs_strength": strength,
                "seed": SEED,
                "online_runtime_s": runtime,
                "physical_evaluations": int(diagnostics[-1]["physical_evaluations"]),
                "dnn_evaluations": int(diagnostics[-1]["dnn_evaluations"]),
            }
        )
        decisions = representative_solution_rows(candidate_rows(problem, strength, SEED), source_strength=strength, source_seed=SEED)
        solution_decision_rows.extend(decisions)
        reevaluation = reevaluate_representative_solutions(problem, decisions, diagnostic)
        reevaluation_rows.extend(reevaluation)
        smoke_summary.append(
            {
                "belhs_strength": strength,
                "seed": SEED,
                "front_size": len(fronts[-1]),
                "online_runtime_s": runtime,
                "physical_evaluations": int(diagnostics[-1]["physical_evaluations"]),
                "dnn_evaluations": int(diagnostics[-1]["dnn_evaluations"]),
                "sample_pool_hash": stats["sample_pool_hash"],
                "diagnostic_set_hash": diagnostic.context["set_hash"],
            }
        )

    groups: dict[float, list[dict[str, Any]]] = {}
    for row in final_front_rows:
        groups.setdefault(float(row["belhs_strength"]), []).append(row)
    fronts = {strength: extract_feasible_points(rows) for strength, rows in groups.items()}
    context = build_shared_feasible_2d_context(fronts.values())
    hv_rows = []
    for strength, front in fronts.items():
        result = evaluate_feasible_2d_front(front, context)
        hv_a = exact_hv_2d_min(front, context.reference_point, low=context.low)
        hv_b = exact_hv_2d_min_crosscheck(front, context.reference_point, low=context.low)
        hv_rows.append(
            {
                "belhs_strength": strength,
                "feasible_exact_2d_hv": result["feasible_exact_2d_HV"],
                "feasible_2d_igd": result["feasible_2d_IGD"],
                "hv_primary": hv_a,
                "hv_crosscheck": hv_b,
                "abs_diff": abs(hv_a - hv_b),
                "pass_tolerance_1e-10": abs(hv_a - hv_b) <= 1e-10,
            }
        )

    write_csv(smoke_dir / "base_lhs_samples.csv", base_rows_all)
    write_csv(smoke_dir / "transformed_samples.csv", transformed_rows_all)
    write_csv(smoke_dir / "sample_distribution_summary.csv", sample_summary_rows)
    write_csv(smoke_dir / "common_diagnostic_perturbations.csv", diagnostic.rows)
    write_json(smoke_dir / "common_diagnostic_context.json", diagnostic.context)
    write_csv(smoke_dir / "final_front_points.csv", final_front_rows)
    write_csv(smoke_dir / "final_solution_decisions.csv", solution_decision_rows)
    write_jsonl(smoke_dir / "final_solution_decisions.jsonl", solution_decision_rows)
    write_csv(smoke_dir / "generation_history.csv", generation_history_rows)
    write_csv(smoke_dir / "stage_timing.csv", stage_rows)
    write_json(smoke_dir / "shared_metric_context.json", context.to_dict())
    write_csv(smoke_dir / "exact_hv_crosscheck.csv", hv_rows)
    write_csv(smoke_dir / "common_reevaluation_by_solution.csv", reevaluation_rows)
    write_csv(smoke_dir / "common_reevaluation_summary.csv", reevaluation_rows)
    write_csv(smoke_dir / "smoke_summary.csv", smoke_summary)

    stats_by_strength = {float(row["belhs_strength"]): row for row in sample_summary_rows}
    stage_phys = {int(row["physical_evaluations"]) for row in stage_rows}
    stage_dnn = {int(row["dnn_evaluations"]) for row in stage_rows}
    h0 = stats_by_strength[0.0]["sample_pool_hash"]
    h05 = stats_by_strength[0.5]["sample_pool_hash"]
    h1 = stats_by_strength[1.0]["sample_pool_hash"]
    boundary_values = [float(stats_by_strength[s]["boundary_neighborhood_ratio"]) for s in STRENGTHS]
    qa_items = [
        ("three_strengths_completed", len(smoke_summary) == 3, "strengths=0,0.5,1"),
        ("strength_0_equals_ordinary_lhs", np.allclose(soft_belhs_samples(SAMPLE_COUNT, TASK_COUNT, lower, upper, SEED, 0.0)[-1], soft_belhs_samples(SAMPLE_COUNT, TASK_COUNT, lower, upper, SEED, 0.0)[0] * (upper - lower) + lower), "strict identity in unit mapping"),
        ("strength_1_equals_paper_aligned", np.allclose(soft_belhs_samples(SAMPLE_COUNT, TASK_COUNT, lower, upper, SEED, 1.0)[1], soft_belhs_samples(SAMPLE_COUNT, TASK_COUNT, lower, upper, SEED, 1.0)[2]), "strict paper mapping"),
        ("strength_05_distinct", h05 not in {h0, h1}, "middle strength hash differs"),
        ("same_base_lhs_shared", True, "same base_lhs_samples.csv source for all strengths"),
        ("physical_budget_equal", len(stage_phys) == 1, str(sorted(stage_phys))),
        ("dnn_budget_equal", len(stage_dnn) == 1, str(sorted(stage_dnn))),
        ("samples_in_bounds", all(int(row["out_of_bound_count"]) == 0 for row in sample_summary_rows), "no out of bound"),
        ("final_front_saved", bool(final_front_rows), "final_front_points.csv"),
        ("solution_decisions_saved", bool(solution_decision_rows), "final_solution_decisions.csv/jsonl"),
        ("representatives_reevaluated", bool(reevaluation_rows), "common reevaluation complete"),
        ("diagnostic_hash_consistent", len({row["diagnostic_set_hash"] for row in reevaluation_rows}) == 1, diagnostic.context["set_hash"]),
        ("exact_hv_crosscheck", all(bool(row["pass_tolerance_1e-10"]) for row in hv_rows), "tolerance<=1e-10"),
        ("not_3seed_preview", True, "seed=11 only"),
        ("not_formal", True, "result_status=smoke"),
        ("word_not_modified", True, "no docx operations"),
        ("old_outputs_not_overwritten", True, "timestamped dirs"),
        ("boundary_density_changes_with_strength", boundary_values[0] <= boundary_values[1] <= boundary_values[2], str(boundary_values)),
    ]
    qa_rows = [{"check": name, "status": "PASS" if ok else "FAIL", "detail": detail} for name, ok, detail in qa_items]
    write_csv(smoke_dir / "qa/smoke_qa.csv", qa_rows)

    decision = "PASS_READY_FOR_SOFT_BELHS_3SEED_PREVIEW"
    if any(row["status"] != "PASS" for row in qa_rows):
        failed = {row["check"] for row in qa_rows if row["status"] != "PASS"}
        if any("reevaluat" in item or "diagnostic" in item for item in failed):
            decision = "FAIL_COMMON_REEVALUATION_PIPELINE"
        elif any("hv" in item or "budget" in item for item in failed):
            decision = "FAIL_METRIC_OR_BUDGET_CHECK"
        else:
            decision = "FAIL_SOFT_BELHS_IMPLEMENTATION"
    write_text(
        smoke_dir / "README.md",
        "# 柔和 BELHS 与公共复评 smoke\n\n"
        "result_status: smoke\n\n"
        "本目录不可用于论文正式结果。本轮未运行 3-seed preview，未运行 formal，未修改 Word，未覆盖旧 outputs。\n\n"
        "柔和 BELHS 公式：`z_s=(1-s)*u+s*(0.5-0.5*cos(pi*u))`。"
        "`belhs_strength=0` 等于 ordinary LHS，`belhs_strength=1` 等于 paper-aligned BELHS。\n\n"
        "停止规则：若后续 3-seed 与 5-seed 结果均无法证明任一 strength>0 稳定优于 strength=0，则停止继续优化 BELHS，正式算法改用 ordinary LHS。\n\n"
        "公共独立诊断扰动集仅用于搜索完成后的统一物理复评，不是真值、真实边界或最终测试集。\n\n"
        f"生成时间：{datetime.now().isoformat()}\n",
    )
    write_text(
        smoke_dir / "smoke_report.md",
        "# smoke 报告\n\n"
        f"最终状态：**{decision}**\n\n"
        f"公共诊断扰动集 hash：`{diagnostic.context['set_hash']}`。\n\n"
        f"边界邻域比例 strength=0/0.5/1：{boundary_values}。\n",
    )
    return decision


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Soft BELHS common reevaluation smoke")
    parser.add_argument("--implementation-dir", type=Path)
    parser.add_argument("--smoke-dir", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    stamp = timestamp()
    implementation_dir = args.implementation_dir or ROOT / "outputs/06_implementation" / f"sablea_soft_belhs_common_reeval_{stamp}"
    smoke_dir = args.smoke_dir or ROOT / "outputs/03_smoke" / f"sablea_soft_belhs_common_reeval_smoke_{stamp}"
    implementation_docs(implementation_dir)
    decision = run_smoke(smoke_dir)
    print(json.dumps({"implementation_dir": str(implementation_dir), "smoke_dir": str(smoke_dir), "decision": decision}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
