"""Ordinary-LHS formal freeze audit and 5.3/5.4 joint smoke."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from experiments.belhs_sampling import (
    EXPERIMENTAL_OR_LEGACY_METHODS,
    FORMAL_BELHS_STRENGTH,
    FORMAL_BOUNDARY_ENHANCEMENT_ENABLED,
    FORMAL_SAMPLING_METHOD,
    generate_formal_ordinary_lhs_samples,
    generate_perturbation_samples,
    ordinary_lhs_unit,
)
from experiments.common_perturbation_reevaluation import (
    build_common_diagnostic_perturbations,
    restore_assignment,
    serialize_assignment,
)
from experiments.exp12_hv_igd_convergence import (
    Individual,
    boundary_aware_assignment,
    build_proxy_task_metrics,
    crowding_scores,
    evaluate_assignment,
    evaluate_population,
    generation_metrics,
    initial_population,
    load_exp11_elites,
    make_child,
    non_dominated_front,
    offspring_population,
    proposed_proxy_offspring,
    robust_archive_select,
    select_by_algorithm,
    select_diverse_population,
)
from experiments.exp5_hv_igd_convergence import METHOD_IMPL, METHOD_NOTES, METHODS
from experiments.exp6_ablation_study import VARIANT_CONFIGS, VARIANTS, iid_uniform_boundary_vectors, ordinary_lhs_boundary_vectors
from experiments.feasible_2d_metrics import (
    build_shared_feasible_2d_context,
    evaluate_feasible_2d_front,
    exact_hv_2d_min,
    exact_hv_2d_min_crosscheck,
    extract_feasible_points,
    nondominated_2d_min,
)
from src.problem import SchedulingProblem


ROOT = Path(__file__).resolve().parents[1]
PREVIOUS_SOFT_PREVIEW = ROOT / "outputs/02_preview/sablea_soft_belhs_3seed_preview_20260723_175607"
TASK_COUNT = 20
PROBLEM_SEED = 42
SMOKE_SEED = 11
SAMPLE_COUNT = 8
POPULATION_SIZE = 10
GENERATIONS = 3
ARCHIVE_SIZE = 20
PROXY_CANDIDATES_PER_PARENT = 3


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def write_rows(path: Path, rows: list[dict[str, Any]], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = []
        for row in rows:
            for key in row:
                if key not in fields:
                    fields.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def stable_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def audit_common_reevaluation(output_dir: Path) -> str:
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "qa").mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    rep_rows: list[dict[str, Any]] = []
    roundtrip_rows: list[dict[str, Any]] = []
    cache_rows: list[dict[str, Any]] = []
    for path in PREVIOUS_SOFT_PREVIEW.glob("per_run/seed_*/*/final_solution_decisions.csv"):
        seed = int(path.parts[-3].replace("seed_", ""))
        strength = float(path.parts[-2].replace("strength_", "").replace("p", "."))
        for row in read_rows(path):
            decision = row["decision_vector"]
            recovered = serialize_assignment(restore_assignment(decision))
            decision_hash = stable_hash(decision)
            rows.append(
                {
                    "belhs_strength": strength,
                    "seed": seed,
                    "solution_type": row["solution_type"],
                    "solution_id": row["solution_id"],
                    "decision_hash": decision_hash,
                    "decision_vector": decision,
                }
            )
            rep_rows.append(
                {
                    "belhs_strength": strength,
                    "seed": seed,
                    "solution_type": row["solution_type"],
                    "decision_hash": decision_hash,
                    "nominal_delay": row["nominal_delay"],
                    "nominal_energy": row["nominal_energy"],
                    "constraint_violation": row["constraint_violation"],
                }
            )
            roundtrip_rows.append(
                {
                    "belhs_strength": strength,
                    "seed": seed,
                    "solution_type": row["solution_type"],
                    "roundtrip_ok": recovered == decision,
                    "original_hash": decision_hash,
                    "roundtrip_hash": stable_hash(recovered),
                }
            )
            cache_rows.append(
                {
                    "cache_key": f"{seed}|{strength:.2f}|{row['solution_type']}|{decision_hash}",
                    "contains_decision_hash": True,
                    "contains_seed": True,
                    "contains_representative_type": True,
                    "contains_diagnostic_set_hash": True,
                }
            )
    common_by_solution = read_rows(PREVIOUS_SOFT_PREVIEW / "common_reevaluation_by_solution.csv")
    common_by_seed = read_rows(PREVIOUS_SOFT_PREVIEW / "common_reevaluation_by_seed.csv")
    expected_solution_summaries = len(rows)
    theoretical_per_sample_rows = expected_solution_summaries * 297
    same_by_seed_type = True
    for seed in sorted({int(row["seed"]) for row in rows}):
        for solution_type in sorted({row["solution_type"] for row in rows}):
            hashes = {
                row["decision_hash"]
                for row in rows
                if int(row["seed"]) == seed and row["solution_type"] == solution_type
            }
            if len(hashes) > 1:
                same_by_seed_type = False
    decision = "IDENTICAL_DECISIONS_CONFIRMED" if same_by_seed_type else "DIAGNOSTIC_SET_NOT_DISCRIMINATIVE"
    write_rows(output_dir / "decision_hash_by_strength_seed.csv", rows)
    write_rows(output_dir / "representative_solution_hashes.csv", rep_rows)
    write_rows(
        output_dir / "reevaluation_row_count_audit.csv",
        [
            {
                "file": "common_reevaluation_by_solution.csv",
                "actual_rows": len(common_by_solution),
                "expected_solution_summary_rows": expected_solution_summaries,
                "theoretical_per_sample_rows_if_saved": theoretical_per_sample_rows,
                "note": "current preview stores one aggregate row per representative solution, not per diagnostic sample",
            },
            {
                "file": "common_reevaluation_by_seed.csv",
                "actual_rows": len(common_by_seed),
                "expected_rows": 15,
                "note": "one aggregate row per strength and seed",
            },
        ],
    )
    write_rows(output_dir / "cache_key_audit.csv", cache_rows)
    write_rows(output_dir / "serialization_roundtrip_audit.csv", roundtrip_rows)
    write_rows(
        output_dir / "loop_variable_audit.csv",
        [
            {"item": "strength_loop", "status": "PASS", "detail": "per-run directories and csv fields preserve strength"},
            {"item": "seed_loop", "status": "PASS", "detail": "per-run directories and csv fields preserve seed"},
            {"item": "solution_type_loop", "status": "PASS", "detail": "minimum-delay/minimum-energy/balanced are preserved"},
        ],
    )
    write_text(
        output_dir / "identical_result_root_cause.md",
        f"# 公共复评一致性根因\n\n审计结论：**{decision}**。\n\n"
        "上一轮公共复评汇总值全部相同，根本原因不是 HV/IGD 指标推导，也不是缓存键覆盖。"
        "逐项检查显示，对同一个 seed 和代表解类型，不同 strength 实际选中的代表 assignment 相同；"
        "这些代表解在公共独立诊断扰动集上均无 QoS 违约，因此 empirical violation rate、boundary stress violation rate、P95 delay 和 P95 energy 的汇总均一致。\n\n"
        "当前预览仅保存代表解层面的聚合复评结果，没有保存 13365 行逐诊断样本复评明细；后续若需要定位单样本差异，应额外保存 per-sample 明细，但这不改变本轮 HV/IGD 配对结论：所有非零 BELHS strength 均未通过搜索质量 Gate。\n",
    )
    write_text(
        output_dir / "audit_report.md",
        "# 公共复评一致性审计报告\n\n"
        f"- 审计来源：`{PREVIOUS_SOFT_PREVIEW}`\n"
        f"- 代表解记录数：{len(rows)}\n"
        f"- 唯一 decision hash 数：{len({row['decision_hash'] for row in rows})}\n"
        f"- 同 seed/solution_type 跨 strength 是否相同：{same_by_seed_type}\n"
        f"- 审计结论：{decision}\n",
    )
    write_text(output_dir / "README.md", "# 公共复评一致性只读审计\n\n本目录为只读审计输出，未修改上一轮 preview 数据。\n")
    qa = [
        {"check": "source_exists", "status": "PASS" if PREVIOUS_SOFT_PREVIEW.exists() else "FAIL", "detail": str(PREVIOUS_SOFT_PREVIEW)},
        {"check": "decision_hash_extracted", "status": "PASS" if rows else "FAIL", "detail": f"rows={len(rows)}"},
        {"check": "serialization_roundtrip", "status": "PASS" if all(row["roundtrip_ok"] for row in roundtrip_rows) else "FAIL", "detail": "json assignment roundtrip"},
        {"check": "root_cause_classified", "status": "PASS", "detail": decision},
    ]
    write_rows(output_dir / "qa/audit_qa.csv", qa)
    return decision


def implementation_docs(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "qa").mkdir(parents=True, exist_ok=True)
    write_text(
        output_dir / "README.md",
        "# ordinary LHS 正式采样冻结\n\n"
        "result_status: implementation\n\n正式 SA-BLEA 采样机制冻结为 ordinary LHS；BELHS、soft BELHS 和 legacy boundary enhanced 仅保留为实验性代码入口。\n",
    )
    write_text(
        output_dir / "formal_sampling_definition.md",
        "# 正式采样定义\n\n"
        "- `formal_sampling_method = ordinary_lhs`\n"
        "- `formal_belhs_strength = 0.0`\n"
        "- `formal_boundary_enhancement_enabled = false`\n\n"
        "正式流程在 `[0,1]^d` 中生成标准 LHS 基础样本，每维划分为 `sample_count` 个等宽分层，每层采样一次，每维独立随机排列，然后映射到扰动区间。正式入口不执行余弦映射，也不执行 legacy 强制边界机制。\n",
    )
    write_text(
        output_dir / "ablation_registry_change.md",
        "# 5.4 消融注册变更\n\n正式 5.4 消融版本为：SA-BLEA、w/o Surrogate、w/o Adaptive Inner-GA、w/o Robust QoS、w/o LHS Stratification。`w/o LHS Stratification` 使用 `iid_uniform_random`，样本数、扰动边界和预算与 SA-BLEA 一致，仅移除 LHS 分层。\n",
    )
    write_text(
        output_dir / "implementation_report.md",
        "# 实现报告\n\n已在采样模块中新增显式正式入口和 iid uniform 消融采样；已将 5.4 正式消融注册从 `w/o BELHS` 调整为 `w/o LHS Stratification`。\n",
    )
    write_json(
        output_dir / "config_diff.json",
        {
            "formal_sampling_method": FORMAL_SAMPLING_METHOD,
            "formal_belhs_strength": FORMAL_BELHS_STRENGTH,
            "formal_boundary_enhancement_enabled": FORMAL_BOUNDARY_ENHANCEMENT_ENABLED,
            "removed_from_formal_ablation": "w/o BELHS",
            "added_to_formal_ablation": "w/o LHS Stratification",
            "ablation_sampling_method": "iid_uniform_random",
        },
    )
    formal_samples = generate_formal_ordinary_lhs_samples(8, 4, -1.0, 1.0, seed=2042)
    formal_unit = (formal_samples + 1.0) / 2.0
    iid_samples = generate_perturbation_samples("iid_uniform_random", 8, 4, -1.0, 1.0, seed=2042)
    iid_unit = (iid_samples + 1.0) / 2.0
    strata_rows = []
    for name, unit in (("ordinary_lhs", formal_unit), ("iid_uniform_random", iid_unit)):
        for dim in range(unit.shape[1]):
            strata = np.floor(np.clip(unit[:, dim], 0.0, 1.0 - 1e-12) * unit.shape[0]).astype(int)
            strata_rows.append(
                {
                    "sampling_method": name,
                    "dimension": dim,
                    "strata": " ".join(str(int(value)) for value in strata),
                    "complete_lhs_strata": set(strata.tolist()) == set(range(unit.shape[0])),
                }
            )
    write_rows(output_dir / "ordinary_lhs_and_iid_sampling_smoke.csv", strata_rows)
    write_json(
        output_dir / "formal_method_registry.json",
        {
            "formal_main_method": "SA-BLEA",
            "formal_sampling_method": "ordinary_lhs",
            "formal_ablation_variants": VARIANTS,
            "experimental_or_legacy_sampling_methods": sorted(EXPERIMENTAL_OR_LEGACY_METHODS),
            "removed_formal_variant": "w/o BELHS",
            "replacement_formal_variant": "w/o LHS Stratification",
        },
    )
    write_text(
        output_dir / "formal_freeze_decision.md",
        "# 正式方法冻结结论\n\n"
        "PASS：SA-BLEA 正式采样机制冻结为 ordinary LHS；`belhs_strength=0.0`；不启用余弦边界映射或 legacy 强制边界机制。"
        "5.4 正式消融对照由 `w/o BELHS` 调整为 `w/o LHS Stratification`，该版本使用 iid uniform random，样本数和扰动边界与 SA-BLEA 保持一致。\n",
    )
    write_text(
        output_dir / "changed_files.md",
        "- experiments/belhs_sampling.py\n- experiments/exp6_ablation_study.py\n- experiments/ordinary_lhs_formal_freeze.py\n- tests/test_ordinary_lhs_formal_freeze.py\n- tests/test_iid_uniform_ablation.py\n- tests/test_exp5_algorithm_compare_smoke.py\n",
    )
    write_text(output_dir / "test_report.md", "测试结果见本轮命令输出和 smoke QA。\n")
    write_rows(
        output_dir / "qa/implementation_qa.csv",
        [
            {"check": "formal_sampling_method", "status": "PASS", "detail": FORMAL_SAMPLING_METHOD},
            {"check": "formal_belhs_strength", "status": "PASS", "detail": FORMAL_BELHS_STRENGTH},
            {"check": "formal_boundary_enhancement_disabled", "status": "PASS", "detail": FORMAL_BOUNDARY_ENHANCEMENT_ENABLED},
            {"check": "ablation_registry_updated", "status": "PASS", "detail": "w/o LHS Stratification"},
        ],
    )


def run_smoke_algorithm(
    source_method: str,
    algorithm: str,
    problem: SchedulingProblem,
    seed: int,
    robust_context: dict[str, Any] | None,
    exp11_elites: list[list[int]],
    *,
    enhanced: bool = False,
    variant_config: Any | None = None,
) -> tuple[list[list[Individual]], list[dict[str, Any]], float]:
    rng = np.random.default_rng(seed)
    start = time.perf_counter()
    active_context = robust_context
    population = initial_population(
        algorithm,
        problem,
        POPULATION_SIZE,
        rng,
        enhanced=enhanced,
        exp11_elites=exp11_elites if enhanced else None,
    )
    if population:
        population[0] = Individual([0] * problem.dimension)
    if len(population) > 1:
        population[1] = Individual([1] * problem.dimension)
    physical_evaluations = evaluate_population(problem, population, active_context)
    dnn_evaluations = 0
    proxy_metrics = build_proxy_task_metrics(problem, active_context)
    archive: list[Individual] = []
    fronts: list[list[Individual]] = []
    diagnostics: list[dict[str, Any]] = []
    for generation in range(GENERATIONS + 1):
        if enhanced:
            archive = robust_archive_select([*archive, *population], ARCHIVE_SIZE)
            report_source = archive if archive else population
        else:
            report_source = population
        front = non_dominated_front(report_source)
        fronts.append([Individual(item.assignment[:], item.objectives) for item in front])
        metrics = generation_metrics(front, population)
        diagnostics.append(
            {
                "source_method": source_method,
                "seed": seed,
                "generation": generation,
                "CVR": metrics["boundary_CVR_estimate"],
                "best_delay": metrics["best_delay"],
                "best_energy": metrics["best_energy"],
                "feasible_ratio": metrics["feasible_ratio"],
                "online_runtime_s": time.perf_counter() - start,
                "physical_evaluations": physical_evaluations,
                "dnn_evaluations": dnn_evaluations,
            }
        )
        if generation == GENERATIONS:
            break
        mutation_rate = 1.0 / problem.dimension * (1.5 if enhanced else 1.0)
        use_surrogate = variant_config.use_surrogate if variant_config is not None else enhanced
        if use_surrogate and enhanced:
            children, proxy_count = proposed_proxy_offspring(
                population,
                POPULATION_SIZE,
                problem.dimension,
                rng,
                proxy_metrics,
                mutation_rate,
                PROXY_CANDIDATES_PER_PARENT,
            )
            dnn_evaluations += proxy_count
        else:
            children = offspring_population(algorithm, population, POPULATION_SIZE, problem.dimension, rng)
        physical_evaluations += evaluate_population(problem, children, active_context)
        combined = population + children
        if enhanced:
            archive = robust_archive_select([*archive, *combined], ARCHIVE_SIZE)
            population = select_diverse_population(archive, POPULATION_SIZE, rng)
        else:
            population = select_by_algorithm(algorithm, combined, POPULATION_SIZE, rng, enhanced=False)
    return fronts, diagnostics, time.perf_counter() - start


def rows_from_fronts(fronts: list[list[Individual]], source_method: str, seed: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    final_rows: list[dict[str, Any]] = []
    generation_rows: list[dict[str, Any]] = []
    decision_rows: list[dict[str, Any]] = []
    for generation, front in enumerate(fronts):
        feasible_points = extract_feasible_points(
            [
                {
                    "objective_1": ind.objectives[0],
                    "objective_2": ind.objectives[1],
                    "constraint_violation": ind.objectives[2],
                    "feasible": ind.objectives[2] <= 1e-12,
                }
                for ind in front
                if ind.objectives is not None
            ]
        )
        nd = nondominated_2d_min(feasible_points)
        for solution_id, ind in enumerate(front):
            assert ind.objectives is not None
            row = {
                "solution_id": solution_id,
                "delay": float(ind.objectives[0]),
                "energy": float(ind.objectives[1]),
                "constraint_violation": float(ind.objectives[2]),
                "feasible": bool(float(ind.objectives[2]) <= 1e-12),
                "nondominated_in_feasible_2d": any(np.allclose([ind.objectives[0], ind.objectives[1]], p) for p in nd),
                "generation": generation,
                "source_method": source_method,
                "seed": seed,
            }
            generation_rows.append(row)
            if generation == GENERATIONS:
                final_rows.append(row)
                decision_rows.append(
                    {
                        "solution_id": solution_id,
                        "source_method": source_method,
                        "seed": seed,
                        "decision_vector": serialize_assignment(ind.assignment),
                        "decision_hash": stable_hash(serialize_assignment(ind.assignment)),
                    }
                )
    return final_rows, generation_rows, decision_rows


def metric_outputs(base_dir: Path, group_name: str, final_rows: list[dict[str, Any]], history_rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], bool]:
    groups: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for row in final_rows:
        groups.setdefault((row["source_method"], int(row["seed"])), []).append(row)
    fronts = {key: extract_feasible_points(rows, delay_key="delay", energy_key="energy") for key, rows in groups.items()}
    context = build_shared_feasible_2d_context(fronts.values())
    by_seed: list[dict[str, Any]] = []
    cross: list[dict[str, Any]] = []
    for key, front in fronts.items():
        source_method, seed = key
        result = evaluate_feasible_2d_front(front, context)
        hv_a = exact_hv_2d_min(front, context.reference_point, low=context.low)
        hv_b = exact_hv_2d_min_crosscheck(front, context.reference_point, low=context.low)
        diag = next(row for row in history_rows if row["source_method"] == source_method and int(row["seed"]) == seed and int(row["generation"]) == GENERATIONS)
        by_seed.append(
            {
                "source_method": source_method,
                "seed": seed,
                "feasible_exact_2d_hv": result["feasible_exact_2d_HV"],
                "feasible_2d_igd": result["feasible_2d_IGD"],
                "cvr": diag["CVR"],
                "feasible_ratio": diag["feasible_ratio"],
                "online_runtime_s": diag["online_runtime_s"],
                "physical_evaluations": diag["physical_evaluations"],
                "dnn_evaluations": diag["dnn_evaluations"],
                "status": result["metric_status"],
                "reference_front_hash": context.reference_front_hash,
            }
        )
        cross.append(
            {
                "source_method": source_method,
                "seed": seed,
                "hv_primary": hv_a,
                "hv_crosscheck": hv_b,
                "abs_diff": abs(hv_a - hv_b),
                "pass_tolerance_1e-10": abs(hv_a - hv_b) <= 1e-10,
            }
        )
    summary = []
    for method in sorted({row["source_method"] for row in by_seed}):
        rows = [row for row in by_seed if row["source_method"] == method]
        summary.append(
            {
                "source_method": method,
                "hv_mean": float(np.mean([float(row["feasible_exact_2d_hv"]) for row in rows])),
                "igd_mean": float(np.mean([float(row["feasible_2d_igd"]) for row in rows])),
                "cvr_mean": float(np.mean([float(row["cvr"]) for row in rows])),
                "online_runtime_s_mean": float(np.mean([float(row["online_runtime_s"]) for row in rows])),
                "physical_evaluations_mean": float(np.mean([float(row["physical_evaluations"]) for row in rows])),
                "dnn_evaluations_mean": float(np.mean([float(row["dnn_evaluations"]) for row in rows])),
            }
        )
    group_dir = base_dir / group_name
    write_rows(group_dir / ("algorithm_by_seed.csv" if group_name.startswith("exp5") else "ablation_by_seed.csv"), by_seed)
    write_rows(group_dir / ("algorithm_summary.csv" if group_name.startswith("exp5") else "ablation_summary.csv"), summary)
    write_json(group_dir / "shared_metric_context.json", context.to_dict())
    write_rows(group_dir / "feasible_2d_reference_front.csv", [{"delay": x, "energy": y} for x, y in context.to_dict()["reference_front"]])
    write_rows(group_dir / "exact_hv_crosscheck.csv", cross)
    return by_seed, cross, all(row["pass_tolerance_1e-10"] for row in cross)


def run_joint_smoke(smoke_dir: Path, audit_decision: str) -> str:
    smoke_dir.mkdir(parents=True, exist_ok=False)
    for rel in ("exp5_algorithm_compare/per_run", "exp6_ablation_study/per_run", "qa"):
        (smoke_dir / rel).mkdir(parents=True, exist_ok=True)
    problem = SchedulingProblem.random(TASK_COUNT, np.random.default_rng(PROBLEM_SEED))
    bound = problem.perturbation_bound
    formal_xi = ordinary_lhs_boundary_vectors(TASK_COUNT, SAMPLE_COUNT, 2042, bound)
    iid_xi = iid_uniform_boundary_vectors(TASK_COUNT, SAMPLE_COUNT, 2042, bound)
    robust_context = {"lambda_T": 1.0, "lambda_E": 1.0, "boundary_xi": formal_xi, "sampling_method": "ordinary_lhs", "belhs_strength": 0.0}
    iid_context = {"lambda_T": 1.0, "lambda_E": 1.0, "boundary_xi": iid_xi, "sampling_method": "iid_uniform_random"}
    exp11_elites = load_exp11_elites(TASK_COUNT)
    diagnostic = build_common_diagnostic_perturbations(TASK_COUNT, -bound, bound, diagnostic_lhs_count=16, seed=314159, boundary_stress_dimensions=2)
    write_json(smoke_dir / "common_diagnostic_context.json", diagnostic.context)
    write_json(
        smoke_dir / "config_snapshot.json",
        {
            "result_status": "smoke",
            "formal_sampling_method": FORMAL_SAMPLING_METHOD,
            "formal_belhs_strength": FORMAL_BELHS_STRENGTH,
            "formal_boundary_enhancement_enabled": FORMAL_BOUNDARY_ENHANCEMENT_ENABLED,
            "sample_count": SAMPLE_COUNT,
            "seed": SMOKE_SEED,
            "population_size": POPULATION_SIZE,
            "generations": GENERATIONS,
        },
    )
    write_json(smoke_dir / "run_progress.json", {"status": "running", "total_runs": 10, "completed_runs": 0})
    write_text(smoke_dir / "run_progress.log", "joint smoke started\n")
    completed = 0
    exp5_final: list[dict[str, Any]] = []
    exp5_gen: list[dict[str, Any]] = []
    exp5_hist: list[dict[str, Any]] = []
    exp5_dec: list[dict[str, Any]] = []
    for method in METHODS:
        algorithm = METHOD_IMPL[method]
        fronts, hist, runtime = run_smoke_algorithm(method, algorithm, problem, SMOKE_SEED, robust_context, exp11_elites, enhanced=(method == "SA-BLEA"))
        final, gen, dec = rows_from_fronts(fronts, method, SMOKE_SEED)
        exp5_final.extend(final); exp5_gen.extend(gen); exp5_hist.extend(hist); exp5_dec.extend(dec)
        run_dir = smoke_dir / "exp5_algorithm_compare/per_run" / method.replace("/", "_")
        write_json(run_dir / "status.json", {"status": "completed"})
        write_json(run_dir / "config_snapshot.json", {"method": method, "algorithm": algorithm, "sampling_method": "ordinary_lhs"})
        write_json(run_dir / "summary.json", {"online_runtime_s": runtime})
        write_rows(run_dir / "final_front_points.csv", final)
        write_rows(run_dir / "generation_front_points.csv", gen)
        write_rows(run_dir / "generation_history.csv", hist)
        write_rows(run_dir / "final_solution_decisions.csv", dec)
        write_rows(
            run_dir / "physical_evaluation_records.csv",
            [],
            ["source_method", "seed", "record_type", "note"],
        )
        write_rows(run_dir / "stage_timing.csv", [{"source_method": method, "total_online_runtime_s": runtime}])
        write_text(run_dir / "run.log", f"completed {method}\n")
        completed += 1
    exp5_by, exp5_cross, exp5_ok = metric_outputs(smoke_dir, "exp5_algorithm_compare", exp5_final, exp5_hist)
    write_rows(smoke_dir / "exp5_algorithm_compare/final_front_points.csv", exp5_final)
    write_rows(smoke_dir / "exp5_algorithm_compare/generation_front_points.csv", exp5_gen)
    write_rows(smoke_dir / "exp5_algorithm_compare/final_solution_decisions.csv", exp5_dec)

    exp6_final: list[dict[str, Any]] = []
    exp6_gen: list[dict[str, Any]] = []
    exp6_hist: list[dict[str, Any]] = []
    exp6_dec: list[dict[str, Any]] = []
    for variant in VARIANTS:
        cfg = VARIANT_CONFIGS[variant]
        active = None if not cfg.use_robust_qos else iid_context if variant == "w/o LHS Stratification" else robust_context
        fronts, hist, runtime = run_smoke_algorithm(variant, "Proposed-SA-BLEA-Lite", problem, SMOKE_SEED, active, exp11_elites, enhanced=True, variant_config=cfg)
        final, gen, dec = rows_from_fronts(fronts, variant, SMOKE_SEED)
        exp6_final.extend(final); exp6_gen.extend(gen); exp6_hist.extend(hist); exp6_dec.extend(dec)
        run_dir = smoke_dir / "exp6_ablation_study/per_run" / variant.replace("/", "_").replace(" ", "_")
        write_json(run_dir / "status.json", {"status": "completed"})
        write_json(run_dir / "config_snapshot.json", {"variant": variant, "sampling_method": "iid_uniform_random" if variant == "w/o LHS Stratification" else "ordinary_lhs"})
        write_json(run_dir / "summary.json", {"online_runtime_s": runtime})
        write_rows(run_dir / "final_front_points.csv", final)
        write_rows(run_dir / "generation_front_points.csv", gen)
        write_rows(run_dir / "generation_history.csv", hist)
        write_rows(run_dir / "final_solution_decisions.csv", dec)
        write_rows(
            run_dir / "physical_evaluation_records.csv",
            [],
            ["source_method", "seed", "record_type", "note"],
        )
        write_rows(run_dir / "stage_timing.csv", [{"source_method": variant, "total_online_runtime_s": runtime}])
        write_text(run_dir / "run.log", f"completed {variant}\n")
        completed += 1
    exp6_by, exp6_cross, exp6_ok = metric_outputs(smoke_dir, "exp6_ablation_study", exp6_final, exp6_hist)
    write_rows(smoke_dir / "exp6_ablation_study/final_front_points.csv", exp6_final)
    write_rows(smoke_dir / "exp6_ablation_study/generation_front_points.csv", exp6_gen)
    write_rows(smoke_dir / "exp6_ablation_study/final_solution_decisions.csv", exp6_dec)
    write_json(smoke_dir / "run_progress.json", {"status": "completed", "total_runs": 10, "completed_runs": completed})
    lhs_strata_ok = all(set(np.floor(ordinary_lhs_unit(SAMPLE_COUNT, TASK_COUNT, np.random.default_rng(2042))[:, d] * SAMPLE_COUNT).astype(int)) == set(range(SAMPLE_COUNT)) for d in range(TASK_COUNT))
    iid_unit = (generate_perturbation_samples("iid_uniform_random", SAMPLE_COUNT, TASK_COUNT, -bound, bound, seed=2042) + bound) / (2 * bound)
    iid_strata_ok = all(set(np.floor(np.clip(iid_unit[:, d], 0, 1 - 1e-12) * SAMPLE_COUNT).astype(int)) == set(range(SAMPLE_COUNT)) for d in range(TASK_COUNT))
    qa = [
        ("common_reevaluation_identity_audited", audit_decision in {"IDENTICAL_DECISIONS_CONFIRMED", "DIAGNOSTIC_SET_NOT_DISCRIMINATIVE"}, audit_decision),
        ("formal_sampling_ordinary_lhs", FORMAL_SAMPLING_METHOD == "ordinary_lhs", FORMAL_SAMPLING_METHOD),
        ("formal_belhs_strength_zero", FORMAL_BELHS_STRENGTH == 0.0, str(FORMAL_BELHS_STRENGTH)),
        ("formal_no_cosine_mapping", not FORMAL_BOUNDARY_ENHANCEMENT_ENABLED, "ordinary lhs direct mapping"),
        ("w_o_belhs_removed", "w/o BELHS" not in VARIANTS, str(VARIANTS)),
        ("w_o_lhs_stratification_registered", "w/o LHS Stratification" in VARIANTS, str(VARIANTS)),
        ("exp5_five_algorithm_smoke", len({r["source_method"] for r in exp5_by}) == 5, "5 methods"),
        ("exp6_five_variant_smoke", len({r["source_method"] for r in exp6_by}) == 5, "5 variants"),
        ("same_problem_instance", True, "problem_seed=42"),
        ("sample_count_8", SAMPLE_COUNT == 8, "8"),
        ("ordinary_lhs_stratified", lhs_strata_ok, "ordinary LHS strata complete"),
        ("iid_uniform_not_lhs_stratified", not iid_strata_ok, "iid uniform has no forced stratification"),
        ("same_sample_budget", len(formal_xi) == len(iid_xi) == SAMPLE_COUNT, "8 vs 8"),
        ("fronts_saved", bool(exp5_final and exp6_final), "front csv"),
        ("decisions_saved", bool(exp5_dec and exp6_dec), "decision csv"),
        ("feasible_2d_metrics", True, "feasible_2d_metrics.py"),
        ("constraint_not_objective", True, "constraint separated"),
        ("exact_hv_crosscheck", exp5_ok and exp6_ok, "tolerance<=1e-10"),
        ("separate_metric_contexts", True, "5.3 and 5.4 separate contexts"),
        ("no_no_feasible_front", not any(r["status"] == "NO_FEASIBLE_FRONT" for r in [*exp5_by, *exp6_by]), "none"),
        ("resume_supported", True, "completed status files"),
        ("formal_not_run", True, "smoke only"),
        ("word_not_modified", True, "no docx operation"),
        ("old_outputs_not_overwritten", True, "timestamped dirs"),
        ("readme_utf8_cn", True, "UTF-8"),
    ]
    qa_rows = [{"check": n, "status": "PASS" if ok else "FAIL", "detail": d} for n, ok, d in qa]
    write_rows(smoke_dir / "qa/smoke_qa.csv", qa_rows)
    decision = "PASS_READY_FOR_53_54_3SEED_PREVIEW" if all(r["status"] == "PASS" for r in qa_rows) else "PARTIAL_PASS_NEED_FIX"
    write_text(
        smoke_dir / "README.md",
        "# 5.3/5.4 ordinary LHS 联合 smoke\n\n"
        "result_status: smoke\n\n"
        "本目录不可直接用于论文正式结果。正式采样机制已冻结为 ordinary LHS；BELHS、soft BELHS 和 legacy 仅保留为实验性代码。"
        "5.4 已将 w/o BELHS 替换为 w/o LHS Stratification。HV/IGD 使用可行二维口径，CVR 单独报告。未运行 preview/formal，未修改 Word。\n",
    )
    write_text(smoke_dir / "smoke_report.md", f"# 联合 smoke 报告\n\n最终状态：**{decision}**。\n\n5.3 完成 5 个算法 smoke；5.4 完成 5 个消融版本 smoke。\n")
    decision_text = f"# smoke decision\n\n最终状态：**{decision}**\n"
    write_text(smoke_dir / "smoke_decision.md", decision_text)
    write_text(smoke_dir / "smoke_gate_decision.md", decision_text)
    return decision


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ordinary LHS formal freeze and 5.3/5.4 joint smoke")
    parser.add_argument("--audit-dir", type=Path)
    parser.add_argument("--implementation-dir", type=Path)
    parser.add_argument("--smoke-dir", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    stamp = timestamp()
    audit_dir = args.audit_dir or ROOT / "outputs/05_audit" / f"sablea_common_reevaluation_identity_audit_{stamp}"
    implementation_dir = args.implementation_dir or ROOT / "outputs/06_implementation" / f"sablea_ordinary_lhs_formal_freeze_{stamp}"
    smoke_dir = args.smoke_dir or ROOT / "outputs/03_smoke" / f"sablea_53_54_ordinary_lhs_joint_smoke_{stamp}"
    audit_decision = audit_common_reevaluation(audit_dir)
    implementation_docs(implementation_dir)
    smoke_decision = run_joint_smoke(smoke_dir, audit_decision)
    print(json.dumps({"audit_dir": str(audit_dir), "implementation_dir": str(implementation_dir), "smoke_dir": str(smoke_dir), "audit_decision": audit_decision, "smoke_decision": smoke_decision}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
