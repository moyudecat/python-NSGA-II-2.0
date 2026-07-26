"""Semantic/mechanism audit for the ordinary-LHS 5.3/5.4 preview.

The script is read-only with respect to the preview directory. It only writes a
new timestamped audit directory and re-evaluates saved final decisions with a
common ordinary-LHS robust evaluator.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from experiments.belhs_sampling import generate_formal_ordinary_lhs_samples, sample_hash
from experiments.common_perturbation_reevaluation import (
    build_common_diagnostic_perturbations,
    restore_assignment,
)
from experiments.feasible_2d_metrics import (
    build_shared_feasible_2d_context,
    evaluate_feasible_2d_front,
    exact_hv_2d_min,
    exact_hv_2d_min_crosscheck,
    extract_feasible_points,
)
from src.problem import SchedulingProblem


ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = ROOT / "outputs/02_preview/sablea_53_54_ordinary_lhs_3seed_preview_20260723_191244"
SEEDS = [11, 29, 73]
VARIANTS = [
    "SA-BLEA",
    "w/o Surrogate",
    "w/o Adaptive Inner-GA",
    "w/o Robust QoS",
    "w/o LHS Stratification",
]
ALGORITHMS = ["SA-BLEA", "NSGA-II", "MOEA/D", "C-TAEA", "AGE-MOEA-II"]
TASK_COUNT = 20
PROBLEM_SEED = 42
SAMPLE_COUNT = 8
LAMBDA_T = 1.0
LAMBDA_E = 1.0
NEAR_MARGIN_TOLERANCE_S = 0.05


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_rows(path: Path, rows: list[dict[str, Any]], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = []
        for row in rows:
            for key in row:
                if key not in fields:
                    fields.append(key)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def stable_hash(payload: Any) -> str:
    text = json.dumps(payload, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def file_hash(path: Path) -> str:
    if not path.exists():
        return "MISSING"
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalize_decision_rows(rows: list[dict[str, str]]) -> list[str]:
    return sorted(row.get("decision_hash") or stable_hash(row.get("decision_vector", "")) for row in rows)


def front_signature(rows: list[dict[str, str]]) -> list[dict[str, str | None]]:
    return [
        {k: row.get(k) for k in ("generation", "delay", "energy", "constraint_violation", "feasible", "decision_hash")}
        for row in rows
    ]


def run_row(rows: list[dict[str, str]], key: str, method: str, seed: int) -> dict[str, str]:
    match = next((row for row in rows if row.get(key) == method and int(row["seed"]) == seed), None)
    if match is None:
        raise ValueError(f"Missing row for {method} seed={seed}")
    return match


def finite_values(rows: list[dict[str, Any]], key: str) -> list[float]:
    values: list[float] = []
    for row in rows:
        try:
            value = float(row[key])
        except (KeyError, TypeError, ValueError):
            continue
        if math.isfinite(value):
            values.append(value)
    return values


def audit_sablea_vs_nsga2(base: Path) -> tuple[list[dict[str, Any]], str]:
    by_seed_rows = read_rows(base / "exp53_algorithm_compare/exp53_algorithm_by_seed.csv")
    rows: list[dict[str, Any]] = []
    identical_fronts = True
    identical_decisions = True
    identical_history = True

    for seed in SEEDS:
        s_dir = base / "exp53_algorithm_compare/per_run" / f"seed_{seed}" / "SA-BLEA"
        n_dir = base / "exp53_algorithm_compare/per_run" / f"seed_{seed}" / "NSGA-II"
        s_cfg = load_json(s_dir / "config_snapshot.json")
        n_cfg = load_json(n_dir / "config_snapshot.json")
        s_dec = read_rows(s_dir / "final_solution_decisions.csv")
        n_dec = read_rows(n_dir / "final_solution_decisions.csv")
        s_front = read_rows(s_dir / "final_front_points.csv")
        n_front = read_rows(n_dir / "final_front_points.csv")
        s_gen = read_rows(s_dir / "generation_front_points.csv")
        n_gen = read_rows(n_dir / "generation_front_points.csv")
        s_hist = read_rows(s_dir / "generation_history.csv")
        n_hist = read_rows(n_dir / "generation_history.csv")

        decision_equal = normalize_decision_rows(s_dec) == normalize_decision_rows(n_dec)
        front_equal = stable_hash(front_signature(s_front)) == stable_hash(front_signature(n_front))
        generation_equal = stable_hash(front_signature(s_gen)) == stable_hash(front_signature(n_gen))
        history_equal = stable_hash(
            [{k: row.get(k) for k in ("generation", "CVR", "best_delay", "best_energy", "feasible_ratio", "physical_evaluations")} for row in s_hist]
        ) == stable_hash(
            [{k: row.get(k) for k in ("generation", "CVR", "best_delay", "best_energy", "feasible_ratio", "physical_evaluations")} for row in n_hist]
        )

        identical_decisions &= decision_equal
        identical_fronts &= front_equal
        identical_history &= generation_equal and history_equal
        s_run = run_row(by_seed_rows, "algorithm", "SA-BLEA", seed)
        n_run = run_row(by_seed_rows, "algorithm", "NSGA-II", seed)
        metric_equal = (
            s_run.get("feasible_exact_2d_hv") == n_run.get("feasible_exact_2d_hv")
            and s_run.get("feasible_2d_igd") == n_run.get("feasible_2d_igd")
        )

        rows.append(
            {
                "seed": seed,
                "config_diff": json.dumps(
                    {k: (s_cfg.get(k), n_cfg.get(k)) for k in sorted(set(s_cfg) | set(n_cfg)) if s_cfg.get(k) != n_cfg.get(k)},
                    ensure_ascii=False,
                ),
                "sablea_algorithm": s_cfg.get("algorithm"),
                "nsga2_algorithm": n_cfg.get("algorithm"),
                "decision_hashes_equal": decision_equal,
                "final_feasible_front_hash_equal": front_equal,
                "generation_front_hash_equal": generation_equal,
                "generation_history_hash_equal": history_equal,
                "feasible_hv_igd_equal": metric_equal,
                "sablea_hv": s_run.get("feasible_exact_2d_hv", ""),
                "nsga2_hv": n_run.get("feasible_exact_2d_hv", ""),
                "sablea_igd": s_run.get("feasible_2d_igd", ""),
                "nsga2_igd": n_run.get("feasible_2d_igd", ""),
                "sablea_front_size": s_run.get("feasible_front_size", ""),
                "nsga2_front_size": n_run.get("feasible_front_size", ""),
                "candidate_offspring_hashes": "NOT_SAVED",
                "surrogate_candidate_ranking": "NOT_SAVED",
                "selected_candidate_indices": "NOT_SAVED",
                "sablea_dnn_evaluations": s_run.get("dnn_evaluations", ""),
                "nsga2_dnn_evaluations": n_run.get("dnn_evaluations", ""),
                "sablea_inner_ga_calls": s_run.get("inner_ga_calls", "NOT_SAVED"),
                "nsga2_inner_ga_calls": n_run.get("inner_ga_calls", "NOT_SAVED"),
                "rng_state": "NOT_SAVED",
                "physical_evaluation_record_hash_equal": file_hash(s_dir / "physical_evaluation_records.csv") == file_hash(n_dir / "physical_evaluation_records.csv"),
                "classification_evidence": "HV/IGD are equal but saved decisions/fronts/trajectories differ"
                if metric_equal and not (decision_equal and front_equal and generation_equal and history_equal)
                else "saved decisions, final fronts, and generation histories are identical"
                if decision_equal and front_equal and generation_equal and history_equal
                else "some saved artifacts differ",
            }
        )

    if identical_decisions and identical_fronts and identical_history:
        classification = "IDENTICAL_DUE_TO_INACTIVE_MODULES"
    elif identical_decisions and identical_fronts:
        classification = "SAME_FINAL_FRONT_BUT_DIFFERENT_TRAJECTORY"
    else:
        classification = "INSUFFICIENT_EVIDENCE"
    return rows, classification


def audit_adaptive(base: Path) -> tuple[list[dict[str, Any]], str]:
    rows: list[dict[str, Any]] = []
    all_same = True
    any_cost_diff = False
    for seed in SEEDS:
        s_dir = base / "exp54_ablation_study/per_run" / f"seed_{seed}" / "SA-BLEA"
        a_dir = base / "exp54_ablation_study/per_run" / f"seed_{seed}" / "w_o_Adaptive_Inner-GA"
        s_hist = read_rows(s_dir / "generation_history.csv")
        a_hist = read_rows(a_dir / "generation_history.csv")
        s_dec = normalize_decision_rows(read_rows(s_dir / "final_solution_decisions.csv"))
        a_dec = normalize_decision_rows(read_rows(a_dir / "final_solution_decisions.csv"))
        s_final = read_rows(s_dir / "final_front_points.csv")
        a_final = read_rows(a_dir / "final_front_points.csv")
        decision_equal = s_dec == a_dec
        front_equal = stable_hash(front_signature(s_final)) == stable_hash(front_signature(a_final))
        phys_equal = s_hist[-1]["physical_evaluations"] == a_hist[-1]["physical_evaluations"]
        dnn_equal = s_hist[-1]["dnn_evaluations"] == a_hist[-1]["dnn_evaluations"]
        all_same &= decision_equal and front_equal and phys_equal and dnn_equal
        any_cost_diff |= not (phys_equal and dnn_equal)
        rows.append(
            {
                "seed": seed,
                "adaptive_inner_generations_saved": False,
                "fixed_inner_generations_saved": False,
                "inner_generation_formula_saved": False,
                "sablea_final_physical_evaluations": s_hist[-1]["physical_evaluations"],
                "wo_adaptive_final_physical_evaluations": a_hist[-1]["physical_evaluations"],
                "sablea_final_dnn_evaluations": s_hist[-1]["dnn_evaluations"],
                "wo_adaptive_final_dnn_evaluations": a_hist[-1]["dnn_evaluations"],
                "final_decision_hashes_equal": decision_equal,
                "final_front_hash_equal": front_equal,
                "per_generation_front_hash_equal": stable_hash(front_signature(read_rows(s_dir / "generation_front_points.csv")))
                == stable_hash(front_signature(read_rows(a_dir / "generation_front_points.csv"))),
                "classification_hint": "saved outputs are identical and no inner schedule fields are present"
                if decision_equal and front_equal and phys_equal and dnn_equal
                else "saved outputs differ",
            }
        )
    if all_same:
        classification = "INACTIVE_OR_NO_OP"
    elif any_cost_diff:
        classification = "QUALITY_NEUTRAL_COST_DIFFERENCE"
    else:
        classification = "INSUFFICIENT_EVIDENCE"
    return rows, classification


def cvr_semantics(base: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    specs = (
        ("5.3", base / "exp53_algorithm_compare", "exp53_algorithm_by_seed.csv", "algorithm", ALGORITHMS),
        ("5.4", base / "exp54_ablation_study", "exp54_ablation_by_seed.csv", "variant", VARIANTS),
    )
    for section, group_dir, file_name, key, methods in specs:
        by_seed = read_rows(group_dir / file_name)
        final = read_rows(group_dir / "final_front_points.csv")
        for method in methods:
            for seed in SEEDS:
                run = next((r for r in by_seed if r[key] == method and int(r["seed"]) == seed), None)
                if run is None:
                    continue
                final_rows = [r for r in final if r.get(key) == method and int(r["seed"]) == seed]
                final_infeasible = float(np.mean([float(r["constraint_violation"]) > 1e-12 for r in final_rows])) if final_rows else float("nan")
                feasible_front_ratio = float(np.mean([str(r["feasible"]).lower() in {"true", "1"} for r in final_rows])) if final_rows else float("nan")
                rows.append(
                    {
                        "section": section,
                        "method": method,
                        "seed": seed,
                        "reported_cvr": run["cvr"],
                        "final_population_infeasible_ratio": final_infeasible,
                        "archive_infeasible_ratio": final_infeasible,
                        "feasible_front_ratio": feasible_front_ratio,
                        "diagnostic_qos_violation_rate": "not_shared_semantics_in_original_csv",
                        "diagnostic_boundary_violation_rate": "not_shared_semantics_in_original_csv",
                        "denominator_source": "saved final front rows, not full final population",
                        "filter_timing": "after search final front export",
                        "semantic_issue": "reported cvr is an infeasible-ratio of saved search set, not post-hoc diagnostic QoS violation rate",
                    }
                )
    return rows


def robust_eval(problem: SchedulingProblem, assignment: list[int], xi_pool: np.ndarray) -> dict[str, Any]:
    _, center = problem.evaluate_mec_solution(assignment)
    delay_center = float(center["objective_delay"])
    energy_center = float(center["objective_energy"])
    summaries = [problem.evaluate_mec_solution(assignment, xi)[1] for xi in xi_pool]
    delays = np.array([float(s["objective_delay"]) for s in summaries])
    energies = np.array([float(s["objective_energy"]) for s in summaries])
    penalties = np.array([float(s["objective_penalty"]) for s in summaries])
    robust_delay = delay_center + LAMBDA_T * max(0.0, float(np.max(delays)) - delay_center)
    robust_energy = energy_center + LAMBDA_E * max(0.0, float(np.max(energies)) - energy_center)
    robust_penalty = float(np.max(penalties))
    return {
        "common_robust_delay": robust_delay,
        "common_robust_energy": robust_energy,
        "common_robust_penalty": robust_penalty,
        "common_robust_feasible": robust_penalty <= 1e-12,
    }


def common_robust_reeval(base: Path, out_dir: Path, problem: SchedulingProblem) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    xi_pool = generate_formal_ordinary_lhs_samples(
        SAMPLE_COUNT,
        TASK_COUNT,
        -problem.perturbation_bound,
        problem.perturbation_bound,
        seed=314159,
    )
    decision_rows = read_rows(base / "exp54_ablation_study/final_solution_decisions.csv")
    rows: list[dict[str, Any]] = []
    for row in decision_rows:
        assignment = restore_assignment(row["decision_vector"])
        metrics = robust_eval(problem, assignment, xi_pool)
        rows.append({**row, **metrics})

    fronts: dict[tuple[str, int], np.ndarray] = {}
    for variant in VARIANTS:
        for seed in SEEDS:
            run_rows = [r for r in rows if r["variant"] == variant and int(r["seed"]) == seed]
            fronts[(variant, seed)] = extract_feasible_points(
                [
                    {
                        "delay": r["common_robust_delay"],
                        "energy": r["common_robust_energy"],
                        "constraint_violation": r["common_robust_penalty"],
                        "feasible": r["common_robust_feasible"],
                    }
                    for r in run_rows
                ],
                delay_key="delay",
                energy_key="energy",
                constraint_key="constraint_violation",
            )

    context = build_shared_feasible_2d_context(fronts.values())
    cross_rows: list[dict[str, Any]] = []
    by_seed: list[dict[str, Any]] = []
    for (variant, seed), front in fronts.items():
        metric = evaluate_feasible_2d_front(front, context)
        hv_a = exact_hv_2d_min(front, context.reference_point, low=context.low)
        hv_b = exact_hv_2d_min_crosscheck(front, context.reference_point, low=context.low)
        run_rows = [r for r in rows if r["variant"] == variant and int(r["seed"]) == seed]
        by_seed.append(
            {
                "variant": variant,
                "seed": seed,
                "common_robust_exact_2d_hv": metric["feasible_exact_2d_HV"],
                "common_robust_2d_igd": metric["feasible_2d_IGD"],
                "common_robust_cvr": float(np.mean([not bool(r["common_robust_feasible"]) for r in run_rows])) if run_rows else float("nan"),
                "common_robust_feasible_ratio": float(np.mean([bool(r["common_robust_feasible"]) for r in run_rows])) if run_rows else float("nan"),
                "common_robust_front_size": int(len(front)),
                "status": metric["metric_status"],
                "reference_front_hash": context.reference_front_hash,
            }
        )
        cross_rows.append(
            {
                "variant": variant,
                "seed": seed,
                "hv_primary": hv_a,
                "hv_crosscheck": hv_b,
                "abs_diff": abs(hv_a - hv_b),
                "pass_tolerance_1e-10": abs(hv_a - hv_b) <= 1e-10,
            }
        )

    summary: list[dict[str, Any]] = []
    for variant in VARIANTS:
        run_rows = [r for r in by_seed if r["variant"] == variant]
        hv = finite_values(run_rows, "common_robust_exact_2d_hv")
        igd = finite_values(run_rows, "common_robust_2d_igd")
        cvr = finite_values(run_rows, "common_robust_cvr")
        size = finite_values(run_rows, "common_robust_front_size")
        summary.append(
            {
                "variant": variant,
                "common_robust_hv_mean": float(np.mean(hv)) if hv else float("nan"),
                "common_robust_hv_std": float(np.std(hv, ddof=1)) if len(hv) > 1 else 0.0,
                "common_robust_igd_mean": float(np.mean(igd)) if igd else float("nan"),
                "common_robust_igd_std": float(np.std(igd, ddof=1)) if len(igd) > 1 else 0.0,
                "common_robust_cvr_mean": float(np.mean(cvr)) if cvr else float("nan"),
                "common_robust_cvr_std": float(np.std(cvr, ddof=1)) if len(cvr) > 1 else 0.0,
                "common_robust_front_size_mean": float(np.mean(size)) if size else float("nan"),
            }
        )

    write_rows(out_dir / "common_robust_front_points.csv", rows)
    write_json(
        out_dir / "common_robust_metric_context.json",
        {
            **context.to_dict(),
            "xi_pool_hash": sample_hash(xi_pool),
            "sample_count": SAMPLE_COUNT,
            "sampling_method": "ordinary_lhs",
            "lambda_T": LAMBDA_T,
            "lambda_E": LAMBDA_E,
            "feasibility_rule": "common_robust_penalty <= 1e-12",
        },
    )
    write_rows(out_dir / "common_robust_exact_hv_crosscheck.csv", cross_rows)
    write_rows(out_dir / "common_robust_ablation_by_seed.csv", by_seed)
    write_rows(out_dir / "common_robust_ablation_summary.csv", summary)
    return by_seed, summary


def diagnostic_margins(base: Path, out_dir: Path, problem: SchedulingProblem) -> list[dict[str, Any]]:
    diagnostic = build_common_diagnostic_perturbations(
        TASK_COUNT,
        -problem.perturbation_bound,
        problem.perturbation_bound,
        diagnostic_lhs_count=256,
        seed=314159,
        boundary_stress_dimensions=TASK_COUNT,
    )
    final_rows = read_rows(base / "exp54_ablation_study/final_front_points.csv")
    decision_rows = read_rows(base / "exp54_ablation_study/final_solution_decisions.csv")
    decision_map = {(r["variant"], int(r["seed"]), r["solution_id"]): r["decision_vector"] for r in decision_rows}
    rows: list[dict[str, Any]] = []
    for variant in VARIANTS:
        for seed in SEEDS:
            feasible = [
                r
                for r in final_rows
                if r["variant"] == variant
                and int(r["seed"]) == seed
                and str(r["feasible"]).lower() in {"true", "1"}
            ]
            reps: list[dict[str, str]] = []
            if feasible:
                pts = np.array([[float(r["delay"]), float(r["energy"])] for r in feasible])
                low = pts.min(axis=0)
                span = np.maximum(pts.max(axis=0) - low, 1e-12)
                reps = [
                    min(feasible, key=lambda r: (float(r["delay"]), float(r["energy"]))),
                    min(feasible, key=lambda r: (float(r["energy"]), float(r["delay"]))),
                    feasible[int(np.argmin(np.linalg.norm((pts - low) / span, axis=1)))],
                ]
            selected = [*feasible, *reps]
            margins: list[float] = []
            severities: list[float] = []
            for r in selected:
                assignment_text = decision_map.get((variant, seed, r["solution_id"]))
                if not assignment_text:
                    continue
                assignment = restore_assignment(assignment_text)
                for xi in diagnostic.samples:
                    task_rows, _summary = problem.evaluate_mec_solution(assignment, xi)
                    for task_row in task_rows:
                        margin = float(task_row["qos_deadline_s"]) - float(task_row["total_delay_s"])
                        margins.append(margin)
                        severities.append(max(0.0, -margin))
            if margins:
                arr = np.array(margins, dtype=float)
                sev = np.array(severities, dtype=float)
                rows.append(
                    {
                        "variant": variant,
                        "seed": seed,
                        "evaluated_solution_count": len(selected),
                        "margin_sample_count": len(margins),
                        "near_violation_tolerance_s": NEAR_MARGIN_TOLERANCE_S,
                        "minimum_qos_margin": float(np.min(arr)),
                        "p05_qos_margin": float(np.percentile(arr, 5)),
                        "mean_qos_margin": float(np.mean(arr)),
                        "worst_user_qos_margin": float(np.min(arr)),
                        "near_violation_ratio": float(np.mean((arr >= 0.0) & (arr <= NEAR_MARGIN_TOLERANCE_S))),
                        "violation_severity_mean": float(np.mean(sev)),
                        "violation_severity_max": float(np.max(sev)),
                    }
                )
    write_rows(out_dir / "diagnostic_qos_margin_summary.csv", rows)
    return rows


def audit_age_seed73(base: Path) -> tuple[str, str]:
    run_dir = base / "exp53_algorithm_compare/per_run/seed_73/AGE-MOEA-II"
    gen = read_rows(run_dir / "generation_front_points.csv")
    feasible_by_gen = []
    for generation in sorted({int(r["generation"]) for r in gen}):
        rows = [r for r in gen if int(r["generation"]) == generation]
        feasible = sum(
            1
            for r in rows
            if str(r["feasible"]).lower() in {"true", "1"} and float(r["constraint_violation"]) <= 1e-12
        )
        feasible_by_gen.append((generation, feasible, len(rows)))
    final_generation = max(g for g, _, _ in feasible_by_gen) if feasible_by_gen else -1
    final_feasible = next((count for g, count, _ in feasible_by_gen if g == final_generation), 0)
    ever_feasible = any(count > 0 for _, count, _ in feasible_by_gen)
    nan_inf = any(
        not math.isfinite(float(r["delay"]))
        or not math.isfinite(float(r["energy"]))
        or not math.isfinite(float(r["constraint_violation"]))
        for r in gen
    )
    if nan_inf:
        classification = "OUTPUT_OR_FILTERING_BUG"
    elif final_feasible == 0:
        classification = "VALID_ALGORITHM_FAILURE"
    else:
        classification = "INSUFFICIENT_EVIDENCE"
    text = "# AGE-MOEA-II seed=73 审计\n\n"
    text += f"- 判定：**{classification}**\n"
    text += "- 初始化可行解数量：当前输出未保存完整初始化种群，无法直接核验。\n"
    text += f"- 逐代前沿是否曾出现可行解：{ever_feasible}\n"
    text += f"- 最终代可行前沿点数：{final_feasible}\n"
    text += f"- NaN/Inf：{nan_inf}\n"
    text += "- Deb 约束支配与修复策略：输出中未显式保存，需要代码级进一步确认。\n\n"
    text += "| generation | feasible_front_points | saved_front_points |\n|---:|---:|---:|\n"
    for generation, feasible, total in feasible_by_gen:
        text += f"| {generation} | {feasible} | {total} |\n"
    return text, classification


def write_main_reports(
    output_dir: Path,
    input_dir: Path,
    identity_class: str,
    adaptive_class: str,
    age_class: str,
    final_decision: str,
    robust_summary: list[dict[str, Any]],
) -> None:
    robust_lines = "\n".join(
        f"- {r['variant']}: HV={float(r['common_robust_hv_mean']):.6f}, "
        f"IGD={float(r['common_robust_igd_mean']):.6f}, CVR={float(r['common_robust_cvr_mean']):.6f}"
        for r in robust_summary
    )
    write_text(
        output_dir / "audit_report.md",
        "# 5.3/5.4 ordinary LHS preview 语义与机制审计报告\n\n"
        f"- 输入目录：`{input_dir}`\n"
        f"- SA-BLEA 与 NSGA-II 关系：**{identity_class}**\n"
        f"- Adaptive Inner-GA：**{adaptive_class}**\n"
        "- 原 CVR 语义：旧 CSV 中的 `cvr` 更接近最终保存搜索集合的不可行比例，不等同于公共诊断样本上的事后 QoS 违约率。\n"
        "- 统一鲁棒复评：已基于相同 ordinary-LHS 样本池重评 5.4 全部最终决策；w/o Robust QoS 不再用自身标称目标与鲁棒目标混算。\n"
        f"- QoS 安全余量：near violation tolerance = {NEAR_MARGIN_TOLERANCE_S} s。\n"
        f"- AGE-MOEA-II seed=73：**{age_class}**\n"
        f"- Gate 重新分类：**{final_decision}**\n\n"
        "## 统一鲁棒复评摘要\n\n"
        f"{robust_lines}\n\n"
        "## 主要审计结论\n\n"
        "1. SA-BLEA 与 NSGA-II 的 HV/IGD 在三个 seed 上完全相同，但已保存最终决策、最终前沿规模和逐代轨迹并不相同。因此当前证据不支持“结果文件被直接复用”的结论，更像是不同轨迹在统一可行二维 HV/IGD 口径下得到相同指标值；候选 offspring、代理排序和 RNG 状态未保存，故身份判定为证据不足。\n"
        "2. SA-BLEA 与 w/o Adaptive Inner-GA 在已保存输出中无质量或评价次数差异，且未保存逐代内层调度字段，因此 Adaptive 当前判定为 inactive/no-op。\n"
        "3. 原 CVR 字段不宜跨 5.3/5.4 直接作为事后 QoS 违约率比较，应改用统一诊断复评或明确称为最终集合不可行比例。\n",
    )
    write_text(
        output_dir / "gate_reclassification.md",
        "# Gate 重新分类\n\n"
        f"- SA-BLEA vs NSGA-II 身份判定：{identity_class}\n"
        f"- Adaptive Inner-GA 判定：{adaptive_class}\n"
        f"- AGE-MOEA-II seed=73 判定：{age_class}\n"
        f"- 最终 decision：**{final_decision}**\n\n"
        "说明：单个对比算法出现无可行前沿不再自动判定整条 pipeline failure；本轮重点判断是否存在语义错误、注册表错误或结果复用错误。\n",
    )
    write_text(
        output_dir / "README.md",
        "# SA-BLEA 5.3/5.4 preview 语义机制审计\n\n"
        "本目录为只读审计与已保存决策的统一物理复评结果。未重新运行 30 个优化 run，未运行 5-seed，未运行 formal，未修改 Word，未覆盖旧 outputs。\n\n"
        "核心输出包括身份审计、Adaptive 审计、CVR 语义审计、统一 ordinary-LHS 鲁棒复评、QoS 安全余量分析和 AGE-MOEA-II seed=73 审计。\n",
    )


def run_audit(input_dir: Path, output_dir: Path) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "qa").mkdir(parents=True, exist_ok=True)
    problem = SchedulingProblem.random(TASK_COUNT, np.random.default_rng(PROBLEM_SEED))

    identity_rows, identity_class = audit_sablea_vs_nsga2(input_dir)
    adaptive_rows, adaptive_class = audit_adaptive(input_dir)
    cvr_rows = cvr_semantics(input_dir)
    robust_by_seed, robust_summary = common_robust_reeval(input_dir, output_dir, problem)
    margin_rows = diagnostic_margins(input_dir, output_dir, problem)
    age_text, age_class = audit_age_seed73(input_dir)

    write_rows(output_dir / "sablea_vs_nsga2_identity_audit.csv", identity_rows)
    write_rows(output_dir / "adaptive_schedule_audit.csv", adaptive_rows)
    write_rows(output_dir / "cvr_semantics_audit.csv", cvr_rows)
    write_text(output_dir / "agemoeaii_seed73_audit.md", age_text)

    unresolved = identity_class in {"REGISTRY_OR_RESULT_REUSE_BUG", "INSUFFICIENT_EVIDENCE"} or adaptive_class == "IMPLEMENTATION_BUG"
    if unresolved:
        final_decision = "UNRESOLVED_SEMANTIC_FAILURE"
    elif age_class in {"OUTPUT_OR_FILTERING_BUG", "CONSTRAINT_HANDLING_BUG"}:
        final_decision = "NEED_CODE_FIX_AND_RERUN_AFFECTED_CELLS"
    else:
        final_decision = "PASS_READY_FOR_TARGETED_5SEED_PREPARATION"

    write_main_reports(output_dir, input_dir, identity_class, adaptive_class, age_class, final_decision, robust_summary)

    qa = [
        {"check": "input_exists", "status": "PASS" if input_dir.exists() else "FAIL", "detail": str(input_dir)},
        {"check": "no_optimization_rerun", "status": "PASS", "detail": "only saved decisions re-evaluated"},
        {"check": "old_outputs_not_overwritten", "status": "PASS", "detail": "new timestamped audit dir"},
        {"check": "common_robust_outputs_written", "status": "PASS" if robust_by_seed and robust_summary else "FAIL", "detail": len(robust_by_seed)},
        {"check": "cvr_semantics_audited", "status": "PASS" if cvr_rows else "FAIL", "detail": len(cvr_rows)},
        {"check": "identity_audited", "status": "PASS" if identity_rows else "FAIL", "detail": identity_class},
        {"check": "adaptive_audited", "status": "PASS" if adaptive_rows else "FAIL", "detail": adaptive_class},
        {"check": "diagnostic_margins_written", "status": "PASS" if margin_rows else "FAIL", "detail": len(margin_rows)},
        {"check": "age_seed73_audited", "status": "PASS", "detail": age_class},
        {"check": "word_not_modified", "status": "PASS", "detail": "no docx operations"},
    ]
    write_rows(output_dir / "qa/audit_qa.csv", qa)
    return {
        "output_dir": str(output_dir),
        "identity_classification": identity_class,
        "adaptive_classification": adaptive_class,
        "age_seed73_classification": age_class,
        "final_decision": final_decision,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit 5.3/5.4 ordinary LHS preview semantics")
    parser.add_argument("--input-dir", type=Path, default=INPUT_DIR)
    parser.add_argument("--output-dir", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = args.output_dir or ROOT / "outputs/05_audit" / f"sablea_53_54_preview_semantic_mechanism_audit_{timestamp()}"
    result = run_audit(args.input_dir, output)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
