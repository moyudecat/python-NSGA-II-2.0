"""Precheck for SA-BLEA adaptive mechanism activation and targeted rerun.

This script does not run optimization. It audits whether the requested targeted
smoke/preview can be executed without inventing method parameters or creating a
new robust stress protocol.
"""

from __future__ import annotations

import csv
import json
import zipfile
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
AUDIT_INPUT = ROOT / "outputs/05_audit/sablea_53_54_preview_semantic_mechanism_audit_20260723_230727"
PREVIEW_INPUT = ROOT / "outputs/02_preview/sablea_53_54_ordinary_lhs_3seed_preview_20260723_191244"
DOC_CANDIDATES = [
    ROOT / "三四五修订版最终准备版.docx.docx",
    ROOT / "三四章改进合并版_衔接补充最终版.docx",
    ROOT / "三四章改进合并版_衔接补充版.docx",
]

TRACE_FIELDS = [
    "outer_generation",
    "individual_id",
    "inner_objective",
    "requested_inner_generations",
    "applied_inner_generations",
    "completed_inner_generations",
    "inner_population_size",
    "planned_inner_evaluations",
    "actual_inner_evaluations",
    "physical_evaluations",
    "dnn_evaluations",
    "cache_hits",
    "early_stop_triggered",
    "stop_reason",
    "best_value_initial",
    "best_value_final",
]


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_rows(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def read_docx_paragraphs(path: Path) -> list[str]:
    with zipfile.ZipFile(path) as archive:
        xml = archive.read("word/document.xml")
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    root = ET.fromstring(xml)
    paragraphs: list[str] = []
    for para in root.findall(".//w:p", ns):
        text = "".join(t.text or "" for t in para.findall(".//w:t", ns)).strip()
        if text:
            paragraphs.append(text)
    return paragraphs


def find_adaptive_definition() -> tuple[Path | None, list[str], dict[str, bool]]:
    for candidate in DOC_CANDIDATES:
        if not candidate.exists():
            continue
        paragraphs = read_docx_paragraphs(candidate)
        hits = [idx for idx, text in enumerate(paragraphs) if "4.3.3" in text or "自适应内层代数" in text]
        if not hits:
            continue
        start = max(0, hits[0] - 2)
        end = min(len(paragraphs), hits[0] + 8)
        excerpt = paragraphs[start:end]
        joined = "\n".join(excerpt)
        flags = {
            "has_linear_increase_rule": "逐步增加" in joined or "随外层进化过程逐步增加" in joined,
            "has_ceil_rule": "向上取整" in joined,
            "has_current_generation_variable": "当前外层进化代数" in joined,
            "has_max_outer_generation_variable": "外层最大进化代数" in joined,
            "has_min_max_inner_variable_names": "最小和最大迭代代数" in joined,
            "has_numeric_min_inner": any(token in joined for token in ("G_min=", "Gmin=", "最小迭代代数为", "最小代数为")),
            "has_numeric_max_inner": any(token in joined for token in ("G_max=", "Gmax=", "最大迭代代数为", "最大代数为")),
        }
        return candidate, excerpt, flags
    return None, [], {}


def audit_current_noop() -> dict[str, Any]:
    audit_csv = AUDIT_INPUT / "adaptive_schedule_audit.csv"
    rows = read_rows(audit_csv) if audit_csv.exists() else []
    physical_pairs = [
        (
            int(row["seed"]),
            int(float(row["sablea_final_physical_evaluations"])),
            int(float(row["wo_adaptive_final_physical_evaluations"])),
        )
        for row in rows
    ]
    dnn_pairs = [
        (
            int(row["seed"]),
            int(float(row["sablea_final_dnn_evaluations"])),
            int(float(row["wo_adaptive_final_dnn_evaluations"])),
        )
        for row in rows
    ]
    return {
        "audit_csv": str(audit_csv),
        "rows": len(rows),
        "all_decisions_equal": all(str(row.get("final_decision_hashes_equal")) == "True" for row in rows) if rows else False,
        "all_fronts_equal": all(str(row.get("final_front_hash_equal")) == "True" for row in rows) if rows else False,
        "physical_pairs": physical_pairs,
        "dnn_pairs": dnn_pairs,
        "root_cause": "preview code does not pass an adaptive inner-generation schedule into evaluate_population; w/o Adaptive only changes selection/recovery flags and saved outputs are identical.",
    }


def audit_robust_stress_alignment() -> dict[str, Any]:
    exp7_script = ROOT / "experiments/exp7_cvr_deterministic_counterexample.py"
    exp54_decisions = PREVIEW_INPUT / "exp54_ablation_study/final_solution_decisions.csv"
    exp54_rows = read_rows(exp54_decisions) if exp54_decisions.exists() else []
    return {
        "exp7_script_exists": exp7_script.exists(),
        "exp7_protocol_problem": "build_exp7_counterexample_problem(task_count=8), perturbation_bound=0.2, local/edge/cloud offloading",
        "exp54_problem": "SchedulingProblem.random(task_count=20, problem_seed=42), binary local/edge assignments",
        "exp54_saved_decision_rows": len(exp54_rows),
        "mapping_possible": False,
        "blocking_reason": "5.5 pressure protocol uses an 8-task counterexample and 3-class offloading semantics; 5.4 decisions are 20-task binary assignments. Reusing it would require a pre-registered mapping that is not present.",
    }


def create_outputs() -> dict[str, Any]:
    stamp = timestamp()
    impl_dir = ROOT / "outputs/06_implementation" / f"sablea_adaptive_mechanism_activation_{stamp}"
    smoke_dir = ROOT / "outputs/03_smoke" / f"sablea_targeted_mechanism_smoke_{stamp}"
    preview_dir = ROOT / "outputs/02_preview" / f"sablea_affected_cells_targeted_3seed_preview_{stamp}"
    for directory in (impl_dir, smoke_dir, preview_dir):
        (directory / "reports").mkdir(parents=True, exist_ok=False)
        (directory / "qa").mkdir(parents=True, exist_ok=True)

    doc_path, excerpt, adaptive_flags = find_adaptive_definition()
    noop = audit_current_noop()
    stress = audit_robust_stress_alignment()
    adaptive_executable = (
        bool(adaptive_flags)
        and adaptive_flags.get("has_linear_increase_rule", False)
        and adaptive_flags.get("has_ceil_rule", False)
        and adaptive_flags.get("has_numeric_min_inner", False)
        and adaptive_flags.get("has_numeric_max_inner", False)
    )
    robust_aligned = bool(stress["mapping_possible"])
    final_decision = "NEED_ADAPTIVE_METHOD_CONFIRMATION" if not adaptive_executable else "NEED_ROBUST_STRESS_PROTOCOL_ALIGNMENT" if not robust_aligned else "IMPLEMENTATION_OR_METRIC_FAILURE"

    write_text(
        impl_dir / "README.md",
        "# SA-BLEA Adaptive 机制激活前置审计\n\n"
        "本目录只保存机制一致性审计、阻断原因和定向重跑准备结论。未运行 smoke，未运行 3-seed preview，未运行 formal，未修改 Word，未覆盖旧 outputs。\n",
    )
    write_text(
        impl_dir / "reports/adaptive_paper_code_alignment_audit.md",
        "# Adaptive 论文—代码一致性审计\n\n"
        f"- 第四章候选文档：`{doc_path}`\n"
        f"- 自适应定义片段：\n\n" + "\n".join(f"> {line}" for line in excerpt) + "\n\n"
        "## 可执行性检查\n\n"
        + "\n".join(f"- {key}: {value}" for key, value in adaptive_flags.items())
        + "\n\n"
        "## 结论\n\n"
        "第四章给出了“随外层代数逐步增加、向上取整、由最小/最大内层代数限定”的公式语义，但当前可读取正文和冻结配置中没有找到 `G_min/G_max` 的数值。按预注册规则，不能为产生差异临时创造最小/最大代数，因此本轮停止在 `NEED_ADAPTIVE_METHOD_CONFIRMATION`。\n",
    )
    write_text(
        impl_dir / "reports/adaptive_noop_root_cause.md",
        "# Adaptive no-op 根因\n\n"
        f"- 证据来源：`{noop['audit_csv']}`\n"
        f"- 审计行数：{noop['rows']}\n"
        f"- 最终决策是否全部相同：{noop['all_decisions_equal']}\n"
        f"- 最终前沿是否全部相同：{noop['all_fronts_equal']}\n"
        f"- physical evaluations 对照：{noop['physical_pairs']}\n"
        f"- DNN evaluations 对照：{noop['dnn_pairs']}\n\n"
        f"根因判断：{noop['root_cause']}\n",
    )
    write_text(
        impl_dir / "reports/adaptive_fairness_baseline.md",
        "# Adaptive 公平基线冻结状态\n\n"
        "- 固定版本代数来源：未能从第四章或冻结配置中定位。\n"
        "- adaptive 总计划预算：未执行，原因是缺少可执行 `G_min/G_max`。\n"
        "- fixed 总计划预算：未执行，原因是固定代数来源未冻结。\n\n"
        "建议：在第四章或 `frozen_config` 中显式冻结 `inner_generations_min`、`inner_generations_max`、固定 baseline 代数，以及该消融究竟采用效率对比还是等预算质量对比。\n",
    )
    write_text(
        impl_dir / "reports/sablea_nsga2_trace_preparation.md",
        "# SA-BLEA 与 NSGA-II 轨迹记录准备\n\n"
        "本轮未运行新轨迹。建议后续在 offspring 生成后保存 parent population hash、candidate offspring hash、proxy prediction hash、surrogate ranking、selected indices、selected candidate hash、archive hash、feasible front hash、RNG state hash、DNN 调用数和物理调用数。NSGA-II 的代理字段应写为 `not_applicable`。\n",
    )
    write_text(
        impl_dir / "reports/robust_stress_protocol_alignment.md",
        "# Robust QoS 压力复评协议对齐审计\n\n"
        + "\n".join(f"- {key}: {value}" for key, value in stress.items())
        + "\n\n"
        "结论：当前 5.5 压力协议无法直接映射到 5.4 的 20 任务二元决策。按要求不能新造结果导向压力场景，因此 Robust QoS 压力复评停止，需先补充协议对齐定义。\n",
    )
    write_text(
        impl_dir / "reports/repair_recommendations.md",
        "# 修复建议\n\n"
        "1. 在第四章或配置文件中冻结自适应公式的数值参数：`inner_generations_min`、`inner_generations_max`、固定 baseline 代数、取整方式和提前停止规则。\n"
        "2. 将当前 `evaluate_population(problem, population, robust_context)` 改造为可接收每代 `applied_inner_generations` 或边界候选预算的接口，并保存 `adaptive_schedule_trace.csv`。\n"
        "3. 在代理预筛选函数中保存 candidate pool、proxy score/ranking 和 selected indices，支持 SA-BLEA vs NSGA-II 轨迹区分。\n"
        "4. 若要使用 5.5 压力协议验证 Robust QoS，需要预注册 5.4 决策到压力问题的映射；否则应使用 5.4 同一问题实例的独立诊断扰动协议，而不是称为 5.5 压力协议。\n",
    )
    write_rows(impl_dir / "adaptive_schedule_trace.csv", [], TRACE_FIELDS)
    write_json(
        impl_dir / "configs/precheck_context.json",
        {
            "audit_input": str(AUDIT_INPUT),
            "preview_input": str(PREVIEW_INPUT),
            "doc_path": str(doc_path) if doc_path else None,
            "adaptive_flags": adaptive_flags,
            "adaptive_executable": adaptive_executable,
            "robust_stress_aligned": robust_aligned,
            "final_decision": final_decision,
        },
    )
    write_text(
        impl_dir / "final_decision.md",
        f"# 最终决策\n\n**{final_decision}**\n\n"
        "本轮未进入 smoke 和 3-seed 定向 preview。原因是 Adaptive 缺少可执行数值配置，且 5.5 压力协议不能直接映射到 5.4 决策。\n",
    )

    smoke_readme = (
        "# targeted smoke 未执行\n\n"
        f"decision: **{final_decision}**\n\n"
        "按 Gate，缺少 Adaptive 可执行参数前不得运行 smoke。本目录仅作为本轮输出占位与审计记录，不包含实验结果。\n"
    )
    write_text(smoke_dir / "README.md", smoke_readme)
    write_text(smoke_dir / "smoke_gate_decision.md", smoke_readme)
    write_rows(
        smoke_dir / "qa/smoke_qa.csv",
        [
            {"check": "smoke_not_run", "status": "PASS", "detail": "blocked before execution"},
            {"check": "no_formal_run", "status": "PASS", "detail": "no formal"},
            {"check": "old_outputs_not_overwritten", "status": "PASS", "detail": "timestamped directory"},
        ],
        ["check", "status", "detail"],
    )

    preview_readme = (
        "# affected-cell 3-seed preview 未执行\n\n"
        f"decision: **{final_decision}**\n\n"
        "由于 smoke 未通过前置准入，本轮没有运行 4 methods × 3 seeds 的定向 preview，也没有重跑原 30 个完整 cell。\n"
    )
    write_text(preview_dir / "README.md", preview_readme)
    write_text(preview_dir / "preview_gate_decision.md", preview_readme)
    write_rows(
        preview_dir / "qa/preview_qa.csv",
        [
            {"check": "preview_not_run", "status": "PASS", "detail": "smoke blocked"},
            {"check": "no_30_cell_rerun", "status": "PASS", "detail": "none"},
            {"check": "old_outputs_not_overwritten", "status": "PASS", "detail": "timestamped directory"},
        ],
        ["check", "status", "detail"],
    )

    write_rows(
        impl_dir / "qa/precheck_qa.csv",
        [
            {"check": "audit_input_exists", "status": "PASS" if AUDIT_INPUT.exists() else "FAIL", "detail": str(AUDIT_INPUT)},
            {"check": "preview_input_exists", "status": "PASS" if PREVIEW_INPUT.exists() else "FAIL", "detail": str(PREVIEW_INPUT)},
            {"check": "adaptive_definition_found", "status": "PASS" if doc_path else "FAIL", "detail": str(doc_path)},
            {"check": "adaptive_numeric_min_max_found", "status": "PASS" if adaptive_executable else "FAIL", "detail": "G_min/G_max numeric values not found"},
            {"check": "robust_stress_alignment", "status": "PASS" if robust_aligned else "FAIL", "detail": stress["blocking_reason"]},
            {"check": "no_optimization_rerun", "status": "PASS", "detail": "precheck only"},
            {"check": "word_not_modified", "status": "PASS", "detail": "read-only docx parse"},
            {"check": "old_outputs_not_overwritten", "status": "PASS", "detail": "new timestamped dirs"},
        ],
        ["check", "status", "detail"],
    )
    return {
        "implementation_dir": str(impl_dir),
        "smoke_dir": str(smoke_dir),
        "preview_dir": str(preview_dir),
        "adaptive_executable": adaptive_executable,
        "robust_stress_aligned": robust_aligned,
        "final_decision": final_decision,
    }


def main() -> None:
    print(json.dumps(create_outputs(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
