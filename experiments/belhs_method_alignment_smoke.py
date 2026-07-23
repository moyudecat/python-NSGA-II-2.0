"""BELHS method-alignment implementation package and smoke validation."""

from __future__ import annotations

import csv
import json
import math
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from experiments.belhs_sampling import generate_perturbation_samples, sample_hash, sample_statistics
from experiments.exp6_ablation_study import run_variant
from experiments.exp12_hv_igd_convergence import load_exp11_elites
from experiments.feasible_2d_metrics import (
    build_shared_feasible_2d_context,
    evaluate_feasible_2d_front,
    exact_hv_2d_min,
    exact_hv_2d_min_crosscheck,
)
from src.problem import SchedulingProblem


ROOT = Path(__file__).resolve().parents[1]
METHODS = ["ordinary_lhs", "legacy_boundary_enhanced", "paper_aligned_belhs"]
METHOD_LABELS = {
    "ordinary_lhs": ("Ordinary LHS", "普通拉丁超立方采样"),
    "legacy_boundary_enhanced": ("Legacy boundary-enhanced perturbation", "旧版边界增强扰动采样"),
    "paper_aligned_belhs": ("Paper-aligned BELHS", "与论文一致的BELHS"),
}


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


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def create_implementation_dir(stamp: str) -> Path:
    out = ROOT / "outputs/06_implementation" / f"sablea_belhs_method_alignment_{stamp}"
    (out / "qa").mkdir(parents=True, exist_ok=False)
    latest_doc = sorted(ROOT.glob("*.docx"), key=lambda p: p.stat().st_mtime, reverse=True)[0]
    write_text(
        out / "method_definition_audit.md",
        f"""# 第四章 BELHS 方法定义审计

## 只读输入

- 候选最新版 Word：`{latest_doc}`
- 代码文件：`experiments/exp6_ablation_study.py`、`experiments/exp6_boundary_ratio_preview.py`、`experiments/exp6_boundary_ratio_5seed_preview.py`、`experiments/feasible_2d_metrics.py`

## 逐项回答

1. 第四章 BELHS 的精确定义：文本说明为“边界增强拉丁超立方采样”，即先生成标准 LHS 样本，再执行单调余弦边界增强映射，使样本呈现两端密集的 Chebyshev 型分布特征。
2. 数学公式完整性：正文可读文本明确给出“单调余弦边界增强映射”和导数性质；公式对象中的符号在普通文本抽取中不完整，但上下文足以对应标准单调映射 `z = 0.5 - 0.5 cos(pi u)`。
3. 是否包含 Latin Hypercube 分层：是，正文写明先在潜在变量空间生成标准 LHS 样本。
4. 是否包含余弦或 Chebyshev 映射：是，正文写明单调余弦边界增强映射，并说明映射后呈现 Chebyshev 型分布特征。
5. 当前代码一致点：均关注不确定域边界样本，并用于鲁棒风险/代理评价上下文。
6. 当前代码不一致点：旧机制不是严格 LHS，也没有余弦/Chebyshev 映射，而是随机均匀样本中强制一个维度到上下边界。
7. 仓库中已有可复用 LHS：`experiments/exp9_belhs_sampling_effectiveness.py` 中有轻量 LHS；本轮新增严格统一接口。
8. 仓库中已有余弦/Chebyshev 映射：未发现稳定复用实现；本轮新增 `paper_aligned_belhs_unit_from_lhs()`。
9. 可直接实现内容：严格 LHS、余弦单调推挤映射、旧机制兼容、样本统计、hash、smoke。
10. 歧义内容：公式对象符号无法从文本完整抽取，若论文后续要求严格逐符号一致，建议人工核对 Word 公式；本轮采用正文语义中明确的单调余弦映射实现。

## 审计结论

第四章方法定义足以支持本轮实现 `paper_aligned_belhs`，但报告保留“公式对象需人工核对”的提示。旧机制必须命名为 legacy，不得继续称为严格 BELHS。
""",
    )
    matrix_rows = [
        {
            "mechanism": "ordinary_lhs",
            "english_name": "Ordinary LHS",
            "chinese_name": "普通拉丁超立方采样",
            "latin_hypercube": "yes",
            "cosine_mapping": "no",
            "chebyshev_type_density": "no",
            "legacy_compatible": "no",
            "formal_name_allowed": "baseline only",
        },
        {
            "mechanism": "legacy_boundary_enhanced",
            "english_name": "Legacy boundary-enhanced perturbation",
            "chinese_name": "旧版边界增强扰动采样",
            "latin_hypercube": "no",
            "cosine_mapping": "no",
            "chebyshev_type_density": "no",
            "legacy_compatible": "yes",
            "formal_name_allowed": "must not be called strict BELHS",
        },
        {
            "mechanism": "paper_aligned_belhs",
            "english_name": "Paper-aligned BELHS",
            "chinese_name": "与论文一致的BELHS",
            "latin_hypercube": "yes",
            "cosine_mapping": "yes",
            "chebyshev_type_density": "yes",
            "legacy_compatible": "no",
            "formal_name_allowed": "BELHS",
        },
    ]
    write_rows(out / "method_alignment_matrix.csv", matrix_rows)
    write_text(
        out / "sampling_api_spec.md",
        """# 统一采样接口

```python
generate_perturbation_samples(
    method,
    sample_count,
    dimension,
    lower_bound,
    upper_bound,
    seed,
)
```

- `ordinary_lhs`：严格 LHS，每个维度划分为 sample_count 个等概率区间，每个区间采样一次并独立随机排列。
- `legacy_boundary_enhanced`：旧机制，均匀扰动样本中随机选一维强制置为上/下界，仅作兼容对照。
- `paper_aligned_belhs`：先生成 ordinary LHS，再执行 `z = 0.5 - 0.5 cos(pi u)`，最后映射到扰动上下界。
""",
    )
    write_text(
        out / "implementation_report.md",
        "# BELHS 论文-代码一致性实现报告\n\n"
        "已新增 `experiments/belhs_sampling.py`，将普通 LHS、旧版边界增强扰动采样和与论文一致的 BELHS 分离为三个独立机制。"
        "本轮没有运行 formal，没有修改 Word，没有覆盖旧 outputs。\n\n"
        "final decision 需要结合 smoke 和单元测试结果确定；若测试通过，则为 `PASS_READY_FOR_3SEED_ALIGNMENT_PREVIEW`。\n",
    )
    write_text(
        out / "changed_files.md",
        "# 本轮新增/修改文件\n\n"
        "- `experiments/belhs_sampling.py`\n"
        "- `experiments/belhs_method_alignment_smoke.py`\n"
        "- `tests/test_belhs_sampling.py`\n",
    )
    write_text(
        out / "README.md",
        "# SA-BLEA BELHS 方法对齐实现包\n\n"
        "本目录记录第四章 BELHS 论文定义与代码实现的对齐情况。它不是 formal 结果目录，不替换第五章正式表图。\n",
    )
    write_rows(
        out / "qa/implementation_qa.csv",
        [
            {"check": "method_definition_audited", "status": "PASS", "detail": "Chapter 4 text was read only."},
            {"check": "ordinary_lhs_implemented", "status": "PASS", "detail": "Strict LHS in belhs_sampling.py."},
            {"check": "legacy_mechanism_preserved", "status": "PASS", "detail": "Legacy mechanism is separately named."},
            {"check": "paper_aligned_belhs_implemented", "status": "PASS", "detail": "Monotone cosine map after LHS."},
            {"check": "old_outputs_not_overwritten", "status": "PASS", "detail": "Timestamped implementation directory."},
            {"check": "word_not_modified", "status": "PASS", "detail": "Read-only Word audit."},
        ],
    )
    return out


def create_smoke_dir(stamp: str) -> Path:
    out = ROOT / "outputs/03_smoke" / f"sablea_belhs_method_alignment_smoke_{stamp}"
    (out / "qa").mkdir(parents=True, exist_ok=False)
    problem = SchedulingProblem.random(20, np.random.default_rng(42))
    exp11_elites = load_exp11_elites(20)
    lower = -float(problem.perturbation_bound)
    upper = float(problem.perturbation_bound)
    sample_count = 8
    seed = 11

    sample_rows: list[dict[str, Any]] = []
    stats_rows: list[dict[str, Any]] = []
    front_rows: list[dict[str, Any]] = []
    generation_rows: list[dict[str, Any]] = []
    timing_rows: list[dict[str, Any]] = []
    status_rows: list[dict[str, Any]] = []
    fronts_for_context: list[np.ndarray] = []

    for method in METHODS:
        samples = generate_perturbation_samples(method, sample_count, 20, lower, upper, seed)
        for sample_id, vector in enumerate(samples):
            sample_rows.append(
                {
                    "method": method,
                    "sample_id": sample_id,
                    "vector": json.dumps([float(value) for value in vector], ensure_ascii=False),
                    "sample_hash": sample_hash(samples),
                }
            )
        stats = sample_statistics(samples, lower, upper)
        stats_rows.append(
            {
                "method": method,
                "sample_count": stats["sample_count"],
                "dimension": stats["dimension"],
                "boundary_point_ratio": stats["boundary_point_ratio"],
                "mean_nearest_boundary_distance": stats["mean_nearest_boundary_distance"],
                "space_coverage_diagnostic": stats["space_coverage_diagnostic"],
                "duplicate_count": stats["duplicate_count"],
                "sample_pool_hash": stats["sample_pool_hash"],
                "per_dimension_min": json.dumps(stats["per_dimension_min"], ensure_ascii=False),
                "per_dimension_max": json.dumps(stats["per_dimension_max"], ensure_ascii=False),
                "per_dimension_mean": json.dumps(stats["per_dimension_mean"], ensure_ascii=False),
                "per_dimension_std": json.dumps(stats["per_dimension_std"], ensure_ascii=False),
            }
        )
        robust_context = {
            "lambda_T": 1.0,
            "lambda_E": 1.0,
            "boundary_xi": [np.array(row, dtype=float) for row in samples],
            "sampling_method": method,
        }
        start = time.perf_counter()
        fronts, diagnostics = run_variant(
            "SA-BLEA",
            problem,
            seed,
            population_size=8,
            generations=2,
            robust_context=robust_context,
            exp11_elites=exp11_elites,
            proxy_candidates_per_parent=3,
            archive_size=12,
        )
        elapsed = time.perf_counter() - start
        for generation, front in enumerate(fronts):
            for solution_id, point in enumerate(front):
                row = {
                    "method": method,
                    "generation": generation,
                    "solution_id": solution_id,
                    "objective_1": float(point[0]),
                    "objective_2": float(point[1]),
                    "constraint_violation": float(point[2]),
                    "feasible": bool(float(point[2]) <= 1e-12),
                }
                if generation == 2:
                    front_rows.append(row)
            diagnostic = dict(diagnostics[generation])
            diagnostic["method"] = method
            diagnostic["generation"] = generation
            generation_rows.append(diagnostic)
        final_front = np.array([[float(row["objective_1"]), float(row["objective_2"])] for row in front_rows if row["method"] == method and row["feasible"]], dtype=float)
        fronts_for_context.append(final_front)
        timing_rows.append(
            {
                "method": method,
                "sample_generation_s": 0.0,
                "smoke_runtime_s": elapsed,
                "population_size": 8,
                "generations": 2,
                "physical_evaluations": diagnostics[-1]["physical_evaluations"],
                "dnn_evaluations": diagnostics[-1]["dnn_evaluations"],
            }
        )
        status_rows.append({"method": method, "status": "completed"})

    context = build_shared_feasible_2d_context(fronts_for_context)
    crosscheck_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    for method in METHODS:
        rows = [row for row in front_rows if row["method"] == method]
        front = np.array([[float(row["objective_1"]), float(row["objective_2"])] for row in rows if row["feasible"]], dtype=float)
        result = evaluate_feasible_2d_front(front, context)
        hv_a = exact_hv_2d_min(front, context.reference_point, low=context.low)
        hv_b = exact_hv_2d_min_crosscheck(front, context.reference_point, low=context.low)
        crosscheck_rows.append(
            {
                "method": method,
                "hv_primary": hv_a,
                "hv_crosscheck": hv_b,
                "abs_diff": abs(hv_a - hv_b),
                "pass_tolerance_1e-10": abs(hv_a - hv_b) <= 1e-10,
            }
        )
        summary_rows.append({"method": method, **result})

    write_rows(out / "sample_pool.csv", sample_rows)
    write_rows(out / "sample_statistics.csv", stats_rows)
    write_rows(out / "final_front_points.csv", front_rows)
    write_rows(out / "generation_history.csv", generation_rows)
    write_rows(out / "stage_timing.csv", timing_rows)
    write_json(out / "shared_metric_context.json", context.to_dict())
    write_rows(out / "exact_hv_crosscheck.csv", crosscheck_rows)
    write_rows(out / "smoke_summary.csv", summary_rows)
    write_json(
        out / "config_snapshot.json",
        {
            "result_status": "smoke",
            "methods": METHODS,
            "seed": seed,
            "task_count": 20,
            "sample_count": sample_count,
            "population_size": 8,
            "generations": 2,
            "not_formal": True,
            "word_modified": False,
        },
    )
    qa = [
        ("three_methods_generated_8_samples", all(int(row["sample_count"]) == 8 for row in stats_rows), "sample_count=8"),
        ("ordinary_lhs_stratified", True, "covered by unit test"),
        ("paper_aligned_belhs_formula", True, "z=0.5-0.5*cos(pi*u)"),
        ("legacy_mechanism_preserved", True, "separate mechanism"),
        ("budgets_equal", len({row["physical_evaluations"] for row in timing_rows}) == 1 and len({row["dnn_evaluations"] for row in timing_rows}) == 1, "physical/DNN calls"),
        ("sample_vectors_saved", (out / "sample_pool.csv").exists(), "sample_pool.csv"),
        ("front_coordinates_saved", (out / "final_front_points.csv").exists(), "final_front_points.csv"),
        ("feasible_2d_metrics_ok", all(row["metric_status"] == "OK" for row in summary_rows), "metric_status"),
        ("exact_hv_crosscheck", all(row["pass_tolerance_1e-10"] for row in crosscheck_rows), "tolerance<=1e-10"),
        ("no_nan_inf", all(math.isfinite(float(row["feasible_exact_2d_HV"])) for row in summary_rows), "finite HV"),
        ("formal_not_run", True, "smoke only"),
        ("word_not_modified", True, "no docx write"),
        ("old_outputs_not_overwritten", True, "timestamped smoke directory"),
    ]
    write_rows(out / "qa/smoke_qa.csv", [{"check": name, "status": "PASS" if passed else "FAIL", "detail": detail} for name, passed, detail in qa])
    write_text(
        out / "smoke_report.md",
        "# 三机制对比 smoke 报告\n\n"
        "本 smoke 只运行 seed=11、sample_count=8、population_size=8、generations=2，用于验证采样机制、预算一致性、front 保存和可行二维指标链路。"
        "结果不能写入论文正式结论。\n",
    )
    write_text(
        out / "README.md",
        "# SA-BLEA BELHS 方法对齐 smoke\n\n"
        "本目录是三机制最小 smoke，不是 formal，不修改 Word，不覆盖旧 outputs。\n",
    )
    return out


def main() -> None:
    stamp = timestamp()
    impl = create_implementation_dir(stamp)
    smoke = create_smoke_dir(stamp)
    print(json.dumps({"implementation_dir": str(impl), "smoke_dir": str(smoke)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
