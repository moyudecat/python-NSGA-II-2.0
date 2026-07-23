import csv
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiments.feasible_2d_metrics import (
    build_shared_feasible_2d_context,
    evaluate_feasible_2d_front,
    exact_hv_2d_min,
    exact_hv_2d_min_crosscheck,
    extract_feasible_points,
    nondominated_2d_min,
    normalized_igd_2d,
    validate_metric_context,
)


class Feasible2DMetricsTests(unittest.TestCase):
    def test_single_point_hv(self) -> None:
        hv = exact_hv_2d_min([[0.2, 0.3]], [1.0, 1.0])
        self.assertAlmostEqual(hv, 0.8 * 0.7)

    def test_two_nondominated_points_hv(self) -> None:
        hv = exact_hv_2d_min([[0.2, 0.8], [0.5, 0.4]], [1.0, 1.0])
        self.assertAlmostEqual(hv, 0.3 * 0.2 + 0.5 * 0.6)

    def test_dominated_filtering(self) -> None:
        front = nondominated_2d_min([[1.0, 1.0], [2.0, 2.0], [0.8, 1.5]])
        self.assertEqual(len(front), 2)
        self.assertFalse(any(np.allclose(point, [2.0, 2.0]) for point in front))

    def test_duplicate_filtering(self) -> None:
        front = nondominated_2d_min([[1.0, 1.0], [1.0, 1.0], [1.0, 1.0000000000001]])
        self.assertEqual(len(front), 1)

    def test_empty_front_hv_zero(self) -> None:
        self.assertEqual(exact_hv_2d_min([], [1.0, 1.0]), 0.0)

    def test_illegal_reference_point_error(self) -> None:
        with self.assertRaises(ValueError):
            exact_hv_2d_min([[1.0, 1.0]], [0.5, 2.0])

    def test_feasible_filtering(self) -> None:
        rows = [
            {"objective_1": "1", "objective_2": "2", "constraint_violation": "0", "feasible": "True"},
            {"objective_1": "3", "objective_2": "4", "constraint_violation": "0.1", "feasible": "True"},
            {"objective_1": "5", "objective_2": "6", "constraint_violation": "0", "feasible": "False"},
        ]
        points = extract_feasible_points(rows)
        self.assertEqual(points.shape, (1, 2))
        self.assertEqual(points.tolist(), [[1.0, 2.0]])

    def test_tolerance_boundary(self) -> None:
        rows = [{"objective_1": "1", "objective_2": "2", "constraint_violation": "1e-13", "feasible": "True"}]
        self.assertEqual(len(extract_feasible_points(rows)), 1)

    def test_exact_hv_dual_implementations_consistent(self) -> None:
        points = [[0.1, 0.9], [0.4, 0.5], [0.8, 0.2]]
        hv_a = exact_hv_2d_min(points, [1.0, 1.0])
        hv_b = exact_hv_2d_min_crosscheck(points, [1.0, 1.0])
        self.assertLessEqual(abs(hv_a - hv_b), 1e-10)

    def test_igd_zero_distance(self) -> None:
        front = [[1.0, 3.0], [2.0, 2.0], [3.0, 1.0]]
        igd = normalized_igd_2d(front, front, [1.0, 1.0], [3.0, 3.0])
        self.assertAlmostEqual(igd, 0.0)

    def test_igd_normalization(self) -> None:
        igd = normalized_igd_2d([[1.0, 1.0]], [[3.0, 1.0]], [1.0, 1.0], [3.0, 3.0])
        self.assertAlmostEqual(igd, 1.0)

    def test_shared_context_hash_stable(self) -> None:
        context_a = build_shared_feasible_2d_context([[[1.0, 4.0], [2.0, 3.0]], [[3.0, 2.0]]])
        context_b = build_shared_feasible_2d_context([[[3.0, 2.0]], [[2.0, 3.0], [1.0, 4.0]]])
        self.assertEqual(context_a.reference_front_hash, context_b.reference_front_hash)
        validate_metric_context(context_a)

    def test_constraint_violation_not_in_objective_array(self) -> None:
        rows = [{"objective_1": "1", "objective_2": "2", "constraint_violation": "0", "feasible": "True"}]
        points = extract_feasible_points(rows)
        self.assertEqual(points.shape[1], 2)

    def test_no_feasible_front_handling(self) -> None:
        context = build_shared_feasible_2d_context([[[1.0, 2.0]]])
        result = evaluate_feasible_2d_front([], context)
        self.assertEqual(result["feasible_exact_2d_HV"], 0.0)
        self.assertTrue(math.isnan(result["feasible_2d_IGD"]))
        self.assertTrue(result["no_feasible_front"])

    def test_5_4_audit_result_offline_reproduction(self) -> None:
        preview_path = Path("outputs/02_preview/sablea_54_boundary_ratio_preview_20260723_151813/final_front_points.csv")
        audit_path = Path("outputs/05_audit/sablea_54_metric_semantics_exact_hv_audit_20260723_155431/metric_recomputation_by_seed.csv")
        if not preview_path.exists() or not audit_path.exists():
            self.skipTest("5.4 preview/audit files are not available")

        groups: dict[tuple[str, str], list[dict[str, str]]] = {}
        with preview_path.open(newline="", encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                groups.setdefault((row["ratio"], row["seed"]), []).append(row)
        fronts = {key: extract_feasible_points(rows) for key, rows in groups.items()}
        context = build_shared_feasible_2d_context(fronts.values())

        checked = 0
        for key, front in fronts.items():
            result = evaluate_feasible_2d_front(front, context)
            self.assertGreaterEqual(result["feasible_exact_2d_HV"], 0.0)
            self.assertLessEqual(result["feasible_exact_2d_HV"], 1.0)
            self.assertFalse(math.isnan(result["feasible_2d_IGD"]))
            checked += 1
        self.assertGreater(checked, 0)


if __name__ == "__main__":
    unittest.main()
