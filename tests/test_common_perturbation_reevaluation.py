import unittest

import numpy as np

from experiments.common_perturbation_reevaluation import (
    build_common_diagnostic_perturbations,
    reevaluate_representative_solutions,
    representative_solution_rows,
    restore_assignment,
    serialize_assignment,
)
from src.problem import SchedulingProblem


class CommonPerturbationReevaluationTests(unittest.TestCase):
    def test_common_set_reproducible(self) -> None:
        a = build_common_diagnostic_perturbations(4, -0.2, 0.2, diagnostic_lhs_count=8, seed=1)
        b = build_common_diagnostic_perturbations(4, -0.2, 0.2, diagnostic_lhs_count=8, seed=1)
        self.assertTrue(np.allclose(a.samples, b.samples))
        self.assertEqual(a.context["set_hash"], b.context["set_hash"])

    def test_different_methods_can_share_hash(self) -> None:
        common = build_common_diagnostic_perturbations(4, -0.2, 0.2, diagnostic_lhs_count=8, seed=2)
        self.assertEqual(common.context["set_hash"], common.rows[0]["set_hash"])

    def test_center_sample_correct(self) -> None:
        common = build_common_diagnostic_perturbations(3, -0.2, 0.2, diagnostic_lhs_count=4, seed=3)
        center_rows = [row for row in common.rows if row["diagnostic_set_type"] == "nominal_center"]
        self.assertEqual(len(center_rows), 1)
        self.assertTrue(np.allclose(common.samples[int(center_rows[0]["diagnostic_sample_id"])], np.zeros(3)))

    def test_boundary_samples_correct(self) -> None:
        common = build_common_diagnostic_perturbations(3, -0.2, 0.2, diagnostic_lhs_count=4, seed=4)
        boundary = [row for row in common.rows if row["diagnostic_set_type"] == "boundary_stress"]
        self.assertEqual(len(boundary), 6)
        for row in boundary:
            vector = common.samples[int(row["diagnostic_sample_id"])]
            self.assertEqual(np.sum(np.isclose(np.abs(vector), 0.2)), 1)

    def test_bounds(self) -> None:
        common = build_common_diagnostic_perturbations(5, -0.2, 0.2, diagnostic_lhs_count=8, seed=5)
        self.assertGreaterEqual(float(common.samples.min()), -0.2)
        self.assertLessEqual(float(common.samples.max()), 0.2)

    def test_representative_selection_reproducible(self) -> None:
        rows = [
            {"solution_id": "a", "assignment": serialize_assignment([0, 0]), "objective_1": 1.0, "objective_2": 5.0, "constraint_violation": 0.0, "feasible": True},
            {"solution_id": "b", "assignment": serialize_assignment([1, 1]), "objective_1": 5.0, "objective_2": 1.0, "constraint_violation": 0.0, "feasible": True},
            {"solution_id": "c", "assignment": serialize_assignment([0, 1]), "objective_1": 2.0, "objective_2": 2.0, "constraint_violation": 0.0, "feasible": True},
        ]
        a = representative_solution_rows(rows, source_strength=0.5, source_seed=7)
        b = representative_solution_rows(rows, source_strength=0.5, source_seed=7)
        self.assertEqual(a, b)
        self.assertEqual({row["solution_type"] for row in a}, {"minimum-delay", "minimum-energy", "balanced"})

    def test_physical_reevaluation_callable(self) -> None:
        problem = SchedulingProblem.random(4, np.random.default_rng(8))
        common = build_common_diagnostic_perturbations(4, -0.2, 0.2, diagnostic_lhs_count=4, seed=8, boundary_stress_dimensions=2)
        rows = [{"solution_id": "x", "assignment": serialize_assignment([0, 1, 0, 1]), "objective_1": 1.0, "objective_2": 2.0, "constraint_violation": 0.0, "feasible": True}]
        reps = representative_solution_rows(rows, source_strength=0.0, source_seed=8)
        result = reevaluate_representative_solutions(problem, reps, common)
        self.assertGreater(result[0]["mean_delay"], 0)
        self.assertGreater(result[0]["mean_energy"], 0)

    def test_percentiles_and_violation_range(self) -> None:
        problem = SchedulingProblem.random(4, np.random.default_rng(9))
        common = build_common_diagnostic_perturbations(4, -0.2, 0.2, diagnostic_lhs_count=4, seed=9, boundary_stress_dimensions=2)
        reps = representative_solution_rows(
            [{"solution_id": "x", "assignment": serialize_assignment([0, 1, 0, 1]), "objective_1": 1.0, "objective_2": 2.0, "constraint_violation": 0.0, "feasible": True}],
            source_strength=0.0,
            source_seed=9,
        )
        result = reevaluate_representative_solutions(problem, reps, common)[0]
        self.assertGreaterEqual(result["p95_delay"], result["p90_delay"])
        self.assertGreaterEqual(result["p95_energy"], result["p90_energy"])
        self.assertGreaterEqual(result["empirical_violation_rate"], 0)
        self.assertLessEqual(result["empirical_violation_rate"], 1)

    def test_empty_feasible_front(self) -> None:
        rows = [{"solution_id": "x", "assignment": serialize_assignment([0, 1]), "objective_1": 1.0, "objective_2": 2.0, "constraint_violation": 1.0, "feasible": False}]
        self.assertEqual(representative_solution_rows(rows, source_strength=0.0, source_seed=1), [])

    def test_assignment_serialization_roundtrip(self) -> None:
        assignment = [0, 1, 1, 0]
        self.assertEqual(restore_assignment(serialize_assignment(assignment)), assignment)

    def test_diagnostic_results_not_search_inputs(self) -> None:
        common = build_common_diagnostic_perturbations(3, -0.2, 0.2, diagnostic_lhs_count=4, seed=10)
        self.assertIn("post-search", common.context["usage"])
        self.assertIn("search", common.context["not_used_for"])


if __name__ == "__main__":
    unittest.main()
