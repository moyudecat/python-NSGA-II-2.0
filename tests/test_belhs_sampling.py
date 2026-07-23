import unittest

import numpy as np

from experiments.belhs_sampling import (
    generate_perturbation_samples,
    ordinary_lhs_unit,
    paper_aligned_belhs_unit_from_lhs,
    sample_hash,
)
from experiments.feasible_2d_metrics import build_shared_feasible_2d_context, evaluate_feasible_2d_front


class BELHSSamplingTests(unittest.TestCase):
    def test_lhs_each_dimension_has_unique_strata(self) -> None:
        samples = ordinary_lhs_unit(8, 4, np.random.default_rng(1))
        for dim in range(samples.shape[1]):
            strata = np.floor(samples[:, dim] * 8).astype(int)
            self.assertEqual(set(strata.tolist()), set(range(8)))

    def test_lhs_sample_count(self) -> None:
        samples = generate_perturbation_samples("ordinary_lhs", 8, 3, -1.0, 1.0, seed=2)
        self.assertEqual(samples.shape, (8, 3))

    def test_bounds_are_respected(self) -> None:
        samples = generate_perturbation_samples("paper_aligned_belhs", 16, 5, -0.5, 0.25, seed=3)
        self.assertTrue(np.all(samples >= -0.5 - 1e-12))
        self.assertTrue(np.all(samples <= 0.25 + 1e-12))

    def test_belhs_formula_output(self) -> None:
        lhs = np.array([[0.0, 0.5, 1.0]])
        mapped = paper_aligned_belhs_unit_from_lhs(lhs)
        expected = np.array([[0.0, 0.5, 1.0]])
        self.assertTrue(np.allclose(mapped, expected))
        lhs_mid = np.array([[0.25, 0.75]])
        mapped_mid = paper_aligned_belhs_unit_from_lhs(lhs_mid)
        expected_mid = 0.5 - 0.5 * np.cos(np.pi * lhs_mid)
        self.assertTrue(np.allclose(mapped_mid, expected_mid))

    def test_belhs_stays_in_bounds(self) -> None:
        samples = generate_perturbation_samples("paper_aligned_belhs", 32, 6, -1.0, 1.0, seed=4)
        self.assertTrue(np.isfinite(samples).all())
        self.assertGreaterEqual(float(samples.min()), -1.0)
        self.assertLessEqual(float(samples.max()), 1.0)

    def test_same_seed_reproducible(self) -> None:
        a = generate_perturbation_samples("ordinary_lhs", 8, 3, -1.0, 1.0, seed=5)
        b = generate_perturbation_samples("ordinary_lhs", 8, 3, -1.0, 1.0, seed=5)
        self.assertTrue(np.allclose(a, b))
        self.assertEqual(sample_hash(a), sample_hash(b))

    def test_different_seed_changes_samples(self) -> None:
        a = generate_perturbation_samples("ordinary_lhs", 8, 3, -1.0, 1.0, seed=5)
        b = generate_perturbation_samples("ordinary_lhs", 8, 3, -1.0, 1.0, seed=6)
        self.assertFalse(np.allclose(a, b))

    def test_legacy_has_boundary_dimension_per_sample(self) -> None:
        samples = generate_perturbation_samples("legacy_boundary_enhanced", 8, 5, -1.0, 1.0, seed=7)
        boundary_hits = np.isclose(samples, -1.0) | np.isclose(samples, 1.0)
        self.assertTrue(np.all(boundary_hits.any(axis=1)))

    def test_three_methods_same_shape(self) -> None:
        methods = ["ordinary_lhs", "legacy_boundary_enhanced", "paper_aligned_belhs"]
        shapes = [generate_perturbation_samples(method, 8, 4, -1.0, 1.0, seed=8).shape for method in methods]
        self.assertEqual(shapes, [(8, 4), (8, 4), (8, 4)])

    def test_sample_hash_stable(self) -> None:
        samples = generate_perturbation_samples("paper_aligned_belhs", 8, 4, -1.0, 1.0, seed=9)
        self.assertEqual(sample_hash(samples), sample_hash(samples.copy()))

    def test_illegal_method_raises(self) -> None:
        with self.assertRaises(ValueError):
            generate_perturbation_samples("not_a_method", 8, 4, -1.0, 1.0, seed=10)

    def test_sample_count_less_than_one_raises(self) -> None:
        with self.assertRaises(ValueError):
            generate_perturbation_samples("ordinary_lhs", 0, 4, -1.0, 1.0, seed=10)

    def test_invalid_bounds_raise(self) -> None:
        with self.assertRaises(ValueError):
            generate_perturbation_samples("ordinary_lhs", 8, 4, 1.0, -1.0, seed=10)

    def test_integrates_with_feasible_2d_metrics(self) -> None:
        samples = generate_perturbation_samples("paper_aligned_belhs", 8, 3, -1.0, 1.0, seed=11)
        front = np.column_stack([np.sum(samples ** 2, axis=1) + 1.0, np.sum(np.abs(samples), axis=1) + 1.0])
        context = build_shared_feasible_2d_context([front])
        result = evaluate_feasible_2d_front(front, context)
        self.assertGreaterEqual(result["feasible_exact_2d_HV"], 0.0)
        self.assertFalse(result["no_feasible_front"])


if __name__ == "__main__":
    unittest.main()
