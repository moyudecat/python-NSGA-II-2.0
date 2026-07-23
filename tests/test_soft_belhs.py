import unittest

import numpy as np

from experiments.belhs_sampling import (
    generate_perturbation_samples,
    ordinary_lhs_unit,
    paper_aligned_belhs_unit_from_lhs,
    sample_hash,
)
from experiments.soft_belhs import (
    sample_distribution_statistics,
    soft_belhs_samples,
    soft_belhs_unit_samples,
    validate_strength,
)


class SoftBELHSTests(unittest.TestCase):
    def test_strength_zero_equals_ordinary_lhs(self) -> None:
        base, _cosine, soft = soft_belhs_unit_samples(8, 4, 3, 0.0)
        self.assertTrue(np.allclose(base, soft))

    def test_strength_one_equals_paper_aligned_belhs(self) -> None:
        base, cosine, soft = soft_belhs_unit_samples(8, 4, 3, 1.0)
        self.assertTrue(np.allclose(cosine, soft))
        self.assertTrue(np.allclose(soft, paper_aligned_belhs_unit_from_lhs(base)))

    def test_strength_half_is_convex_combination(self) -> None:
        base, cosine, soft = soft_belhs_unit_samples(8, 4, 3, 0.5)
        self.assertTrue(np.allclose(soft, 0.5 * base + 0.5 * cosine))

    def test_same_seed_reproducible(self) -> None:
        a = soft_belhs_samples(8, 4, -1.0, 1.0, 9, 0.5)[-1]
        b = soft_belhs_samples(8, 4, -1.0, 1.0, 9, 0.5)[-1]
        self.assertTrue(np.allclose(a, b))
        self.assertEqual(sample_hash(a), sample_hash(b))

    def test_different_seed_changes_samples(self) -> None:
        a = soft_belhs_samples(8, 4, -1.0, 1.0, 9, 0.5)[-1]
        b = soft_belhs_samples(8, 4, -1.0, 1.0, 10, 0.5)[-1]
        self.assertFalse(np.allclose(a, b))

    def test_mapping_monotone(self) -> None:
        values = np.linspace(0.01, 0.99, 100).reshape(-1, 1)
        for strength in (0.0, 0.25, 0.5, 0.75, 1.0):
            _base, _cosine, soft = soft_belhs_unit_samples(100, 1, 4, strength)
            # Sort by source u because LHS rows are permuted.
            order = np.argsort(_base[:, 0])
            self.assertTrue(np.all(np.diff(soft[order, 0]) >= -1e-12))
        direct = (1.0 - 0.5) * values + 0.5 * (0.5 - 0.5 * np.cos(np.pi * values))
        self.assertTrue(np.all(np.diff(direct[:, 0]) > 0))

    def test_output_in_bounds(self) -> None:
        samples = soft_belhs_samples(16, 5, -0.3, 0.7, 11, 0.5)[-1]
        self.assertTrue(np.isfinite(samples).all())
        self.assertGreaterEqual(float(samples.min()), -0.3)
        self.assertLessEqual(float(samples.max()), 0.7)

    def test_invalid_strength_raises(self) -> None:
        for value in (-0.1, 1.1, float("nan")):
            with self.assertRaises(ValueError):
                validate_strength(value)

    def test_sample_count_and_dimension(self) -> None:
        _base, _cosine, _soft, physical = soft_belhs_samples(7, 3, -1.0, 1.0, 12, 0.5)
        self.assertEqual(physical.shape, (7, 3))

    def test_sample_hash_stable(self) -> None:
        physical = soft_belhs_samples(8, 4, -1.0, 1.0, 13, 0.5)[-1]
        self.assertEqual(sample_hash(physical), sample_hash(physical.copy()))

    def test_integrates_with_unified_sampling_api(self) -> None:
        soft = generate_perturbation_samples("soft_belhs", 8, 4, -1.0, 1.0, seed=14, belhs_strength=0.5)
        ordinary = generate_perturbation_samples("ordinary_lhs", 8, 4, -1.0, 1.0, seed=14)
        paper = generate_perturbation_samples("paper_aligned_belhs", 8, 4, -1.0, 1.0, seed=14)
        self.assertTrue(np.allclose(soft, 0.5 * ordinary + 0.5 * paper))

    def test_distribution_statistics(self) -> None:
        base, _cosine, soft, physical = soft_belhs_samples(8, 4, -1.0, 1.0, 15, 0.5)
        stats = sample_distribution_statistics(soft, physical, base)
        self.assertEqual(stats["out_of_bound_count"], 0)
        self.assertEqual(stats["duplicate_count"], 0)
        self.assertTrue(stats["lhs_stratum_source_valid"])


if __name__ == "__main__":
    unittest.main()
