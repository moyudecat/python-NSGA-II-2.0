import unittest

import numpy as np

from experiments.belhs_sampling import generate_perturbation_samples
from experiments.exp6_ablation_study import VARIANT_CONFIGS, VARIANTS, iid_uniform_boundary_vectors


class IIDUniformAblationTests(unittest.TestCase):
    def test_variant_registry_uses_lhs_stratification_ablation(self) -> None:
        self.assertIn("w/o LHS Stratification", VARIANTS)
        self.assertNotIn("w/o BELHS", VARIANTS)
        self.assertFalse(VARIANT_CONFIGS["w/o LHS Stratification"].use_belhs)

    def test_iid_uniform_random_is_reproducible_and_bounded(self) -> None:
        a = generate_perturbation_samples("iid_uniform_random", 8, 20, -0.3, 0.3, seed=2042)
        b = generate_perturbation_samples("iid_uniform_random", 8, 20, -0.3, 0.3, seed=2042)
        c = generate_perturbation_samples("iid_uniform_random", 8, 20, -0.3, 0.3, seed=2043)
        self.assertTrue(np.allclose(a, b))
        self.assertFalse(np.allclose(a, c))
        self.assertTrue(np.isfinite(a).all())
        self.assertGreaterEqual(float(a.min()), -0.3)
        self.assertLessEqual(float(a.max()), 0.3)

    def test_iid_uniform_does_not_force_lhs_strata(self) -> None:
        sample_count = 8
        samples = generate_perturbation_samples("iid_uniform_random", sample_count, 20, -1.0, 1.0, seed=2042)
        unit = (samples + 1.0) / 2.0
        complete_dims = 0
        for dim in range(unit.shape[1]):
            strata = np.floor(np.clip(unit[:, dim], 0.0, 1.0 - 1e-12) * sample_count).astype(int)
            if set(strata.tolist()) == set(range(sample_count)):
                complete_dims += 1
        self.assertLess(complete_dims, unit.shape[1])

    def test_exp6_iid_boundary_helper_preserves_budget(self) -> None:
        vectors = iid_uniform_boundary_vectors(task_count=20, sample_count=8, seed=2042, bound=0.25)
        self.assertEqual(len(vectors), 8)
        self.assertTrue(all(vector.shape == (20,) for vector in vectors))
        self.assertTrue(all(np.all(vector >= -0.25) and np.all(vector <= 0.25) for vector in vectors))


if __name__ == "__main__":
    unittest.main()
