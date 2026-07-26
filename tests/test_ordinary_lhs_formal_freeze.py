import unittest

import numpy as np

from experiments.belhs_sampling import (
    EXPERIMENTAL_OR_LEGACY_METHODS,
    FORMAL_BELHS_STRENGTH,
    FORMAL_BOUNDARY_ENHANCEMENT_ENABLED,
    FORMAL_SAMPLING_METHOD,
    generate_formal_ordinary_lhs_samples,
    generate_perturbation_samples,
)


class OrdinaryLHSFormalFreezeTests(unittest.TestCase):
    def test_formal_constants_freeze_ordinary_lhs(self) -> None:
        self.assertEqual(FORMAL_SAMPLING_METHOD, "ordinary_lhs")
        self.assertEqual(FORMAL_BELHS_STRENGTH, 0.0)
        self.assertFalse(FORMAL_BOUNDARY_ENHANCEMENT_ENABLED)

    def test_formal_entry_matches_plain_ordinary_lhs(self) -> None:
        formal = generate_formal_ordinary_lhs_samples(8, 6, -1.0, 1.0, seed=123)
        plain = generate_perturbation_samples("ordinary_lhs", 8, 6, -1.0, 1.0, seed=123)
        self.assertTrue(np.allclose(formal, plain))

    def test_formal_lhs_has_complete_strata_per_dimension(self) -> None:
        sample_count = 8
        samples = generate_formal_ordinary_lhs_samples(sample_count, 5, -1.0, 1.0, seed=321)
        unit = (samples + 1.0) / 2.0
        for dim in range(unit.shape[1]):
            strata = np.floor(np.clip(unit[:, dim], 0.0, 1.0 - 1e-12) * sample_count).astype(int)
            self.assertEqual(set(strata.tolist()), set(range(sample_count)))

    def test_boundary_enhanced_methods_are_explicit_legacy_or_experimental(self) -> None:
        self.assertIn("legacy_boundary_enhanced", EXPERIMENTAL_OR_LEGACY_METHODS)
        self.assertIn("paper_aligned_belhs", EXPERIMENTAL_OR_LEGACY_METHODS)
        self.assertIn("soft_belhs", EXPERIMENTAL_OR_LEGACY_METHODS)
        legacy = generate_perturbation_samples("legacy_boundary_enhanced", 8, 4, -1.0, 1.0, seed=5)
        soft = generate_perturbation_samples("soft_belhs", 8, 4, -1.0, 1.0, seed=5, belhs_strength=0.5)
        self.assertEqual(legacy.shape, (8, 4))
        self.assertEqual(soft.shape, (8, 4))


if __name__ == "__main__":
    unittest.main()
