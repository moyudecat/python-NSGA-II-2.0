import math
import unittest

import numpy as np

from experiments.native_54_robust_protocol import (
    add_common_front_metrics,
    build_native_54_diagnostic_set,
    reevaluate_assignment_by_sample,
    validate_binary_assignment,
)
from src.problem import SchedulingProblem


class TestNative54RobustProtocol(unittest.TestCase):
    def test_diagnostic_set_counts_and_hash(self):
        diagnostic = build_native_54_diagnostic_set()
        self.assertEqual(diagnostic.samples.shape, (1057, 20))
        self.assertEqual(diagnostic.context["lhs_count"], 256)
        self.assertEqual(diagnostic.context["one_at_a_time_count"], 40)
        self.assertEqual(diagnostic.context["two_at_a_time_count"], 760)
        self.assertEqual(diagnostic.context["center_count"], 1)
        self.assertEqual(diagnostic.context["sample_count"], 1057)
        self.assertEqual(diagnostic.context["set_hash"], build_native_54_diagnostic_set().context["set_hash"])

    def test_binary_assignment_validation(self):
        self.assertEqual(validate_binary_assignment([0, 1] * 10), [0, 1] * 10)
        with self.assertRaises(ValueError):
            validate_binary_assignment([0, 1, 2] + [0] * 17)

    def test_assignment_reevaluation_outputs_finite_metrics(self):
        diagnostic = build_native_54_diagnostic_set()
        problem = SchedulingProblem.random(task_count=20, rng=np.random.default_rng(42))
        sample_rows, summary = reevaluate_assignment_by_sample(problem, [0] * 20, diagnostic, method="test", seed=0)
        self.assertEqual(len(sample_rows), 1057)
        self.assertTrue(0.0 <= summary["diagnostic_qos_violation_rate"] <= 1.0)
        self.assertTrue(math.isfinite(summary["common_robust_delay"]))
        self.assertTrue(math.isfinite(summary["common_robust_energy"]))
        rows = add_common_front_metrics([summary])
        self.assertEqual(len(rows), 1)
        self.assertIn("common_robust_exact_2d_hv", rows[0])
        self.assertIn("common_robust_2d_igd", rows[0])


if __name__ == "__main__":
    unittest.main()
