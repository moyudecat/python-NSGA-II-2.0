import math
import unittest

import numpy as np

from experiments.front_diagnostic_metrics import additive_epsilon, build_context, coverage, decision_diversity, spacing, summarize_pair


class TestFrontDiagnosticMetrics(unittest.TestCase):
    def test_coverage_and_epsilon(self):
        a = np.asarray([[1.0, 1.0], [2.0, 0.5]])
        b = np.asarray([[1.5, 1.5], [3.0, 3.0]])
        context = build_context(a, b)
        self.assertEqual(coverage(a, b), 1.0)
        self.assertLessEqual(additive_epsilon(a, b, context), 0.0)

    def test_empty_front_handling(self):
        empty = np.empty((0, 2))
        b = np.asarray([[1.0, 1.0]])
        self.assertEqual(coverage(empty, b), 0.0)
        self.assertTrue(math.isnan(coverage(b, empty)))
        self.assertTrue(math.isinf(additive_epsilon(empty, b)))

    def test_spacing_and_decision_diversity(self):
        points = np.asarray([[1.0, 2.0], [2.0, 1.0], [1.5, 1.5]])
        self.assertGreaterEqual(spacing(points, build_context(points)), 0.0)
        self.assertGreater(decision_diversity([[0, 1, 0], [1, 1, 0], [1, 0, 1]]), 0.0)
        summary = summarize_pair(points, points, [[0, 1]], [[1, 0]])
        self.assertIn("coverage_a_b", summary)
        self.assertIn("decision_diversity_a", summary)


if __name__ == "__main__":
    unittest.main()
