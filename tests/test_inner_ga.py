import unittest

import numpy as np

from src.ga_inner import InnerGA
from src.problem import SchedulingProblem


class InnerGATests(unittest.TestCase):
    def test_solver_returns_valid_permutation(self) -> None:
        rng = np.random.default_rng(2)
        problem = SchedulingProblem.random(5, rng)
        schedule, metrics = InnerGA(problem, 6, 2).solve(np.zeros(5), rng)

        self.assertEqual(sorted(schedule), list(range(5)))
        self.assertIn("makespan", metrics)


if __name__ == "__main__":
    unittest.main()
