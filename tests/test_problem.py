import unittest

import numpy as np

from src.problem import SchedulingProblem


class SchedulingProblemTests(unittest.TestCase):
    def test_generated_problem_and_physical_model(self) -> None:
        problem = SchedulingProblem.random(4, np.random.default_rng(1))
        xi = np.zeros(problem.dimension)
        result = problem.physical_evaluate([0, 1, 2, 3], xi)

        self.assertEqual(problem.dimension, 4)
        self.assertGreater(result["makespan"], 0.0)
        self.assertGreater(result["energy"], 0.0)


if __name__ == "__main__":
    unittest.main()
