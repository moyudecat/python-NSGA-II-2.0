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
        self.assertGreater(result["total_delay"], 0.0)
        self.assertGreater(result["total_energy"], 0.0)
        self.assertGreaterEqual(result["qos_violation"], 0.0)

    def test_generated_tasks_include_positive_mec_fields(self) -> None:
        problem = SchedulingProblem.random(4, np.random.default_rng(3))
        mec_fields = (
            "input_mb",
            "output_mb",
            "cpu_cycles_g",
            "service_size_mb",
            "qos_deadline_s",
            "local_cpu_ghz",
        )

        for task in problem.tasks:
            for field in mec_fields:
                self.assertTrue(hasattr(task, field))
                self.assertGreater(getattr(task, field), 0.0)

    def test_mec_physical_model_supports_all_execution_locations(self) -> None:
        problem = SchedulingProblem.random(6, np.random.default_rng(5))
        decisions = [0, 1, 2, 0, 1, 2]
        result = problem.mec_physical_evaluate(decisions, np.zeros(problem.dimension))

        self.assertGreater(result["total_delay"], 0.0)
        self.assertGreater(result["total_energy"], 0.0)
        self.assertGreaterEqual(result["qos_violation"], 0.0)


if __name__ == "__main__":
    unittest.main()
