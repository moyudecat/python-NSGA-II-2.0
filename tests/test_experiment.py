import json
import tempfile
import unittest
from numbers import Real
from pathlib import Path

import numpy as np

from src.config import ExperimentConfig
from src.experiment import run_experiment


class ExperimentTests(unittest.TestCase):
    def test_end_to_end_experiment(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "result.json"
            config = ExperimentConfig(
                task_count=4,
                outer_population=4,
                outer_generations=1,
                inner_population=4,
                inner_generations=1,
                output_path=str(output),
            )
            result = run_experiment(config)

            self.assertTrue(output.exists())
            self.assertTrue(result["pareto_front"])
            self.assertIn("summary", result)

            saved_result = json.loads(output.read_text(encoding="utf-8"))
            self.assertIn("tasks", saved_result)
            self.assertTrue(saved_result["tasks"])
            self.assertTrue(saved_result["pareto_front"])

            solution = saved_result["pareto_front"][0]
            required_fields = {
                "xi",
                "schedule",
                "physical",
                "surrogate",
                "absolute_error",
                "relative_error",
            }
            self.assertTrue(required_fields.issubset(solution))

            self.assertIsInstance(solution["xi"], (list, np.ndarray))
            self.assertGreater(len(solution["xi"]), 0)
            self.assertTrue(all(isinstance(value, Real) for value in solution["xi"]))

            self.assertTrue(
                {"makespan", "energy", "tardiness"}.issubset(solution["physical"])
            )
            self.assertTrue(
                {"makespan", "energy"}.issubset(solution["surrogate"])
            )
            self.assertIsInstance(solution["absolute_error"], Real)
            self.assertIsInstance(solution["relative_error"], Real)
            self.assertGreaterEqual(solution["absolute_error"], 0.0)
            self.assertGreaterEqual(solution["relative_error"], 0.0)


if __name__ == "__main__":
    unittest.main()
