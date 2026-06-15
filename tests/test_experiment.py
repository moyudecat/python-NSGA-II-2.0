import tempfile
import unittest
from pathlib import Path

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


if __name__ == "__main__":
    unittest.main()
