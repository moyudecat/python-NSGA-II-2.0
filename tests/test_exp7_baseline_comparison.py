import csv
import tempfile
import unittest
from pathlib import Path

from experiments.exp5_nsga2_mec_objective import run_exp5
from experiments.exp7_baseline_comparison import COMPARISON_FIELDS, FIGURE_NAMES, run_exp7


class Exp7BaselineComparisonTests(unittest.TestCase):
    def test_exp7_writes_comparison_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            pareto_path = temp_path / "pareto.csv"
            comparison_path = temp_path / "comparison.csv"
            figure_dir = temp_path / "figures"

            run_exp5(
                generations=2,
                population_size=6,
                task_count=4,
                seed=31,
                population_path=temp_path / "population.csv",
                pareto_path=pareto_path,
                convergence_path=temp_path / "convergence.csv",
                summary_path=temp_path / "summary.csv",
            )
            run_exp7(
                task_count=4,
                seed=31,
                random_samples=8,
                pareto_path=pareto_path,
                comparison_path=comparison_path,
                figure_dir=figure_dir,
            )

            self.assertTrue(comparison_path.exists())
            for figure_name in FIGURE_NAMES:
                self.assertTrue((figure_dir / figure_name).exists())

            with comparison_path.open(newline="", encoding="utf-8-sig") as handle:
                rows = list(csv.DictReader(handle))
            self.assertTrue(rows)
            self.assertEqual(set(rows[0]), set(COMPARISON_FIELDS))
            methods = {row["method"] for row in rows}
            self.assertTrue({"All-local", "All-edge", "Random", "Greedy"}.issubset(methods))
            for row in rows:
                qos_rate = float(row["qos_satisfaction_rate"])
                self.assertGreaterEqual(qos_rate, 0.0)
                self.assertLessEqual(qos_rate, 1.0)


if __name__ == "__main__":
    unittest.main()
