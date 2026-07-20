import csv
import tempfile
import unittest
from pathlib import Path

from experiments.exp5_nsga2_mec_objective import run_exp5
from experiments.exp6_visualize_nsga2_mec_results import FIGURE_NAMES, SUMMARY_FIELDS, run_exp6


class Exp6VisualizeNsga2MecResultsTests(unittest.TestCase):
    def test_exp6_writes_figures_and_summary(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            population_path = temp_path / "population.csv"
            pareto_path = temp_path / "pareto.csv"
            exp5_summary_path = temp_path / "exp5_summary.csv"
            convergence_path = temp_path / "convergence.csv"
            figure_dir = temp_path / "figures"
            summary_path = temp_path / "exp6_summary.csv"

            run_exp5(
                generations=2,
                population_size=6,
                task_count=4,
                seed=31,
                population_path=population_path,
                pareto_path=pareto_path,
                convergence_path=convergence_path,
                summary_path=exp5_summary_path,
            )
            run_exp6(
                population_path=population_path,
                pareto_path=pareto_path,
                summary_path=exp5_summary_path,
                convergence_path=convergence_path,
                figure_dir=figure_dir,
                visualization_summary_path=summary_path,
            )

            for figure_name in FIGURE_NAMES:
                self.assertTrue((figure_dir / figure_name).exists())
            self.assertTrue(summary_path.exists())

            with summary_path.open(newline="", encoding="utf-8-sig") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 1)
            self.assertEqual(set(rows[0]), set(SUMMARY_FIELDS))
            self.assertGreaterEqual(int(rows[0]["num_pareto_solutions"]), 1)
            self.assertGreaterEqual(int(rows[0]["unique_assignments"]), 1)


if __name__ == "__main__":
    unittest.main()
