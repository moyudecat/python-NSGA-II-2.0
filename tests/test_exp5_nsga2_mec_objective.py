import csv
import tempfile
import unittest
from pathlib import Path

from experiments.exp5_nsga2_mec_objective import (
    CONVERGENCE_FIELDS,
    PARETO_FIELDS,
    POPULATION_FIELDS,
    SUMMARY_FIELDS,
    run_exp5,
)


class Exp5Nsga2MecObjectiveTests(unittest.TestCase):
    def test_exp5_writes_nsga2_mec_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            population_path = Path(temp_dir) / "population.csv"
            pareto_path = Path(temp_dir) / "pareto.csv"
            convergence_path = Path(temp_dir) / "convergence.csv"
            summary_path = Path(temp_dir) / "summary.csv"

            run_exp5(
                generations=2,
                population_size=6,
                task_count=4,
                seed=31,
                population_path=population_path,
                pareto_path=pareto_path,
                convergence_path=convergence_path,
                summary_path=summary_path,
            )

            self.assertTrue(population_path.exists())
            self.assertTrue(pareto_path.exists())
            self.assertTrue(convergence_path.exists())
            self.assertTrue(summary_path.exists())

            with population_path.open(newline="", encoding="utf-8-sig") as handle:
                population_rows = list(csv.DictReader(handle))
            self.assertTrue(population_rows)
            self.assertEqual(set(population_rows[0]), set(POPULATION_FIELDS))
            for row in population_rows:
                self.assertGreater(float(row["objective_delay"]), 0.0)
                self.assertGreater(float(row["objective_energy"]), 0.0)
                self.assertGreaterEqual(float(row["objective_penalty"]), 0.0)
                self.assertGreaterEqual(float(row["qos_satisfaction_rate"]), 0.0)
                self.assertLessEqual(float(row["qos_satisfaction_rate"]), 1.0)

            with pareto_path.open(newline="", encoding="utf-8-sig") as handle:
                pareto_rows = list(csv.DictReader(handle))
            self.assertGreaterEqual(len(pareto_rows), 1)
            self.assertEqual(set(pareto_rows[0]), set(PARETO_FIELDS))
            duplicate_keys = [
                (
                    row["assignment"],
                    row["objective_delay"],
                    row["objective_energy"],
                    row["objective_penalty"],
                )
                for row in pareto_rows
            ]
            self.assertEqual(len(duplicate_keys), len(set(duplicate_keys)))
            for row in pareto_rows:
                self.assertGreater(float(row["objective_delay"]), 0.0)
                self.assertGreater(float(row["objective_energy"]), 0.0)
                self.assertGreaterEqual(float(row["objective_penalty"]), 0.0)
                self.assertGreaterEqual(float(row["qos_satisfaction_rate"]), 0.0)
                self.assertLessEqual(float(row["qos_satisfaction_rate"]), 1.0)

            with convergence_path.open(newline="", encoding="utf-8-sig") as handle:
                convergence_rows = list(csv.DictReader(handle))
            self.assertTrue(convergence_rows)
            self.assertEqual(set(convergence_rows[0]), set(CONVERGENCE_FIELDS))
            for row in convergence_rows:
                self.assertGreaterEqual(int(row["unique_assignments"]), 1)

            with summary_path.open(newline="", encoding="utf-8-sig") as handle:
                summary_rows = list(csv.DictReader(handle))
            self.assertEqual(len(summary_rows), 1)
            self.assertEqual(set(summary_rows[0]), set(SUMMARY_FIELDS))


if __name__ == "__main__":
    unittest.main()
