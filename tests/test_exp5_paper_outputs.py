import csv
import tempfile
import unittest
from pathlib import Path

from experiments.exp5_paper_outputs import TABLE_FIELDS, generate_exp5_final_table


class Exp5PaperOutputsTests(unittest.TestCase):
    def test_exp5_final_paper_table_fields(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            summary_path = temp_path / "exp5_hv_igd_summary.csv"
            output_path = temp_path / "table_exp5_final_hv_igd_summary.csv"
            fields = [
                "method",
                "method_note",
                "generation",
                "HV_mean",
                "HV_std",
                "IGD_mean",
                "IGD_std",
                "best_delay_mean",
                "best_delay_std",
                "best_energy_mean",
                "best_energy_std",
                "feasible_ratio_mean",
                "feasible_ratio_std",
            ]
            with summary_path.open("w", newline="", encoding="utf-8-sig") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                writer.writerows(
                    [
                        {
                            "method": "NSGA-II",
                            "method_note": "baseline",
                            "generation": 0,
                            "HV_mean": 0.5,
                            "HV_std": 0.1,
                            "IGD_mean": 0.2,
                            "IGD_std": 0.02,
                            "best_delay_mean": 1,
                            "best_delay_std": 0,
                            "best_energy_mean": 1,
                            "best_energy_std": 0,
                            "feasible_ratio_mean": 1,
                            "feasible_ratio_std": 0,
                        },
                        {
                            "method": "SA-BLEA",
                            "method_note": "lite",
                            "generation": 0,
                            "HV_mean": 0.6,
                            "HV_std": 0.05,
                            "IGD_mean": 0.1,
                            "IGD_std": 0.01,
                            "best_delay_mean": 1,
                            "best_delay_std": 0,
                            "best_energy_mean": 1,
                            "best_energy_std": 0,
                            "feasible_ratio_mean": 1,
                            "feasible_ratio_std": 0,
                        },
                    ]
                )

            generate_exp5_final_table(summary_path, output_path)

            self.assertTrue(output_path.exists())
            with output_path.open(newline="", encoding="utf-8-sig") as handle:
                rows = list(csv.DictReader(handle))
            self.assertTrue(rows)
            self.assertEqual(set(rows[0]), set(TABLE_FIELDS))
            self.assertEqual({row["method"] for row in rows}, {"NSGA-II", "SA-BLEA"})
            for row in rows:
                int(row["HV_rank"])
                int(row["IGD_rank"])
                float(row["HV_improvement_vs_NSGAII_percent"])
                float(row["IGD_change_vs_NSGAII_percent"])


if __name__ == "__main__":
    unittest.main()
