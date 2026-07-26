import csv
import tempfile
import unittest
from pathlib import Path

from experiments.exp6_paper_outputs import TABLE_FIELDS, generate_exp6_paper_outputs


class Exp6PaperOutputsTests(unittest.TestCase):
    def test_exp6_paper_table_and_figure_exist(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            summary_path = temp_path / "exp6_ablation_summary.csv"
            table_path = temp_path / "table_exp6_ablation_summary.csv"
            figure_path = temp_path / "exp6_ablation_hv_igd.png"
            runtime_figure_path = temp_path / "exp6_runtime_comparison.png"
            fields = [
                "variant",
                "generation",
                "HV_mean",
                "HV_std",
                "IGD_mean",
                "IGD_std",
                "CVR_mean",
                "CVR_std",
                "online_runtime_s_mean",
                "online_runtime_s_std",
                "physical_evaluations_mean",
                "physical_evaluations_std",
                "dnn_evaluations_mean",
                "dnn_evaluations_std",
            ]
            variants = ["SA-BLEA", "w/o Surrogate", "w/o Adaptive Inner-GA", "w/o Robust QoS", "w/o LHS Stratification"]
            with summary_path.open("w", newline="", encoding="utf-8-sig") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                for index, variant in enumerate(variants):
                    writer.writerow(
                        {
                            "variant": variant,
                            "generation": 30,
                            "HV_mean": 0.8 - index * 0.01,
                            "HV_std": 0.001,
                            "IGD_mean": 0.02 + index * 0.01,
                            "IGD_std": 0.002,
                            "CVR_mean": 0.5,
                            "CVR_std": 0.01,
                            "online_runtime_s_mean": 1.0,
                            "online_runtime_s_std": 0.1,
                            "physical_evaluations_mean": 100,
                            "physical_evaluations_std": 0,
                            "dnn_evaluations_mean": 50,
                            "dnn_evaluations_std": 0,
                        }
                    )

            generate_exp6_paper_outputs(summary_path, table_path, figure_path, runtime_figure_path)

            self.assertTrue(table_path.exists())
            self.assertTrue(figure_path.exists())
            self.assertTrue(runtime_figure_path.exists())
            with table_path.open(newline="", encoding="utf-8-sig") as handle:
                rows = list(csv.DictReader(handle))
            self.assertTrue(rows)
            self.assertEqual(set(rows[0]), set(TABLE_FIELDS))
            self.assertEqual({row["variant"] for row in rows}, set(variants))


if __name__ == "__main__":
    unittest.main()
