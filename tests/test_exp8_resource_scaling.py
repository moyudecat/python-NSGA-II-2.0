import csv
import tempfile
import unittest
from pathlib import Path

from experiments.exp8_resource_scaling import (
    FIGURE_NAMES,
    PAPER_TABLE_FIELDS,
    RAW_FIELDS,
    SUMMARY_FIELDS,
    run_exp8,
)


class Exp8ResourceScalingTests(unittest.TestCase):
    def test_exp8_writes_resource_scaling_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            raw_path = temp_path / "exp8_resource_scaling_raw.csv"
            summary_path = temp_path / "exp8_resource_scaling_summary.csv"
            paper_table_path = temp_path / "table_exp8_resource_scaling_summary.csv"
            figure_dir = temp_path / "figures"

            run_exp8(
                edge_resource_scales=[0.4, 0.8, 1.2],
                seeds=[0],
                task_count=6,
                population_size=8,
                generations=2,
                base_seed=19,
                boundary_samples=3,
                raw_path=raw_path,
                summary_path=summary_path,
                paper_table_path=paper_table_path,
                figure_dir=figure_dir,
            )

            self.assertTrue(raw_path.exists())
            self.assertTrue(summary_path.exists())
            self.assertTrue(paper_table_path.exists())
            for figure_name in FIGURE_NAMES:
                self.assertTrue((figure_dir / figure_name).exists())

            with raw_path.open(newline="", encoding="utf-8-sig") as handle:
                raw_rows = list(csv.DictReader(handle))
            self.assertTrue(raw_rows)
            self.assertEqual(set(raw_rows[0]), set(RAW_FIELDS))
            for row in raw_rows:
                self.assertGreater(float(row["total_delay"]), 0.0)
                self.assertGreater(float(row["total_energy"]), 0.0)
                self.assertGreaterEqual(float(row["qos_rate"]), 0.0)
                self.assertLessEqual(float(row["qos_rate"]), 1.0)
                self.assertGreaterEqual(float(row["local_ratio"]), 0.0)
                self.assertLessEqual(float(row["local_ratio"]), 1.0)
                self.assertGreaterEqual(float(row["edge_ratio"]), 0.0)
                self.assertLessEqual(float(row["edge_ratio"]), 1.0)
                self.assertGreaterEqual(float(row["cloud_ratio"]), 0.0)
                self.assertLessEqual(float(row["cloud_ratio"]), 1.0)
                total_ratio = (
                    float(row["local_ratio"])
                    + float(row["edge_ratio"])
                    + float(row["cloud_ratio"])
                )
                self.assertAlmostEqual(total_ratio, 1.0, places=6)
                self.assertGreaterEqual(float(row["online_runtime_s"]), 0.0)

            with summary_path.open(newline="", encoding="utf-8-sig") as handle:
                summary_rows = list(csv.DictReader(handle))
            self.assertTrue(summary_rows)
            self.assertEqual(set(summary_rows[0]), set(SUMMARY_FIELDS))
            self.assertGreaterEqual(len({row["edge_resource_scale"] for row in summary_rows}), 3)

            with paper_table_path.open(newline="", encoding="utf-8-sig") as handle:
                paper_rows = list(csv.DictReader(handle))
            self.assertTrue(paper_rows)
            self.assertEqual(set(paper_rows[0]), set(PAPER_TABLE_FIELDS))


if __name__ == "__main__":
    unittest.main()
