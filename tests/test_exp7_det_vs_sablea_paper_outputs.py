import csv
import tempfile
import unittest
from pathlib import Path

from experiments.exp7_cvr_deterministic_counterexample import run_exp7_cvr
from experiments.exp7_det_vs_sablea_paper_outputs import TABLE_FIELDS, run_exp7_tradeoff_outputs


class Exp7DetVsSableaPaperOutputsTests(unittest.TestCase):
    def test_tradeoff_table_and_figure_exist_with_expected_fields(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            diagnostics_path = temp_path / "diagnostics.csv"
            table_path = temp_path / "table_exp7_det_vs_sablea_tradeoff.csv"
            figure_path = temp_path / "exp7_det_vs_sablea_cvr.png"

            run_exp7_cvr(
                task_count=4,
                seed=71,
                test_samples=20,
                pareto_path=temp_path / "missing_pareto.csv",
                summary_path=temp_path / "summary.csv",
                diagnostic_path=diagnostics_path,
                figure_dir=temp_path / "figures",
            )
            run_exp7_tradeoff_outputs(
                diagnostics_path=diagnostics_path,
                table_path=table_path,
                figure_path=figure_path,
            )

            self.assertTrue(table_path.exists())
            self.assertTrue(figure_path.exists())

            with table_path.open(newline="", encoding="utf-8-sig") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(set(rows[0]), set(TABLE_FIELDS))
            self.assertEqual({row["method"] for row in rows}, {"Det-NSGA-II", "SA-BLEA"})


if __name__ == "__main__":
    unittest.main()
