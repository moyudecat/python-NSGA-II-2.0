import csv
import tempfile
import unittest
from pathlib import Path

from experiments.exp10_multiseed_paper_outputs import TABLE_FIELDS, run_exp10_paper_outputs


class Exp10MultiseedPaperOutputsTests(unittest.TestCase):
    def test_paper_table_and_figures_are_written(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            source_path = temp_path / "source.csv"
            table_path = temp_path / "paper_table.csv"
            figure_dir = temp_path / "figures"
            source_path.write_text(
                "method,avg_error_mean,avg_error_std,online_search_s_mean,online_search_s_std\n"
                "Dense-MC,0.0,0.0,0.3,0.1\n"
                "LHS-Boundary,0.05,0.01,0.08,0.01\n"
                "Inner-GA-Physical,0.2,0.02,0.9,0.1\n"
                "Inner-GA-DNN,0.15,0.01,0.18,0.02\n",
                encoding="utf-8",
            )

            run_exp10_paper_outputs(source_path, table_path, figure_dir)

            self.assertTrue(table_path.exists())
            self.assertTrue((figure_dir / "exp10_boundary_error_bar.png").exists())
            self.assertTrue((figure_dir / "exp10_online_time_bar.png").exists())

            with table_path.open(newline="", encoding="utf-8-sig") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(set(rows[0]), set(TABLE_FIELDS))


if __name__ == "__main__":
    unittest.main()
