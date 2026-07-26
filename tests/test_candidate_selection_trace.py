import json
import unittest
from dataclasses import dataclass

import numpy as np

from experiments.candidate_selection_trace import CandidateSelectionTrace, not_applicable_trace_row


@dataclass
class DummyIndividual:
    assignment: list[int]


class TestCandidateSelectionTrace(unittest.TestCase):
    def test_surrogate_trace_records_hashes_and_ranking(self):
        rng = np.random.default_rng(7)
        row = CandidateSelectionTrace(
            method="SA-BLEA",
            seed=101,
            generation=2,
            parent_population=[DummyIndividual([0, 1]), DummyIndividual([1, 0])],
            candidate_offspring=[DummyIndividual([0, 0]), DummyIndividual([1, 1])],
            selected_indices=[1],
            archive=[DummyIndividual([1, 1])],
            feasible_front=[DummyIndividual([1, 1])],
            rng=rng,
            dnn_call_count=2,
            physical_call_count=1,
            surrogate_prediction_values=[0.8, 0.2],
            physical_reevaluation_indices=[1],
        ).to_row()
        self.assertEqual(row["candidate_count"], 2)
        self.assertEqual(json.loads(row["surrogate_ranking"]), [1, 0])
        self.assertNotEqual(row["surrogate_prediction_hash"], "not_applicable")

    def test_nsga2_not_applicable_surrogate_fields(self):
        row = not_applicable_trace_row("NSGA-II", 101, 0, np.random.default_rng(3), 40)
        self.assertEqual(row["surrogate_prediction_hash"], "not_applicable")
        self.assertEqual(row["surrogate_prediction_values"], "not_applicable")
        self.assertEqual(row["surrogate_ranking"], "not_applicable")
        self.assertEqual(row["DNN_call_count"], 0)


if __name__ == "__main__":
    unittest.main()
