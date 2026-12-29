import unittest

import numpy as np

from arc_heuristic.run import evaluate
from arc_heuristic.solver import grid_error, select_rule


class SearchTests(unittest.TestCase):
    def test_exact_count_beats_lower_mean_error(self):
        zeros = np.zeros((1, 4), int)
        ones = np.ones_like(zeros)
        demos = [(zeros, zeros), (ones, ones)]
        rules = {
            "near": lambda x: x ^ np.array([[0, 0, 0, 1]]),
            "one_match": lambda x: zeros,
        }
        self.assertEqual(select_rule(demos, rules), ("one_match", 1, 0.5, []))

    def test_error_then_fixed_order(self):
        grid = np.array([[1, 2]])
        rules = {"wrong_size": lambda g: g.T, "first": lambda g: g, "second": lambda g: g}
        self.assertEqual(select_rule([(grid, np.array([[1, 3]]))], rules), ("first", 0, 0.5, []))
        self.assertEqual(select_rule([(grid, grid)], rules), ("first", 1, 0, ["first", "second"]))
        self.assertEqual(grid_error(None, grid), 1)
        self.assertEqual(grid_error(grid.T, grid), 1)

    def test_test_labels_cannot_break_ties_and_every_output_must_match(self):
        # A symmetric demonstration allows both identity and reflection.
        example = {"input": [[1, 1]], "output": [[1, 1]]}
        other = {"input": [[1, 2]], "output": [[2, 1]]}
        task = {"train": [example], "test": [example, other]}
        result = evaluate("synthetic", task)
        self.assertEqual(result["rule"], "identity")
        self.assertEqual(result["exact_tests"], 1)
        self.assertEqual(result["solved"], 0)
        other["output"] = other["input"]
        result = evaluate("synthetic", task)
        self.assertEqual(result["rule"], "identity")
        self.assertEqual(result["solved"], 1)
