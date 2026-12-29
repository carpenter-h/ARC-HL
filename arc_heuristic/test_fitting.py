import unittest

import numpy as np

from arc_heuristic import fit_color, fit_panels
from arc_heuristic.run import evaluate


class FittingTests(unittest.TestCase):
    def test_recolor_is_simultaneous_and_copies_unseen_colors(self):
        grid = np.array([[1, 2, 0]])
        grid.flags.writeable = False
        demos = [(grid, np.array([[2, 3, 0]]))]
        rule = fit_color.candidates(demos)["color_map_1to2_2to3"]
        np.testing.assert_array_equal(rule(np.array([[2, 5, 1]])), [[3, 5, 2]])
        self.assertFalse(fit_color.candidates(demos + [(grid, grid)]))

    def test_area_and_rank_ignore_color_identity(self):
        grid = np.array([[2, 2, 0, 3]])
        target = np.array([[2, 2, 0, 6]])
        rules = fit_color.candidates([(grid, target)])
        test = np.array([[7, 0, 4, 4]])
        for name in ("color_area_1to6", "color_rank_2to6"):
            np.testing.assert_array_equal(rules[name](test), [[6, 0, 4, 4]])

    def test_neighbors_do_not_wrap(self):
        grid = np.array([[3, 0, 0], [0, 0, 0]])
        target = np.array([[3, 7, 0], [7, 0, 0]])
        rules = fit_color.candidates([(grid, target)])
        self.assertIn("color_neighbors4_1to7", rules)
        self.assertNotIn("color_neighbors8_1to7", rules)

    def test_panel_exclusive_or(self):
        grid = np.array([[0, 3, 0, 3, 8, 0, 0, 7, 7]])
        target = np.array([[0, 4, 4, 0]])
        rule = fit_panels.candidates([(grid, target)])["panel_axis1_2_gap1_lut0440"]
        np.testing.assert_array_equal(rule(np.array([[1, 0, 8, 2, 6]])), [[0, 4]])
        self.assertIsNone(rule(np.array([[1, 0, 2, 6]])))
        self.assertFalse(fit_panels.candidates([(grid, target), (grid, target + 1)]))

    def test_panel_overlay_preserves_color(self):
        grid = np.array([[2, 0], [1, 0], [0, 3]])
        target = np.array([[2, 3]])
        rule = fit_panels.candidates([(grid, target)])["panel_axis0_3_gap0_first"]
        np.testing.assert_array_equal(rule(np.array([[0, 1], [5, 6], [2, 0]])), [[5, 1]])

    def test_v2_chooses_without_test_labels(self):
        demo = {"input": [[1, 0, 1]], "output": [[6, 0, 6]]}
        test = {"input": [[0, 1, 4]], "output": [[0, 6, 4]]}
        task = {"train": [demo], "test": [test]}
        good = evaluate("example", task, 2)
        self.assertEqual(good["rule"], "color_map_1to6")
        self.assertEqual((good["solved"], good["v1_solved"]), (1, 0))
        test["output"] = test["input"]
        bad = evaluate("example", task, 2)
        self.assertEqual(bad["rule"], good["rule"])
        self.assertEqual(bad["solved"], 0)

    def test_v1_wins_ties(self):
        demo = {"input": [[1, 2]], "output": [[2, 1]]}
        test = {"input": [[1, 1]], "output": [[2, 2]]}
        row = evaluate("example", {"train": [demo], "test": [test]}, 2)
        self.assertIn("color_map_1to2_2to1", row["perfect_rules"])
        self.assertEqual(row["rule"], "flip_left_right")
        self.assertFalse(row["solved"])
