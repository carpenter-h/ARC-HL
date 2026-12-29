import unittest

import numpy as np
from numpy.testing import assert_array_equal

from arc_heuristic.objects import RULES


class ObjectTests(unittest.TestCase):
    def test_crop_and_select(self):
        grid = np.array([[0, 0, 0, 0, 0], [0, 7, 7, 3, 0], [0, 7, 3, 0, 7]])
        grid.flags.writeable = False
        expected = {
            "crop_foreground": [[7, 7, 3, 0], [7, 3, 0, 7]],
            "remove_isolated": [[0, 0, 0, 0, 0], [0, 7, 7, 0, 0], [0, 7, 0, 0, 0]],
            "extract_largest_color": [[7, 7, 0, 0], [7, 0, 0, 7]],
            "extract_smallest_color": [[0, 3], [3, 0]],
            "extract_largest_component": [[7, 7], [7, 0]],
            "extract_smallest_component": [[3]],
            "extract_largest_object": [[7, 7, 3], [7, 3, 0]],
            "extract_smallest_object": [[7]],
        }
        for name, result in expected.items():
            with self.subTest(rule=name):
                assert_array_equal(RULES[name](grid), result)

    def test_ties_prefer_first_cell(self):
        for name, rule in RULES.items():
            if name.startswith("extract_"):
                with self.subTest(rule=name):
                    assert_array_equal(rule(np.array([[9, 0, 1]])), [[9]])

    def test_no_foreground(self):
        grid = np.zeros((1, 1), dtype=int)
        for name, rule in RULES.items():
            with self.subTest(rule=name):
                if name == "remove_isolated":
                    assert_array_equal(rule(grid), grid)
                else:
                    self.assertIsNone(rule(grid))
