import unittest

import numpy as np
from numpy.testing import assert_array_equal

from arc_heuristic.structures import candidates


class StructureTests(unittest.TestCase):
    def test_color_transfer(self):
        x = np.array([[1, 1, 0], [1, 0, 7]])
        y = np.array([[7, 7, 0], [7, 0, 0]])
        x.flags.writeable = False
        rule = candidates([(x, y)])["structure_palette"]
        assert_array_equal(rule(np.array([[3, 0, 9, 9]])), [[0, 0, 3, 3]])

    def test_side_branch_stops_at_junction(self):
        x = np.ones((11, 11), dtype=int)
        x[4:7] = 0
        x[:8, 2:5] = 0
        y = x.copy()
        y[5, :] = 7
        y[:5, 3] = 7
        rule = candidates([(x, y)])["structure_branches_7"]
        assert_array_equal(rule(x.T), y.T)

    def test_unique_shape_across_diagonal_contacts(self):
        x = np.array([[5, 0, 0, 5, 0, 0, 5], [0, 5, 0, 0, 5, 0, 5]])
        y = np.array([[1, 0, 0, 1, 0, 0, 2], [0, 1, 0, 0, 1, 0, 2]])
        rule = candidates([(x, y)])["structure_odd_2_1"]
        assert_array_equal(rule(x[::-1]), y[::-1])

    def test_clipping(self):
        x = np.array([[6, 6, 0], [0, 0, 0], [0, 0, 0]])
        y = np.array([[6, 6, 2], [2, 2, 2], [0, 0, 0]])
        rule = candidates([(x, y)])["structure_outline_2"]
        assert_array_equal(rule(x.T), y.T)

    def test_incompatible_demo(self):
        x = np.array([[6, 6, 0]])
        self.assertFalse(candidates([(x, x.T)]))
        self.assertFalse(candidates([(x, x), (x, x + 1)]))
        self.assertFalse(candidates([]))
