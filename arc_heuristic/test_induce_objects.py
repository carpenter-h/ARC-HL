import unittest

import numpy as np
from numpy.testing import assert_array_equal

from arc_heuristic.induce_objects import candidates


class InducedObjectTests(unittest.TestCase):
    def test_repaint_by_rank(self):
        x = np.array([[2, 0, 2, 2, 0, 2, 2, 2]])
        y = np.array([[8, 0, 4, 4, 0, 1, 1, 1]])
        x.flags.writeable = False
        rules = candidates([(x, y)])
        self.assertTrue(rules)
        for name, rule in rules.items():
            self.assertTrue(name.startswith("synthobj_"))
            assert_array_equal(rule(x), y)
        test = np.array([[3, 3, 3, 3, 0, 3, 0, 3, 3]])
        assert_array_equal(next(iter(rules.values()))(test), [[1, 1, 1, 1, 0, 8, 0, 4, 4]])

    def test_fill_gaps(self):
        x = np.array([[7, 7, 0], [0, 7, 0]])
        y = np.array([[7, 7, 0], [9, 7, 0]])
        rule = candidates([(x, y)])["synthobj_mono_gaps_all_1to9"]
        assert_array_equal(rule(np.array([[2, 0], [2, 2]])), [[2, 9], [2, 2]])

    def test_empty_components(self):
        x = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]])
        y = x.copy()
        y[1, 1] = 3
        rule = candidates([(x, y)])["synthobj_empty_pixels_edge_0to3"]
        assert_array_equal(rule(x), y)

    def test_marker_transfer(self):
        x = np.array([[1, 1, 0, 3]])
        y = np.array([[3, 3, 0, 0]])
        rule = candidates([(x, y)])["synthobj_transfer_marker_erase"]
        assert_array_equal(rule(np.array([[6, 0, 2, 2, 2]])), [[0, 0, 6, 6, 6]])

    def test_frame_transfer(self):
        x = np.array([[4, 4, 4, 0, 0], [4, 7, 4, 0, 8], [4, 4, 4, 0, 0]])
        y = x.copy()
        y[1, 4] = 7
        rule = candidates([(x, y)])["synthobj_transfer_framed_keep"]
        assert_array_equal(rule(x), y)

    def test_inconsistent_pairs_and_shape_change(self):
        x = np.array([[7, 7]])
        self.assertFalse(candidates([(x, x), (x, x + 1)]))
        self.assertFalse(candidates([(x, x.T)]))
        self.assertFalse(candidates([]))
