import unittest

import numpy as np
from numpy.testing import assert_array_equal

from arc_heuristic.extract import candidates


class ExtractTests(unittest.TestCase):
    def test_ring(self):
        x = np.array([[1, 7, 7, 7], [0, 7, 4, 7], [2, 7, 7, 7]])
        x.flags.writeable = False
        rule = candidates([(x, np.array([[4]]))])["extract_ring"]
        assert_array_equal(rule(np.where(x == 4, 9, x)), [[9]])
        self.assertIsNone(rule(np.zeros((2, 2), dtype=int)))

    def test_mirror_missing_region(self):
        x = np.array([[2, 6, 7, 7], [4, 8, 8, 4], [2, 6, 6, 2]])
        rule = candidates([(x, np.array([[6, 2]]))])["extract_mirror"]
        assert_array_equal(rule(np.fliplr(x)), [[2, 6]])

    def test_corner_centroids(self):
        x = np.array([[1, 0, 0, 0, 2], [1, 1, 0, 2, 2], [0, 0, 0, 0, 0],
                      [3, 3, 0, 4, 4], [3, 0, 0, 0, 4]])
        y = np.array([[3, 3, 4, 4], [3, 0, 0, 4], [1, 0, 0, 2], [1, 1, 2, 2]])
        rule = candidates([(x, y)])["extract_pack_0"]
        assert_array_equal(rule(x), y)

    def test_symbol_by_color(self):
        x = np.array([[6, 0], [0, 6]])
        y = np.array([[3, 0], [3, 3]])
        rule = candidates([(x, y)])["extract_symbol_cross"]
        assert_array_equal(rule(x[:, ::-1]), y)
        self.assertIsNone(rule(x + 1))

    def test_all_pairs_required(self):
        x = np.array([[3, 0], [0, 2]])
        self.assertFalse(candidates([(x, x), (x, x + 1)]))
        self.assertFalse(candidates([]))
