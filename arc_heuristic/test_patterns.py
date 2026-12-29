import unittest

import numpy as np

from arc_heuristic.patterns import RULES


class PatternTests(unittest.TestCase):
    def check(self, rule, grid, expected):
        source = np.array(grid, dtype=np.int8)
        source.flags.writeable = False
        actual = RULES[rule](source)
        if expected is None:
            self.assertIsNone(actual)
        else:
            np.testing.assert_array_equal(actual, expected)

    def test_swap(self):
        self.check("swap_two_colors", [[0, 8, 8]], [[8, 0, 0]])
        self.check("swap_two_colors", [[0, 1, 8]], None)
        self.check("swap_two_foreground_colors", [[0, 1, 8]], [[0, 8, 1]])
        self.check("swap_two_foreground_colors", [[0, 8]], None)

    def test_frequency(self):
        grid = [[3, 0, 3], [3, 0, 9]]
        self.check("most_frequent_cell", grid, [[3]])
        self.check("least_frequent_cell", grid, [[9]])
        self.check("fill_most_frequent", grid, [[3, 3, 3], [3, 3, 3]])
        self.check("least_frequent_cell", [[3, 3, 0, 9]], None)
        self.check("most_frequent_cell", [[3, 0]], None)

    def test_compress_adjacent_only(self):
        grid = [[1, 1, 0, 1], [1, 1, 0, 1], [2, 2, 0, 2], [1, 1, 0, 1]]
        self.check("compress_repeats", grid, [[1, 0, 1], [2, 0, 2], [1, 0, 1]])
        self.check("compress_repeats", [[0]], [[0]])

    def test_gravity_is_stable(self):
        grid = [[1, 0, 2], [0, 0, 3], [4, 5, 0]]
        self.check("gravity_up", grid, [[1, 5, 2], [4, 0, 3], [0, 0, 0]])
        self.check("gravity_down", grid, [[0, 0, 0], [1, 0, 2], [4, 5, 3]])
        self.check("gravity_right", grid, [[0, 1, 2], [0, 0, 3], [0, 4, 5]])
        self.check("gravity_left", grid, [[1, 2, 0], [3, 0, 0], [4, 5, 0]])

    def test_connect(self):
        grid = [[0, 2, 0], [1, 0, 1], [0, 2, 0]]
        self.check("connect_rows", grid, [[0, 2, 0], [1, 1, 1], [0, 2, 0]])
        self.check("connect_columns", grid, [[0, 2, 0], [1, 2, 1], [0, 2, 0]])
        self.check("connect_both", grid, None)
        self.check(
            "connect_both",
            [[1, 0, 1], [0, 0, 0], [1, 0, 1]],
            [[1, 1, 1], [1, 0, 1], [1, 1, 1]],
        )
        self.check("connect_rows", [[1, 0, 2, 0, 1]], [[1, 0, 2, 0, 1]])
