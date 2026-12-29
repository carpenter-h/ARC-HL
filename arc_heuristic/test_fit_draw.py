import unittest

import numpy as np

from arc_heuristic.fit_draw import candidates


class DrawTests(unittest.TestCase):
    def test_holes_use_inferred_background_and_edge_connectivity(self):
        grid = np.array([[8, 1, 8], [1, 8, 1], [8, 1, 8]])
        grid.flags.writeable = False
        target = grid.copy()
        target[1, 1] = 0
        rule = candidates([(grid, target)])["draw_holes_bg8_ink0_fromany"]
        test = np.array([[1, 1, 1, 8], [1, 8, 1, 8], [1, 1, 1, 8]])
        np.testing.assert_array_equal(
            rule(test), [[1, 1, 1, 8], [1, 0, 1, 8], [1, 1, 1, 8]]
        )

    def test_join_only_selected_markers_and_preserve_obstacles(self):
        grid = np.array([[2, 0, 2, 0, 3], [3, 0, 0, 0, 3]])
        target = np.array([[2, 6, 2, 0, 3], [3, 0, 0, 0, 3]])
        rule = candidates([(grid, target)])["draw_join_rows_bg0_ink6_from2"]
        np.testing.assert_array_equal(
            rule(np.array([[2, 0, 3, 0, 2]])), [[2, 6, 3, 6, 2]]
        )

    def test_expand_corners_without_wrapping(self):
        grid = np.array([[1, 0, 0], [0, 0, 0]])
        target = np.array([[1, 0, 0], [0, 9, 0]])
        rule = candidates([(grid, target)])["draw_corners_bg0_ink9_fromany"]
        np.testing.assert_array_equal(
            rule(np.array([[0, 0, 0], [0, 2, 0]])), [[9, 0, 9], [0, 2, 0]]
        )

    def test_diagonal_projection(self):
        grid = np.array([[0, 0, 0], [0, 2, 0]])
        target = np.array([[4, 0, 4], [0, 2, 0]])
        rule = candidates([(grid, target)])["draw_line_x_bg0_ink4_fromany"]
        np.testing.assert_array_equal(
            rule(np.array([[2, 0], [0, 0]])), [[2, 0], [0, 4]]
        )

    def test_reject_inconsistent_or_uninformative_examples(self):
        grid = np.array([[1, 0, 0]])
        target = np.array([[1, 2, 2]])
        self.assertFalse(candidates([(grid, grid)]))
        self.assertFalse(candidates([(grid, grid.T)]))
        self.assertFalse(candidates([(grid, np.array([[1, 2, 3]]))]))
        self.assertFalse(candidates([(grid, target), (grid, grid)]))
