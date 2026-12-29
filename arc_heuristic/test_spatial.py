import unittest

import numpy as np

from arc_heuristic import spatial


class SpatialTests(unittest.TestCase):
    def test_drifting_period_and_clipping(self):
        grid = np.array([[2, 0, 0, 0, 0], [0, 0, 2, 0, 0]])
        target = np.zeros((5, 5), dtype=int)
        target[[0, 1, 2], [0, 2, 4]] = 2
        rule = spatial.candidates([(grid, target)])["spatial_extend_0_square"]
        np.testing.assert_array_equal(rule(grid[:, ::-1]), target[:, ::-1])
        self.assertIsNone(rule(np.array([[3, 0, 0], [0, 2, 0]])))

    def test_recolor_after_extending_a_partial_period(self):
        grid = np.array([[1, 2, 1]])
        target = np.array([[3, 2, 3, 2, 3, 2]])
        name = "spatial_extend_1_double_color_map_1to3"
        rule = spatial.candidates([(grid, target)])[name]
        np.testing.assert_array_equal(rule(np.array([[2, 1, 2]])), [[2, 3, 2, 3, 2, 3]])
        self.assertNotIn(name, spatial.candidates([(grid, target), (grid, target * 0)]))

    def test_ordered_counts_and_packing(self):
        grid = np.array([[2, 3, 2], [3, 3, 0]])
        np.testing.assert_array_equal(spatial._histogram(grid), [[3, 2], [3, 2], [3, 0]])
        np.testing.assert_array_equal(spatial._pack(grid), [[2, 3, 2, 3, 3]])
        self.assertIsNone(spatial._pack(np.ones((6, 6), int)))

    def test_marker_orientation_and_pooling(self):
        grid = np.array([[7, 7, 0], [7, 1, 0], [0, 0, 0]])
        expected = np.zeros((9, 9), int)
        expected[:4, :4] = expected[4:8, 4:8] = 7
        rule = spatial.candidates([(grid, expected)])["spatial_corner_blocks"]
        for k in range(4):
            np.testing.assert_array_equal(rule(np.rot90(grid, k)), np.rot90(expected, k))
        self.assertIsNone(spatial._block_zoom(np.array([[0, 1], [0, 2]])))
        np.testing.assert_array_equal(
            spatial._block_zoom(np.array([[0, 0], [4, 0]])), np.full((4, 4), 4)
        )

    def test_frame_stops_diagonals(self):
        grid = np.array([[0, 0, 0, 5], [0, 3, 0, 5], [0, 0, 0, 5], [5, 5, 5, 5]])
        target = np.repeat(np.repeat(grid, 2, axis=0), 2, axis=1)
        target[[0, 0, 1, 1, 4, 4, 5, 5], [0, 5, 1, 4, 1, 4, 0, 5]] = 6
        rule = spatial.candidates([(grid, target)])["spatial_frame_zoom_6"]
        np.testing.assert_array_equal(rule(grid), target)

    def test_edge_extension_and_rays(self):
        np.testing.assert_array_equal(
            spatial._edge_pad(np.array([[2]])), [[0, 2, 0], [2, 2, 2], [0, 2, 0]]
        )
        np.testing.assert_array_equal(
            spatial._diagonals(np.array([[0, 6, 0]]), strip=True),
            [[0, 0, 0], [0, 0, 6], [0, 6, 0]],
        )
        self.assertIsNone(spatial._diagonals(np.ones((1, 6), int), strip=True))
