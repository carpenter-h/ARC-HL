import unittest

import numpy as np

from arc_heuristic.fit_geometry import candidates


class FitGeometryTests(unittest.TestCase):
    def test_scale_and_tile(self):
        x = np.array([[1, 2], [3, 4]])
        y = np.array([[1, 1, 1, 2, 2, 2]] * 2 + [[3, 3, 3, 4, 4, 4]] * 2)
        rules = candidates([(x, y)])
        self.assertEqual(list(rules), ["geo_scale_2x3"])
        self.assertIsNone(rules["geo_scale_2x3"](np.ones((2, 11), int)))
        rules = candidates([(x, np.tile(x, (2, 3)))])
        self.assertEqual(list(rules), ["geo_tile_2x3"])
        self.assertFalse(candidates([(x, np.tile(x, (2, 2)))]))  # V1
        self.assertFalse(candidates([(x, y), (x, np.tile(x, (2, 3)))]))

    def test_stride_and_phase(self):
        x = np.arange(8).reshape(2, 4)
        rule = candidates([(x, np.array([[5, 7]]))])["geo_sample_2x2_1_1"]
        np.testing.assert_array_equal(rule(x.T), [[5], [7]])
        self.assertIsNone(rule(x[:, :3]))

    def test_margins_and_alignment(self):
        x = np.arange(9).reshape(3, 3)
        rule = candidates([(x, x[1:, 1:])])["geo_crop_1_0_1_0"]
        self.assertIsNone(rule(x[:1]))
        np.testing.assert_array_equal(rule(x[1:]), [[7, 8]])
        demos = [(x, x[1:, 1:]), (x[1:, 1:], x[1:, 1:])]
        rule = candidates(demos[::-1])["geo_crop_2x2_bottom_right"]
        np.testing.assert_array_equal(rule(x.T), [[4, 7], [5, 8]])
        self.assertIsNone(rule(x[:1]))

    def test_shift_clips_without_wrap(self):
        x = np.array([[0, 1, 0], [0, 0, 0]])
        y = np.array([[0, 0, 0], [2, 0, 0]])
        self.assertFalse(candidates([(x, y)]))
        rule = candidates([(x * 2, y)])["geo_shift_1_-1"]
        grid = np.array([[3, 5, 6], [1, 2, 3]])
        grid.flags.writeable = False
        np.testing.assert_array_equal(rule(grid), [[0, 0, 0], [5, 6, 0]])
