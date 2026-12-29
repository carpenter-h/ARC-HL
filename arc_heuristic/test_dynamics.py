import unittest

import numpy as np

from arc_heuristic import dynamics


class DynamicsTests(unittest.TestCase):
    def test_adhesion_on_both_axes(self):
        x = np.array([[2, 0, 0], [2, 0, 0], [0, 0, 0], [5, 5, 5], [0, 0, 3]])
        y = np.array([[0, 0, 0], [5, 0, 0], [5, 0, 0], [5, 5, 5], [0, 0, 5]])
        x.flags.writeable = False
        rule = dynamics.candidates([(x, y)])["dynamics_adhere"]
        np.testing.assert_array_equal(rule(x.T), y.T)
        self.assertNotIn("dynamics_adhere", dynamics.candidates([(x, y), (x, x)]))

    def test_mirrored_arms(self):
        grid = np.zeros((6, 6), int)
        grid[2:4, 2:4] = 7
        grid[0, 1] = 6
        expected = grid.copy()
        expected[np.ix_([0, 5], [1, 4])] = 6
        np.testing.assert_array_equal(dynamics._reflect_axes(grid), expected)

    def test_clipped_scaled_stamp(self):
        grid = np.zeros((6, 6), int)
        grid[1, 1:4] = [4, 4, 7]
        grid[4:, 3:5] = 7
        target = grid.copy()
        target[4:, :3] = 4
        np.testing.assert_array_equal(dynamics._copy_stamps(grid), target)

    def test_off_center_notch(self):
        grid = np.array([[2, 2, 2, 2], [2, 2, 0, 2], [0, 0, 0, 0],
                         [0, 5, 0, 0], [5, 5, 5, 0]])
        expected = np.array([[2, 2, 2, 2], [2, 2, 1, 2], [0, 1, 1, 1],
                             [0, 0, 0, 0], [0, 0, 0, 0]])
        np.testing.assert_array_equal(dynamics._fit_notches(grid), expected)

    def test_bounce(self):
        grid = np.zeros((5, 6), int)
        grid[:, 4:] = 2
        grid[0, 1] = grid[1, 2] = 8
        target = grid.copy()
        target[2, 3] = target[3, 2] = target[4, 1] = 3
        np.testing.assert_array_equal(dynamics._bounce(grid), target)

    def test_nonoverlapping_windows(self):
        grid = np.zeros((4, 5), int)
        target = grid.copy()
        target[:3, :3] = 1
        np.testing.assert_array_equal(dynamics._empty_windows(grid), target)

    def test_concentric_rings(self):
        grid = np.diag([3, 0, 3, 0, 3])
        expected = np.zeros_like(grid)
        expected[0, :] = expected[-1, :] = expected[:, 0] = expected[:, -1] = 3
        expected[2, 2] = 3
        np.testing.assert_array_equal(dynamics._concentric(grid), expected)
