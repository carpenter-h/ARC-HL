import unittest

import numpy as np

from arc_heuristic import propagate


class PropagationTests(unittest.TestCase):
    def test_replication(self):
        panel = np.array([[0, 6], [1, 2]])
        bar = np.full((2, 1), 4)
        grid = np.hstack([panel, bar, panel * 0])
        target = np.hstack([panel, bar, panel])
        grid.flags.writeable = False
        rule = propagate.candidates([(grid, target)])["propagate_copy_panel"]
        np.testing.assert_array_equal(rule(grid.T), target.T)
        self.assertIsNone(rule(target))
        self.assertNotIn("propagate_copy_panel", propagate.candidates([(grid, target), (grid, grid)]))

    def test_partial_period(self):
        grid = np.array([[0, 1, 0, 0, 1, 0, 0], [2, 1, 3, 2, 1, 0, 0]])
        expected = np.array([[0, 1, 0, 0, 1, 0, 0], [2, 1, 3, 2, 1, 3, 2]])
        np.testing.assert_array_equal(propagate._continue_columns(grid), expected)
        self.assertIsNone(propagate._continue_columns(grid[:, :3]))

    def test_horizontal_phase_preserves_row_order(self):
        motif = np.array([[1, 2, 3], [2, 3, 1]])
        grid = np.pad(np.tile(motif, (2, 2)), ((0, 1), (0, 1)))
        expected = np.array([[2, 3, 1, 2, 3, 1, 2], [3, 1, 2, 3, 1, 2, 3]])
        np.testing.assert_array_equal(propagate._shifted_pattern(grid), expected[[0, 1, 0, 1, 0]])

    def test_ring_ties(self):
        grid = np.array([[6, 0, 0, 0, 1], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]])
        expected = grid.copy()
        expected[-1] = [6, 6, 0, 1, 1]
        np.testing.assert_array_equal(propagate._nearest_rings(grid), expected)

    def test_spill_and_holes(self):
        grid = np.array([[5, 5, 5, 0], [5, 0, 0, 0], [5, 5, 5, 0]])
        target = grid.copy()
        target[1, 1:] = 8
        np.testing.assert_array_equal(propagate._spill(grid), target)
        self.assertFalse(propagate._holes_only(grid).any())
        grid[1, 2] = 5
        self.assertEqual(propagate._holes_only(grid).sum(), 3)

    def test_bridge_symmetry(self):
        grid = np.array([[1, 1, 1, 1], [0, 0, 0, 0], [0, 2, 2, 2]])
        expected = grid.copy()
        expected[1, 2] = 8
        np.testing.assert_array_equal(propagate._bridge(grid), expected)
        np.testing.assert_array_equal(propagate._bridge(grid.T), expected.T)

    def test_step_around_obstacle(self):
        grid = np.array([[0, 0], [5, 0], [0, 0], [2, 0]])
        np.testing.assert_array_equal(
            propagate._sidestep(grid), [[0, 2], [5, 2], [2, 2], [2, 0]]
        )
        self.assertIsNone(propagate._sidestep(grid[:, ::-1]))
