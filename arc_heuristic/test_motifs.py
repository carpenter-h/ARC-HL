import unittest

import numpy as np
from numpy.testing import assert_array_equal

from arc_heuristic import completion, paths, motifs


class MotifTests(unittest.TestCase):
    def test_repair_rectangular_tile(self):
        grid = np.tile([[1, 2, 3], [4, 5, 6]], (3, 3))
        damaged = grid.copy()
        damaged[:3, 1:5] = 0
        damaged.flags.writeable = False
        assert_array_equal(motifs._periodic(damaged), grid)

    def test_broken_symmetry_with_hidden_edge(self):
        # A two-column occluder conceals a whole edge of a symmetric shape.
        damaged = np.array(
            [[0, 0, 1, 0, 1, 0, 0], [0, 8, 8, 1, 1, 1, 0], [0, 8, 8, 1, 0, 0, 0]]
        )
        expected = np.array(
            [[0, 0, 1, 0, 1, 0, 0], [0, 1, 1, 1, 1, 1, 0], [0, 0, 0, 1, 0, 0, 0]]
        )
        assert_array_equal(completion._occlusion(damaged), expected)

    def test_diagonal_components(self):
        g = np.array([[2, 0, 0, 2, 0, 0, 4], [0, 2, 0, 0, 2, 0, 4]])
        assert_array_equal(completion._frequent(g), [[2, 0], [0, 2]])

    def test_follow_target_until_contact(self):
        g = np.array([[2, 2, 0, 0, 0], [2, 0, 0, 8, 8]])
        assert_array_equal(motifs._toward(g), [[0, 0, 2, 2, 0], [0, 0, 2, 8, 8]])

    def test_bridge_rows(self):
        g = np.array([[1, 0, 0, 0, 6], [0, 0, 0, 0, 0], [3, 0, 0, 0, 7]])
        assert_array_equal(
            paths._bridge(g), [[1, 1, 5, 6, 6], [0, 0, 0, 0, 0], [3, 3, 5, 7, 7]]
        )

    def test_perimeter_arms(self):
        g = np.zeros((6, 6), int)
        g[1, 3] = 2
        g[4, 4] = 3
        out = motifs._double_frame(g)
        assert_array_equal(out[:, 0], [2, 2, 2, 3, 3, 3])
        assert_array_equal(out[1], np.full(6, 2))
        assert_array_equal(out[2, 1:-1], np.zeros(4))

    def test_empty_rectangle(self):
        g = np.array([[0, 0, 0, 1], [0, 0, 0, 0], [1, 1, 0, 1]])
        assert_array_equal(
            completion._rectangle(g), [[6, 6, 6, 1], [6, 6, 6, 0], [1, 1, 0, 1]]
        )


if __name__ == "__main__":
    unittest.main()
