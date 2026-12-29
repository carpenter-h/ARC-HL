import unittest

import numpy as np

from arc_heuristic.restore import candidates


class RestorationTests(unittest.TestCase):
    def fit(self, name, x, y):
        x, y = np.array(x), np.array(y)
        x.flags.writeable = False
        rules = candidates([(x, y)])
        for key, rule in rules.items():
            self.assertTrue(key.startswith("restore_"))
            self.assertNotIn(" ", key)
            np.testing.assert_array_equal(rule(x), y)
        return rules["restore_" + name]

    def test_channel_protrusions_on_same_edge_and_crossing(self):
        x = np.zeros((12, 12), int)
        x[1:-1, 1:-1] = 3
        x[3:9, 3:9] = 7
        x[2, [4, 7]] = 7
        x[6, 2] = 7
        y = x.copy()
        y[:, [4, 7]] = 3
        y[6, :] = 3
        y[[0, 0, 11, 11], [4, 7, 4, 7]] = 7
        y[6, [0, -1]] = 7
        self.fit("channels", x, y)

    def test_background_stencils(self):
        x = [[3, 3, 5, 0, 0], [3, 3, 5, 0, 0], [0, 5, 0, 5, 0]]
        y = [[3, 3, 5, 3, 3], [3, 3, 5, 3, 3], [0, 5, 0, 5, 0]]
        self.fit("negative_3", x, y)

    def test_midpoint_cross(self):
        x = np.zeros((5, 7), int)
        x[2, [0, 6]] = 4
        y = x.copy()
        y[2, 2:5] = y[1:4, 3] = 8
        self.fit("midpoint_8", x, y)

    def test_bouncing_ray(self):
        self.fit(
            "bounce_6",
            [[0, 0, 0], [0, 0, 0], [0, 0, 0], [4, 0, 0]],
            [[6, 4, 6], [6, 6, 4], [6, 4, 6], [4, 6, 6]],
        )

    def test_distinct_colors_control_tail_length(self):
        x = [[1, 3, 0, 4], [0, 0, 0, 0], [0, 0, 0, 0]]
        y = [[1, 3, 0, 4], [8, 8, 0, 8], [8, 8, 0, 0]]
        self.fit("tails_8", x, y)

    def test_clipped_box_requires_turns_at_both_corners(self):
        x = [[2, 2, 0, 0], [0, 2, 2, 2], [2, 2, 0, 0]]
        y = [[2, 2, 0, 0], [6, 2, 2, 2], [2, 2, 0, 0]]
        rule = self.fit("pockets_6", x, y)
        through = np.array([[2, 2, 2, 2], [0, 2, 0, 0], [2, 2, 2, 2]])
        np.testing.assert_array_equal(rule(through), through)

    def test_reject_incompatible_shapes_and_conflicts(self):
        x = np.array([[2, 3, 4], [7, 6, 5]])
        self.assertFalse(candidates([(x, x.T)]))
        self.assertFalse(candidates([(x, x), (x, x + 1)]))
