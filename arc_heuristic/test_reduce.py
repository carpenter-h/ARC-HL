import unittest

import numpy as np

from arc_heuristic.reduce import candidates


class ReductionTests(unittest.TestCase):
    def fit(self, name, *examples):
        demos = [(np.array(x), np.array(y)) for x, y in examples]
        for x, _ in demos:
            x.flags.writeable = False
        rules = candidates(demos)
        for key, rule in rules.items():
            self.assertTrue(key.startswith("reduce_"))
            self.assertNotIn(" ", key)
            for x, y in demos:
                np.testing.assert_array_equal(rule(x), y)
        return rules["reduce_" + name]

    def test_divider_color_can_change(self):
        rule = self.fit(
            "bands",
            ([[1, 9, 2], [9, 9, 9], [3, 9, 4]], [[1, 2], [3, 4]]),
        )
        test = np.array([[2, 2, 0, 7], [0, 0, 0, 0], [5, 5, 0, 9]])
        np.testing.assert_array_equal(rule(test), [[2, 7], [5, 9]])

    def test_anchored_pieces_at_the_edges(self):
        self.fit(
            "anchor_8",
            ([[8, 6, 0, 0, 0, 8], [2, 0, 0, 0, 4, 0]], [[0, 0, 0], [0, 8, 6], [4, 2, 0]]),
        )

    def test_connector_shift(self):
        rule = self.fit(
            "chain_5",
            ([[2, 5, 0, 0, 0], [0, 0, 0, 5, 3]], [[2, 2, 3, 3], [0, 0, 0, 0]]),
        )
        # The second piece cannot move up without falling off the canvas.
        self.assertIsNone(rule(np.array([[2, 5, 0, 0, 3], [0, 0, 0, 5, 3]])))

    def test_downsample_ignores_noise(self):
        self.fit(
            "noise",
            (
                [[7, 7, 0, 3], [7, 7, 0, 0], [0, 0, 7, 7], [3, 0, 7, 7]],
                [[3, 0], [0, 3]],
            ),
        )

    def test_region_label_rejects_unseen_size(self):
        rule = self.fit(
            "area_class_1to2_3to4",
            ([[0, 0, 5]], [[2]]),
            ([[6, 0, 6]], [[2]]),
            ([[1, 1, 1]], [[4]]),
        )
        self.assertIsNone(rule(np.array([[1, 1, 0]])))

    def test_reject_nonreductions_and_inconsistent_labels(self):
        x = np.array([[3, 0], [3, 0]])
        self.assertFalse(candidates([(x, x)]))
        self.assertFalse(candidates([(x, np.array([[2]])), (x, np.array([[3]]))]))
