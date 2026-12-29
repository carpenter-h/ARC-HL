import unittest

import numpy as np

from arc_heuristic.relations import candidates


class RelationTests(unittest.TestCase):
    def fit(self, name, source, target):
        x, y = np.array(source), np.array(target)
        x.flags.writeable = False
        rules = candidates([(x, y)])
        for key, rule in rules.items():
            self.assertTrue(key.startswith("relations_"))
            self.assertNotIn(" ", key)
            np.testing.assert_array_equal(rule(x), y)
        return rules["relations_" + name]

    def test_copy_motif_from_center_or_outer_marks(self):
        g = np.zeros((4, 12), int)
        g[1, 1:4] = [1, 2, 1]
        g[1, 6] = 2
        g[1, 9:12] = [1, 0, 1]
        expected = g.copy()
        expected[1, 5:8] = expected[1, 9:12] = [1, 2, 1]
        self.fit("motifs", g, expected)

    def test_alternating_rows(self):
        rule = self.fit("rows_4", [[0, 9, 0, 0, 0]], [[0, 9, 4, 9, 4]])
        np.testing.assert_array_equal(rule(np.array([[2, 0, 0]])), [[2, 4, 2]])

    def test_extend_joined_background_only(self):
        self.fit(
            "flood_7",
            [[7, 0, 1, 0], [0, 0, 1, 0]],
            [[7, 7, 1, 0], [7, 7, 1, 0]],
        )

    def test_full_and_broken_frames(self):
        self.fit(
            "frames_4",
            [[3, 3, 3, 0, 3, 3, 3], [3, 0, 3, 0, 3, 0, 3], [3, 3, 3, 0, 3, 0, 3]],
            [[4, 4, 4, 0, 3, 3, 3], [4, 0, 4, 0, 3, 0, 3], [4, 4, 4, 0, 3, 0, 3]],
        )

    def test_partial_row_mapping(self):
        rule = self.fit("row_keys", [[1, 4, 4, 1], [2, 3, 0, 0]], [[1, 4, 4, 1], [2, 3, 3, 2]])
        self.assertIsNone(rule(np.array([[1, 4, 4, 1], [2, 0, 0, 0]])))

    def test_wrong_shapes_and_contradictory_demos(self):
        g = np.array([[7, 0, 0]])
        self.assertFalse(candidates([(g, g.T)]))
        self.assertFalse(candidates([(g, g), (g, g + 1)]))
