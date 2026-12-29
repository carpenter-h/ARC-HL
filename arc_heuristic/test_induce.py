import unittest

import numpy as np

from arc_heuristic.induce import candidates


class InductionTests(unittest.TestCase):
    def learn(self, demos):
        for x, _ in demos:
            x.flags.writeable = False
        rules = candidates(demos)
        (name,) = rules
        self.assertTrue(name.startswith("induce_"))
        self.assertNotIn(" ", name)
        self.assertEqual(list(candidates(demos)), [name])
        for x, y in demos:
            np.testing.assert_array_equal(rules[name](x), y)
        return rules[name]

    def test_multiple_predicates_and_copy_through(self):
        def example(color, space):
            x = np.array([[color, 0, 1, *([0] * space), color, color, 0, 1, 1]])
            y = np.array([[color, 0, 8, *([0] * space), color, color, 0, 5, 5]])
            return x, y

        rule = self.learn([example(2, 2), example(3, 3)])
        x, y = example(7, 1)
        np.testing.assert_array_equal(rule(x), y)

    def test_copy_from_a_ray_at_novel_distances(self):
        def example(h, color):
            x = np.zeros((h, 4), int)
            x[1, 2] = color
            y = x.copy()
            y[1:, 2] = color
            return x, y

        rule = self.learn([example(5, 4), example(7, 9)])
        x, y = example(9, 2)
        np.testing.assert_array_equal(rule(x), y)

    def test_one_cell_and_constant_color(self):
        rule = self.learn([(np.array([[3]]), np.array([[7]]))])
        np.testing.assert_array_equal(rule(np.zeros((2, 4), int)), np.full((2, 4), 7))

    def test_reject_shape_changes_and_conflicts(self):
        x = np.zeros((2, 3), int)
        self.assertFalse(candidates([(x, x.T)]))
        self.assertFalse(candidates([(x, x), (x, x + 1)]))

    def test_cannot_memorize_coordinate_on_featureless_background(self):
        x = np.zeros((5, 5), int)
        y = x.copy()
        y[2, 3] = 1
        self.assertFalse(candidates([(x, y)]))
