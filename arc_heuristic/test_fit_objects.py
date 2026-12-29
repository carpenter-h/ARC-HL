import unittest

import numpy as np
from numpy.testing import assert_array_equal

from arc_heuristic.fit_objects import candidates


class FittedObjectsTests(unittest.TestCase):
    def test_color_frame_interior(self):
        x = np.array([[2, 0, 4, 4, 4], [0, 0, 4, 6, 4], [0, 0, 4, 4, 4]])
        x.flags.writeable = False
        rules = candidates([(x, np.array([[6]]))])
        rule = rules["obj_color_value4_interior"]
        test = np.array([[4, 4, 4, 4], [4, 1, 3, 4], [4, 4, 4, 4]])
        assert_array_equal(rule(test), [[1, 3]])
        self.assertIsNone(rule(np.array([[4, 4]])))
        self.assertIsNone(rule(np.array([[1]])))

    def test_select_unique_shape_by_color(self):
        x = np.array([[3, 3, 0, 2, 0, 1, 1], [0, 0, 0, 2, 0, 0, 0]])
        rule = candidates([(x, np.array([[2]]))])["obj_mono_unique_shape_pixel"]
        test = np.array([[3, 0, 5, 5, 0, 6], [3, 0, 0, 0, 0, 6]])
        assert_array_equal(rule(test), [[5]])
        self.assertIsNone(rule(np.array([[3, 0, 5]])))

    def test_mixed_object_size(self):
        x = np.array([[1, 2, 0, 6], [3, 0, 0, 6]])
        y = np.array([[1, 2], [3, 0]])
        rule = candidates([(x, y)])["obj_mixed_size3_isolated"]
        assert_array_equal(rule(np.array([[2, 0, 5, 6, 7]])), [[5, 6, 7]])

    def test_exact_fit_required_on_every_example(self):
        x = np.array([[1, 0, 2]])
        self.assertFalse(candidates([(x, np.array([[1]])), (x, np.array([[2]]))]))
        self.assertFalse(candidates([(x, np.array([[9]]))]))
        self.assertFalse(candidates([(x, x.T)]))
        self.assertFalse(candidates([]))
