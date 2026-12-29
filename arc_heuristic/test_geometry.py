import unittest

import numpy as np

from arc_heuristic.geometry import RULES


class GeometryTests(unittest.TestCase):
    def test_rectangular_symmetries(self):
        grid = np.array([[1, 2, 3], [4, 5, 6]])
        expected = {
            "identity": grid,
            "flip_left_right": [[3, 2, 1], [6, 5, 4]],
            "flip_up_down": [[4, 5, 6], [1, 2, 3]],
            "transpose": [[1, 4], [2, 5], [3, 6]],
            "reflect_anti_diagonal": [[6, 3], [5, 2], [4, 1]],
            "rotate_90_ccw": [[3, 6], [2, 5], [1, 4]],
            "rotate_180": [[6, 5, 4], [3, 2, 1]],
            "rotate_90_cw": [[4, 1], [5, 2], [6, 3]],
        }
        for name, result in expected.items():
            with self.subTest(name=name):
                np.testing.assert_array_equal(RULES[name](grid), result)

    def test_expansions(self):
        grid = np.array([[1, 2]])
        np.testing.assert_array_equal(RULES["scale_2"](grid), [[1, 1, 2, 2]] * 2)
        np.testing.assert_array_equal(RULES["tile_2x2"](grid), [[1, 2, 1, 2]] * 2)
        np.testing.assert_array_equal(RULES["mirror_right"](grid), [[1, 2, 2, 1]])
        np.testing.assert_array_equal(
            RULES["mirror_up_left"](np.array([[1, 2], [3, 4]])),
            [[4, 3, 3, 4], [2, 1, 1, 2], [2, 1, 1, 2], [4, 3, 3, 4]],
        )

    def test_grid_limits(self):
        grid = np.arange(9).reshape(3, 3)
        np.testing.assert_array_equal(RULES["strip_border"](grid), [[4]])
        self.assertIsNone(RULES["strip_border"](grid[:2]))
        self.assertEqual(RULES["mirror_up"](np.zeros((15, 30), int)).shape, (30, 30))
        full = np.zeros((30, 30), int)
        full.flags.writeable = False
        for name, rule in RULES.items():
            with self.subTest(name=name):
                result = rule(full)
                if name.startswith(("mirror_", "tile_", "scale_")):
                    self.assertIsNone(result)
                else:
                    self.assertIsNotNone(result)
