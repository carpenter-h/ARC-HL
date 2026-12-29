import unittest

import numpy as np

from arc_heuristic.compose import candidates, replay, template
from arc_heuristic.solver import RULES


class ComposeTests(unittest.TestCase):
    def test_all_fixed_pairs_and_exact_outputs(self):
        x = np.array([[1, 2], [0, 3]])
        z = np.array([[4, 5, 6]])
        demos = [(g, np.kron(g[:, ::-1], np.ones((2, 2), int))) for g in (x, z)]
        found = candidates(demos)
        self.assertIn("flip_left_right>scale_2", found)
        for name, rule in found.items():
            self.assertNotIn(" ", name)
            self.assertIn(name.count(">"), (1, 2))
            for grid, target in demos:
                np.testing.assert_array_equal(rule(grid), target, err_msg=name)

        # Compare pruned search with a direct exhaustive reference.
        fixed = {k: v for k, v in RULES.items() if k != "identity"}
        expected = set()
        for first, f in fixed.items():
            after = [(f(g), y) for g, y in demos]
            for second, g in fixed.items():
                if all(a is not None and np.array_equal(g(a), y) for a, y in after):
                    expected.add(f"{first}>{second}")
        actual = {
            key for key in found
            if key.count(">") == 1 and key.split(">")[-1] in fixed
        }
        self.assertEqual(actual, expected)

    def test_triples_and_partial_operations(self):
        x = np.array([[0, 0, 0, 0], [0, 1, 2, 0], [0, 3, 4, 0]])
        y = np.array([[2, 4], [1, 3], [2, 4], [1, 3]])
        name = "crop_foreground>tile_1x2>rotate_90_ccw"
        demos = [(x, y)]
        rule = candidates(demos)[name]
        self.assertIsNone(rule(np.zeros_like(x)))
        np.testing.assert_array_equal(replay(name, demos)(x), y)
        self.assertIsNone(replay(name, [(x, x)]))

    def test_refit_recoloring_on_new_examples(self):
        x = np.array([[1, 2, 3], [0, 3, 1]])
        y = np.array([[3, 2, 8], [8, 3, 0]])
        name = "flip_left_right>color_map_1to8"
        self.assertIn(name, candidates([(x, y)]))
        self.assertEqual(template(name), "flip_left_right>color_map")
        new = np.where(y == 8, 4, y)
        for key in (name, template(name)):
            rule = replay(key, [(x, new)])
            np.testing.assert_array_equal(rule(np.array([[1, 5]])), [[5, 4]])
            self.assertIsNone(replay(key, [(x, y), (x, new)]))
        triple = "flip_left_right>scale_2>color_map_1to8"
        scaled = np.kron(y, np.ones((2, 2), int))
        self.assertIn(triple, candidates([(x, scaled)]))

    def test_templates(self):
        for concrete, abstract in (
            ("draw_neighbors4_bg0_ink2_from1", "draw_neighbors4"),
            ("panel_axis1_2_gap0_lut1234", "panel_lut"),
            ("obj_mono_size3_box", "obj_mono_size_box"),
            ("geo_shift_-2_3", "geo_shift"),
            ("scale_2", "scale_2"),
        ):
            self.assertEqual(template(concrete), abstract)
            self.assertEqual(template(abstract), abstract)
        self.assertIsNone(replay("unknown>transpose", [(np.array([[1]]), np.array([[1]]))]))
        self.assertEqual(candidates([]), {})
