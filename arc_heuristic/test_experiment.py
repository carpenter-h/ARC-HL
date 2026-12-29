import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from arc_heuristic.experiment import (
    Puzzle,
    Prediction,
    first_fit,
    latest,
    score,
    search,
)
from arc_heuristic.expand import candidates
from arc_heuristic.transfer import adapt, mine


class ExperimentTests(unittest.TestCase):
    def test_label_free_predictions_and_scoring_all_outputs(self):
        with TemporaryDirectory() as folder:
            data = dict(
                train=[dict(input=[[1, 2]], output=[[2, 1]])],
                test=[dict(input=[[3, 4]]), dict(input=[[5, 6]])],
            )
            path = Path(folder) / "anonymous.json"
            path.write_text(json.dumps(data))
            stages = search(Puzzle.read(path), 5)
            self.assertEqual(latest(stages, 5).outputs, [[[4, 3]], [[6, 5]]])
            data["test"][0]["output"] = [[4, 3]]
            data["test"][1]["output"] = [[5, 6]]
            path.write_text(json.dumps(data))
            self.assertEqual(search(Puzzle.read(path), 5), stages)
            row = score([path], [stages], 5)[0]
            self.assertEqual((row["solved"], row["exact_tests"]), (0, 1))

    def test_invalid_fit_and_abstention(self):
        g = np.array([[1, 2]])
        puzzle = Puzzle([(g, g)], [g.T])
        with self.assertRaises(ValueError):
            first_fit(3, {"wrong": np.fliplr}, puzzle)
        rules = {
            "abstain": lambda grid: grid if grid.shape == (1, 2) else None,
            "copy": lambda grid: grid,
        }
        self.assertEqual(first_fit(3, rules, puzzle).rule, "copy")

    def test_transfer_refits_on_a_new_puzzle(self):
        # Only the winning composition and the demo fit flag enter the bank.
        source = {3: Prediction(3, "flip_left_right>color_map_1to8", True, [])}
        other = {2: Prediction(2, "identity", False, [])}
        bank = mine([source, other])
        self.assertEqual(bank, Counter({"flip_left_right>color_map": 1}))
        x = np.array([[0, 2, 3], [3, 2, 0]])
        y = np.array([[3, 7, 0], [0, 7, 3]])
        name, fn = next(adapt([(x, y)], bank))
        self.assertIn("flip_left_right>color_map", name)
        np.testing.assert_array_equal(fn(np.array([[2, 4]])), [[4, 7]])

    def test_layout_inferred_across_examples(self):
        g = np.array([[1, 2], [3, 4]])
        fn = next(iter(candidates([(g, np.hstack((g, g.T)))]).values()))
        a = g + 2
        np.testing.assert_array_equal(fn(a), np.hstack((a, a.T)))
        self.assertIsNone(fn(a[:1]))

    def test_scale_depends_on_number_of_colors(self):
        a = np.array([[0, 1], [1, 2]])
        b = np.array([[1, 2], [3, 0]])
        rules = candidates(
            [(x, np.repeat(np.repeat(x, n, 0), n, 1)) for x, n in ((a, 2), (b, 3))]
        )
        self.assertIn("dynamic_colors_scale", rules)
        self.assertNotIn("dynamic_occupied_scale", rules)


if __name__ == "__main__":
    unittest.main()
