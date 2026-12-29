"""Check the artifact and replay both agents side by side on every public game."""

import ast
import csv
import logging
import sys
import unittest

import numpy as np

from . import agent, golf
from .benchmark import MANIFEST, evaluate
from .build_golf import ROOT, build


def paired(frame, actions):
    source = agent.play(frame.copy(), actions)
    compact = golf.play(frame.copy(), actions)
    response = None
    while True:

        def advance(policy, frame):
            try:
                return policy.send(frame)
            except StopIteration:
                return None

        expected = advance(source, response)
        actual = advance(compact, response)
        if expected != actual:
            raise AssertionError(f"source {expected}, golf {actual}")
        if actual is None:
            return
        response = yield actual


class AgentTest(unittest.TestCase):
    def test_build(self):
        self.assertEqual(build(), (ROOT / "golf.py").read_text())

    def test_standalone(self):
        allowed = sys.stdlib_module_names | {"numpy"}
        for node in ast.walk(ast.parse((ROOT / "golf.py").read_text())):
            if isinstance(node, ast.ImportFrom):
                self.assertFalse(node.level)
                self.assertIn(node.module.split(".")[0], allowed)
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertIn(alias.name.split(".")[0], allowed)

    def test_maze_sees_guard_direction(self):
        g = np.full((64, 64), 5)
        g[9:12, 9:24] = 0
        g[9:12, 12:15] = g[9:12, 18:21] = 2
        g[9:12, 9:12] = 9
        g[10, 11] = 4
        g[9:12, 21:24] = 14
        g[9:12, 15:18] = 8
        g[10, 17] = 15
        self.assertEqual(agent.maze(g), [4, 4])
        g[9:12, 15:18] = 0
        g[9:12, 21:24] = 8
        g[10, 21] = 15
        g[9:12, 27:30] = 14
        g[9:12, 24:27] = 2
        self.assertIsNone(agent.maze(g))

    def test_public(self):
        names = MANIFEST.read_text().split()
        self.assertEqual(len(set(names)), 25)
        logging.disable(logging.INFO)
        try:
            rows = evaluate(paired, list(reversed(names)))
        finally:
            logging.disable(logging.NOTSET)
        self.assertEqual(sum(r["levels"] for r in rows), 183)
        for row in rows:
            with self.subTest(game=row["game"]):
                self.assertEqual(row["solved"], row["levels"])
                self.assertEqual(row["score"], 100.0)
                for used, baseline in zip(
                    row["level_actions"], row["baselines"], strict=True
                ):
                    self.assertLessEqual(used, baseline)
        with (ROOT / "results.csv").open() as f:
            self.assertEqual(
                list(csv.DictReader(f)),
                [{k: str(v) for k, v in row.items()} for row in reversed(rows)],
            )
