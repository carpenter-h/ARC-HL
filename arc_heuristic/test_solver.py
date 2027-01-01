import ast
import csv
import inspect
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np

from arc_heuristic import dsl, solver
from arc_heuristic.run import blind_batch, evaluate, split_tasks
from arc_heuristic.verify import check_palette


class LanguageTest(unittest.TestCase):
    def test_language_limits_and_reuse(self):
        source = inspect.getsource(dsl)
        self.assertLessEqual(
            len((source + inspect.getsource(solver)).splitlines()), 1200
        )
        with Path(solver.__file__).with_name("results.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 300)
        self.assertEqual(len({r["task"] for r in rows}), 300)
        frequencies = Counter(
            op
            for r in rows
            if r["solved"] == "1" and r["demos"] == r["exact_demos"]
            for op in set(r["primitives"].split())
        )
        names = set()
        for node in ast.parse(source).body:
            if isinstance(node, ast.FunctionDef):
                names.add(node.name)
                self.assertLessEqual(node.end_lineno - node.lineno + 1, 30, node.name)
                self.assertGreaterEqual(frequencies[node.name], 3, node.name)
        self.assertEqual(names, set(frequencies))

    def test_frozen_split_and_export_boundary(self):
        root = Path(__file__).parents[1] / "ARC-AGI/data/training"
        if not root.is_dir():
            self.skipTest("ARC dataset unavailable")
        training, validation = split_tasks(root)
        self.assertEqual((len(training), len(validation)), (300, 100))
        self.assertTrue(set(training).isdisjoint(validation))
        with Path(solver.__file__).with_name("results.csv").open() as f:
            exported = {r["task"] for r in csv.DictReader(f)}
        self.assertTrue(exported == {p.stem for p in training})

    def test_diagonal_connectivity_and_global_grouping(self):
        g = np.eye(3, dtype=int)
        self.assertEqual([len(dsl.groups(g, k)) for k in (0, 4, 8)], [2, 5, 2])
        fg = g.astype(bool)
        np.testing.assert_array_equal(
            dsl.cover(dsl.select(dsl.groups(g, 4), fg), g.shape), fg
        )
        self.assertTrue(dsl.cover(dsl.select(dsl.groups(g, 8), fg), g.shape).all())

    def test_geometry_preserves_input(self):
        g = np.arange(6).reshape(2, 3)
        g.setflags(write=False)
        for k in range(8):
            np.testing.assert_array_equal(
                dsl.orient(dsl.orient(g, k), -k % 4 if k < 4 else k), g
            )
        np.testing.assert_array_equal(dsl.shift(g, -1, 1, 9), [[9, 3, 4], [9, 9, 9]])
        np.testing.assert_array_equal(dsl.shift(g, 0, -4, 9), np.full_like(g, 9))

    def test_correspond_clips_at_edges_and_requires_all_observations(self):
        grid = np.array([[3, 2, 9, 0, 3, 1, 0, 3, 2, 0, 3, 2]])
        grid.setflags(write=False)
        region = np.nonzero(grid == 9)
        self.assertFalse(dsl.correspond(grid, [region], 9, 1).any())
        parts = [np.nonzero(grid[:, :3])]
        hits = dsl.correspond(grid, parts, 9, 1)
        np.testing.assert_array_equal(np.flatnonzero(hits), [2, 9])
        self.assertFalse(np.shares_memory(grid, hits))

    def test_correspond_rotation_is_optional_on_rectangles(self):
        grid = np.array([[3, 2, 9, 0, 3], [0, 0, 0, 0, 2], [0, 0, 0, 0, 0]])
        region = [np.nonzero(grid[:1, :3])]
        direct = dsl.correspond(grid, region, 9, 1)
        rotated = dsl.correspond(grid, region, 9, 4)
        np.testing.assert_array_equal(np.flatnonzero(direct), [2])
        np.testing.assert_array_equal(np.flatnonzero(rotated), [2, 14])

    def test_displacement_field_clips_and_preserves_the_input(self):
        grid = np.array([[4, 7, 1, 7, 7], [7, 7, 7, 3, 7]])
        grid.setflags(write=False)
        sites = dsl.nearest(grid == 1, False)
        reflected = dsl.shift(grid, 2, 2, 7, sites)
        np.testing.assert_array_equal(reflected, [[7, 7, 1, 7, 4], [7] * 5])
        moved = dsl.shift(grid, 0, 1, 7, sites)
        np.testing.assert_array_equal(moved, [[7, 7, 1, 7, 7], [7, 7, 3, 7, 7]])
        self.assertFalse(np.shares_memory(grid, moved))

    def test_relative_shift_closes_only_separated_intervals(self):
        src = np.zeros((6, 9), bool)
        src[1:3, 1:3] = True
        ref = np.zeros_like(src)
        ref[2:4, 7] = True
        src.setflags(write=False)
        ref.setflags(write=False)
        moved = dsl.shift(src, 1, 1, False, ref)
        np.testing.assert_array_equal(moved, dsl.shift(src, 0, 4, False))
        np.testing.assert_array_equal(dsl.shift(moved, 1, 1, False, ref), moved)
        np.testing.assert_array_equal(
            dsl.shift(src, 1, 1, False, np.zeros_like(src)), src
        )
        np.testing.assert_array_equal(
            dsl.shift(src, 1, 1, False, True), dsl.shift(src, 2, 2, False)
        )

    def test_longer_match_reserves_observations_for_each_label(self):
        grid = np.array([[1, 9, 0, 1, 2, 9, 0, 1, 2, 0, 0, 1, 0]])
        before = grid.copy()
        short = (np.zeros(2, int), np.arange(2))
        long = (np.zeros(3, int), np.arange(3, 6))
        for parts in ([short, long], [long, short]):
            hits = dsl.correspond(grid, parts, 9, 1)
            np.testing.assert_array_equal(np.flatnonzero(hits), [1, 5, 9, 12])
            np.testing.assert_array_equal(grid, before)

    def test_scaled_match_suppresses_nested_unit_matches(self):
        grid = np.array(
            [[1, 4, 0, 1, 1, 0, 0, 0, 1, 0], [0, 0, 0, 1, 1, 0, 0, 0, 0, 0]]
        )
        grid.setflags(write=False)
        part = np.nonzero(grid[:, :2])
        mask = dsl.correspond(grid, [part], 4, 1, limit=3)
        expected = np.zeros_like(grid, bool)
        expected[:, 5:7] = True
        expected[0, [1, 9]] = True
        np.testing.assert_array_equal(mask, expected)

    def test_sight_skips_background_and_stops(self):
        g = np.full((5, 7), 8)
        g[2, 3], g[3, 4] = 0, 2
        ray = dsl.sight(g, 1, 1, 8)
        self.assertEqual((ray[0, 1], ray[2, 3], ray[0, -1]), (0, 2, 8))

    def test_sight_in_every_direction(self):
        source = np.random.default_rng(17).integers(0, 3, size=(5, 7))
        source.setflags(write=False)
        for dy, dx in solver.ORTHOGONAL + solver.DIAGONAL:
            result = dsl.sight(source, dy, dx, 2)
            for row, col in np.ndindex(source.shape):
                y, x = row + dy, col + dx
                expected = 2
                while 0 <= y < 5 and 0 <= x < 7:
                    if source[y, x] != 2:
                        expected = source[y, x]
                        break
                    y += dy
                    x += dx
                self.assertEqual(result[row, col], expected)

    def test_stencil_does_not_wrap(self):
        mask = np.zeros((3, 5), bool)
        mask[1, 0] = True
        mask.setflags(write=False)
        result = dsl.neighbors(mask, ((0, -2), (0, 2)))
        self.assertEqual(result.sum(), 1)
        self.assertEqual(result[1, 2], 1)

    def test_render_accepts_spatial_colors_and_respects_layer_order(self):
        colors = np.array([[2, 3, 5], [0, 4, 9]])
        colors.setflags(write=False)
        masks = [colors > 1, colors == 3]
        board = dsl.render(colors.shape, [colors, 7], masks, 6)
        np.testing.assert_array_equal(board, [[2, 7, 5], [6, 4, 9]])
        self.assertEqual(colors[0, 1], 3)

    def test_render_accepts_both_numeric_masks_and_sparse_coordinates(self):
        mask = np.array([[0, 1, 0], [0, 1, 0]])
        points = np.array([0, 1]), np.array([1, 2])
        board = dsl.render(mask.shape, [3, np.array([5, 6])], [mask, points], 7)
        np.testing.assert_array_equal(board, [[7, 5, 7], [7, 3, 6]])

    def test_constant_function_on_boolean_layers_keeps_grid_shape(self):
        support = np.eye(3, dtype=bool)
        x = solver.Expr((support, ~support), "support")
        fit = solver.induce([(x, True)], (np.zeros_like(support),))
        for g in fit.values:
            np.testing.assert_array_equal(g, np.zeros_like(support))

    def test_stencil_can_restrict_each_direction_independently(self):
        mask = np.ones((2, 4), bool)
        gates = np.zeros((2, 2, 4), bool)
        gates[0, 0] = True
        gates[1, :, 1] = True
        mask.setflags(write=False)
        gates.setflags(write=False)
        counts = dsl.neighbors(mask, ((0, 1), (0, -1)), gates)
        np.testing.assert_array_equal(counts, [[1, 2, 1, 0], [0, 1, 0, 0]])

    def test_grouping_can_intersect_two_partitions(self):
        labels = np.array([[1, 2, 1, 2], [2, 2, 1, 1]])
        rows = np.indices(labels.shape)[0]
        parts = dsl.groups(labels, 0, rows)
        self.assertEqual(
            [labels[p].tolist() for p in parts], [[1, 1], [2, 2], [2, 2], [1, 1]]
        )
        self.assertTrue(all(len(set(rows[p])) == 1 for p in parts))
        self.assertEqual(len(dsl.groups(labels, 4, rows)), 6)

    def test_intersected_groups_must_explain_every_demonstration(self):
        source = np.array([[1, 2, 1, 2], [3, 4, 0, 0]])
        target = np.array([[1, 2, 1, 2], [3, 4, 3, 4]])
        x = solver.Expr((source, source[:, ::-1]), "input")
        fg = solver.call(dsl.cmp, x, 0, "ne")

        def proposals(second):
            fields = solver.fields(x, 0, fg, [], (target, second))
            return {
                f.text
                for f, paint in fields
                if paint and {"groups", "rank", "extreme"} <= f.ops
            }

        self.assertTrue(proposals(target[:, ::-1]))
        self.assertFalse(proposals(source[:, ::-1]))

    def test_partitioned_pattern_uses_each_lines_own_colors(self):
        def sample(pattern, palettes, reference):
            out = np.zeros((len(palettes) * 2 + 1, len(pattern)), int)
            out[1::2] = np.array(palettes)[:, pattern]
            g = out.copy()
            g[:, 3:] = 0
            g[reference] = out[reference]
            return {"input": g, "output": out}

        train = [
            sample([0, 1, 0, 1, 1, 1, 0, 0], [[1, 2], [3, 4], [1, 5]], 3),
            sample([0, 0, 1, 0, 1, 1, 0, 1, 0], [[2, 1], [6, 3], [8, 7]], 5),
        ]
        q = sample(
            [0, 1, 1, 1, 0, 0, 1, 0, 1, 0, 0, 1], [[7, 8], [5, 6], [4, 9], [3, 1]], 1
        )
        result = check_palette(train, [q["input"]], np.roll(np.arange(10), 4))
        self.assertEqual(result.outputs, [q["output"].tolist()])
        self.assertTrue({"groups", "rank"} <= set(result.primitives))

    def test_conflicting_votes_leave_blanks(self):
        g = np.array([[1, 2, 0, 2, 3, 0]])
        labels = dsl.residue(g.shape, 1, 2)
        np.testing.assert_array_equal(dsl.consensus(g, labels, 0), [[1, 2, 0, 2, 3, 2]])

    def test_frequency_ties_and_empty_regions(self):
        grid = np.array([[5, 1, 6], [1, 5, 6], [2, 0, 7]])
        grid.setflags(write=False)
        mask = grid != 6
        result = dsl.rank(grid, 0, mask, 2, 2)
        np.testing.assert_array_equal(result, [[5, -1], [2, 7]])
        np.testing.assert_array_equal(dsl.rank(grid, 0, None, 1, 1), [[5]])

    def test_partition_ranks_ignore_masked_pixels_and_preserve_empty_groups(self):
        grid = np.array([[5, 2, 8, 4], [2, 9, 8, 3]])
        grid.setflags(write=False)
        parts = dsl.groups(np.array([[1, 1, 2, 3], [1, 1, 2, 3]]), 4)
        mask = (grid != 9) & (grid != 3) & (grid != 4)
        rare = dsl.rank(grid, -1, mask, parts=parts)
        common = dsl.rank(grid, 0, mask, parts=parts)
        np.testing.assert_array_equal(rare, [[5, 5, 8, 4], [5, 5, 8, 3]])
        np.testing.assert_array_equal(common, [[2, 2, 8, 4], [2, 2, 8, 3]])

    def test_relative_offsets_ignore_object_position(self):
        grid = np.zeros((8, 12), int)
        grid[1:3, 2:5] = [[3, 2, 4], [4, 2, 3]]
        grid[4:6, 8:11] = 6
        mask = grid != 0
        offsets = dsl.measure(dsl.groups(mask, 4), grid)["offset"]
        np.testing.assert_array_equal(offsets[1:3, 2:5], offsets[4:6, 8:11])
        self.assertEqual(len(set(offsets[mask])), 6)
        labels = dsl.choose(mask, offsets, grid.size)
        filled = dsl.consensus(grid, labels, 6)
        np.testing.assert_array_equal(filled[4:6, 8:11], grid[1:3, 2:5])
        np.testing.assert_array_equal(filled[~mask], grid[~mask])

    def test_reflection_transfers_when_an_obstruction_changes_the_bounds(self):
        def sample(size, center, ink, marker, side):
            y = np.zeros(size, int)
            r, c = center
            for k, width in enumerate([2, 3, 1, 3, 2, 1, 2]):
                y[r + k, c - width : c + width + 1] = ink
            y[r + 3, c - 1 : c + 2] = 0
            x = y.copy()
            j = c + 1 if side == 1 else c - 4
            x[r + 2 : r + 5, j : j + 4] = marker
            return {"input": x.tolist(), "output": y.tolist()}

        demos = [sample((12, 15), (2, 6), 1, 8, 1), sample((10, 14), (1, 7), 3, 2, -1)]
        q = sample((16, 19), (4, 12), 5, 9, 1)
        pred = solver.solve(demos, [q["input"]])
        self.assertEqual(pred.exact_demos, len(demos))
        self.assertEqual(pred.outputs, [q["output"]])
        self.assertIn("consensus", pred.primitives)

    def test_quarter_turn_votes_allow_a_half_cell_center(self):
        labels = np.full((10, 13), -1, int)
        block = labels[2:8, 1:7]
        block[0, 0] = block[5, 0] = block[5, 5] = 3
        block[1, 2] = block[2, 4] = block[4, 3] = 8
        labels.setflags(write=False)
        ids = dsl.residue(labels.shape, 128, 128, labels, (3,))[2:8, 1:7]
        np.testing.assert_array_equal(ids, np.rot90(ids))
        self.assertEqual(len(np.unique(ids)), 9)
        empty = np.full((4, 5), -1)
        self.assertEqual(
            np.unique(dsl.residue(empty.shape, 128, 128, empty, (3,))).size, 20
        )

    def test_quarter_turn_transfer_to_a_shifted_center_and_new_color(self):
        def sample(shape, center, ink, fill=None):
            x = np.zeros(shape, int)
            y = x.copy()
            for a, b in ((0, 2), (1, 3), (2, 2), (1, 1)):
                for turn in range(4):
                    r, c = center[0] + a, center[1] + b
                    if turn:
                        x[r, c] = ink
                    y[r, c] = ink if turn or fill is None else fill
                    a, b = b, -a
            return {"input": x.tolist(), "output": y.tolist()}

        for fill in (None, 6):
            demos = [
                sample((11, 11), (4, 5), 3, fill),
                sample((12, 10), (6, 6), 2, fill),
            ]
            q = sample((13, 17), (8, 4), 8, fill)
            result = solver.solve(demos, [q["input"]])
            self.assertEqual(result.exact_demos, len(demos))
            self.assertEqual(result.outputs, [q["output"]])
            self.assertIn("residue", result.primitives)

    def test_reflection_labels_about_half_cell_centers(self):
        mask = np.zeros((7, 9), bool)
        mask[2:4, 4:6] = True
        both = dsl.residue(mask.shape, 60, 60, mask, (0, 1))
        vertical = dsl.residue(mask.shape, 60, 60, mask, (0,))
        self.assertEqual(both[1, 2], both[4, 7])
        self.assertEqual(vertical[1, 2], vertical[4, 2])
        self.assertNotEqual(vertical[1, 2], vertical[4, 7])
        self.assertNotEqual(both[1, 2], both[3, 7])

    def test_diagonal_folding_uses_the_anchor_center(self):
        mask = np.zeros((10, 12), bool)
        mask[4, 6] = True
        axes = dsl.residue(mask.shape, 60, 60, mask, (0, 1))
        full = dsl.residue(mask.shape, 60, 60, mask, (0, 1, 2))
        self.assertNotEqual(axes[3, 3], axes[7, 7])
        self.assertEqual(full[3, 3], full[7, 7])
        self.assertNotEqual(full[3, 3], full[7, 8])

    def test_unique_nearest_sites_and_periodic_distance(self):
        mask = np.array([[True, False, False, False, True], [False] * 5])
        row, col, dist = dsl.nearest(mask, False, True, 3)
        np.testing.assert_array_equal(row[1], [0, 0, 1, 0, 0])
        np.testing.assert_array_equal(col[1], [0, 0, 2, 4, 4])
        np.testing.assert_array_equal(dist[1], [1, 2, 0, 2, 1])
        np.testing.assert_array_equal(
            dsl.nearest(mask, True, True, 2)[2][1], [1, 1, 0, 1, 1]
        )
        blank = dsl.nearest(np.zeros_like(mask), True, True, 2)
        np.testing.assert_array_equal(blank[2], np.full(mask.shape, -1))

    def test_nearest_relative_coordinates_preserve_direction(self):
        grid = np.zeros((5, 13), int)
        grid[2, [2, 10]] = 7
        grid[1, 3] = 2
        sites = dsl.nearest(grid == 7, False)
        ids = dsl.residue(grid.shape, 60, 60, origin=sites)
        self.assertEqual(ids[1, 3], ids[1, 11])
        self.assertNotEqual(ids[1, 3], ids[3, 9])
        expected = grid.copy()
        expected[1, 11] = 2
        np.testing.assert_array_equal(dsl.consensus(grid, ids, 0), expected)

    def test_central_symmetry_distinguishes_tied_shapes(self):
        grid = np.array([[1, 1, 0, 4, 4], [0, 0, 0, 4, 0], [1, 1, 0, 0, 4]])
        attrs = dsl.measure(dsl.groups(grid, 0), grid)
        for k in ("area", "box", "density"):
            self.assertEqual(attrs[k][0, 0], attrs[k][0, 3])
        self.assertTrue(attrs["symmetric"][0, 0])
        self.assertFalse(attrs["symmetric"][0, 3])

    def test_reflections_use_each_objects_own_bounds(self):
        grid = np.array([[0, 6, 0, 7, 0], [6, 6, 6, 7, 7], [0, 0, 0, 7, 0]])
        attrs = dsl.measure(dsl.groups(grid, 4), grid)
        self.assertTrue(attrs["bilateral"][grid == 6].all())
        self.assertFalse(attrs["horizontal"][grid == 6].any())
        self.assertTrue(attrs["horizontal"][grid == 7].all())
        self.assertFalse(attrs["bilateral"][grid == 7].any())

    def test_first_copy_carries_the_count_for_its_shape(self):
        grid = np.array([[4, 0, 6, 0, 9], [4, 0, 6, 0, 0]])
        parts = dsl.select(dsl.groups(grid, 4), grid != 0)
        attrs = dsl.measure(parts, grid)
        counts = attrs["representative"]
        np.testing.assert_array_equal(counts[grid != 0], [2, 0, 1, 2, 0])
        np.testing.assert_array_equal(dsl.extreme(counts, grid != 0, True), grid == 4)
        np.testing.assert_array_equal(attrs["multiplicity"][grid == 6], [2, 2])

    def test_diagonal_classes_on_rectangular_grids(self):
        g = np.zeros((5, 8), dtype=int)
        g[1, 3] = 7
        rows, cols = np.indices(g.shape)
        for slope in (-1, 1):
            groups = dsl.residue(g.shape, 60, 1, shear=slope)
            filled = dsl.consensus(g, groups, 0)
            same_diagonal = rows + slope * cols == 1 + slope * 3
            np.testing.assert_array_equal(filled, np.where(same_diagonal, 7, 0))

    def test_component_ids_distinguish_reflections_and_ignore_location(self):
        grid = np.array([[2, 0, 5, 0, 8, 8], [2, 2, 5, 5, 0, 8]])
        parts = dsl.groups(grid, 4)
        ids = dsl.measure(parts, grid)["id"]
        self.assertEqual(ids[0, 0], ids[0, 2])
        self.assertNotEqual(ids[0, 0], ids[0, 4])
        for p in parts:
            self.assertEqual(len(np.unique(ids[p])), 1)

    def test_translation_equivalence_ignores_color(self):
        g = np.array(
            [[3, 3, 0, 4, 4], [3, 0, 0, 4, 0], [0, 6, 6, 0, 0], [0, 0, 6, 0, 0]]
        )
        copies = dsl.measure(dsl.groups(g, 4), g)["multiplicity"]
        self.assertTrue((copies[(g == 3) | (g == 4)] == 2).all())
        self.assertTrue((copies[g == 6] == 1).all())

    def test_object_relations_and_ties(self):
        g = np.array([[2, 2, 0, 3], [0, 0, 3, 3]])
        parts = dsl.groups(g, 4)
        weights = dsl.count(g != 0, parts)
        np.testing.assert_array_equal(dsl.extreme(weights, g != 0, True), g == 3)
        np.testing.assert_array_equal(
            dsl.ordinal(weights, g != 0, True)[0], [[2, 2, 0, 1], [0, 0, 1, 1]]
        )

    def test_ranking_with_ties_and_exclusions(self):
        g = np.array([[1, 4, 4, 2], [3, 6, 3, 1]])
        eligible = np.array([[True, True, True, True], [True, False, True, True]])
        ranks, order = dsl.ordinal(g, eligible, True, axis=1)
        np.testing.assert_array_equal(ranks, [[3, 1, 1, 2], [1, 0, 1, 2]])
        np.testing.assert_array_equal(order, [[1, 2, 3, 0], [0, 2, 3, 1]])
        empty, stable = dsl.ordinal(g, False, False, axis=0)
        self.assertFalse(empty.any())
        np.testing.assert_array_equal(stable, [[0] * 4, [1] * 4])

    def test_metric_and_neighbor_agreement(self):
        for seed in range(10):
            mask = np.random.default_rng(seed).random((5, 6)) < 0.25
            for diagonal in (False, True):
                rows, cols, dist = dsl.nearest(mask, diagonal)
                if mask.any():
                    self.assertTrue(mask[rows, cols].all())
                adjacent = dsl.neighbors(mask, solver.STENCILS[diagonal]) > 0
                np.testing.assert_array_equal(dist == 1, adjacent & ~mask)


class SearchTest(unittest.TestCase):
    def test_shape_matching_transfers_to_unseen_shapes_and_colors(self):
        def sample(height, shapes, colors, move):
            grid = np.zeros((height, 8 * len(shapes)), int)
            for k, (cells, color) in enumerate(zip(shapes, colors, strict=True)):
                i, j = np.array(cells).T
                x = 8 * k
                grid[1:7, x + 1 : x + 7] = 9
                grid[2 + i, x + 2 + j] = 0
                grid[height - 5 + i, x + j + 1] = color
                grid[8, x + 3] = grid[9, x + 4] = 8
            output = grid.copy()
            for k, (cells, color) in enumerate(zip(shapes, colors, strict=True)):
                i, j = np.array(cells).T
                if move:
                    output[grid == color] = 0
                output[2 + i, 8 * k + 2 + j] = color
            return {"input": grid, "output": output}

        a = [(0, 0), (1, 0), (1, 1)]
        b = [(0, 0), (0, 1), (1, 1)]
        c = [(0, 0), (0, 1), (0, 2)]
        d = [(0, 0), (1, 0), (2, 0)]
        query_shapes = [
            [(0, 0), (0, 1), (0, 2), (1, 1)],
            [(0, 0), (1, 0), (2, 0), (2, 1)],
            [(0, 0), (0, 1), (1, 1), (1, 2)],
        ]
        for move in (False, True):
            with self.subTest(move=move):
                examples = [
                    sample(16, [a, b], [2, 6], move),
                    sample(17, [d, a, c], [1, 4, 2], move),
                    sample(19, [b, d], [3, 7], move),
                ]
                query = sample(20, query_shapes, [4, 5, 1], move)
                fit = solver.solve(examples, [query["input"]])
                self.assertEqual(fit.exact_demos, len(examples))
                np.testing.assert_array_equal(fit.outputs[0], query["output"])
                self.assertTrue(
                    {"consensus", "measure", "groups"} <= set(fit.primitives)
                )

    def test_column_groups_transfer_across_different_band_heights(self):
        def sample(width, bands, transpose):
            clean = np.repeat([c for c, h, j in bands], [h for c, h, j in bands])
            grid = np.tile(clean[:, None], (1, width))
            out = grid.copy()
            top = 0
            for color, height, col in bands:
                grid[top + height // 2, col] = 7
                out[top : top + height, col] = 7
                top += height
            return (grid.T, out.T) if transpose else (grid, out)

        pairs = [
            sample(8, [(3, 4, 4), (2, 6, 2), (1, 3, 1)], False),
            sample(11, [(4, 6, 3), (6, 4, 6)], True),
            sample(9, [(5, 3, 1), (2, 7, 5), (8, 4, 4)], False),
            sample(13, [(9, 5, 8), (4, 5, 0), (3, 3, 5), (1, 4, 4)], True),
        ]
        xs, ys = zip(*pairs)
        pool = solver.Candidates(ys[:3])
        solver.refine(pool, solver.Expr(xs, "input"), True)
        self.assertTrue(pool.exact)
        self.assertTrue(solver.exact(pool.best, ys))
        self.assertTrue({"groups", "rank", "orient"} <= pool.best.ops)

    def test_rare_color_alignment_requires_a_distinct_third_role(self):
        binary = np.array([[0, 0, 5]])
        varied = np.array([[0, 2, 2, 0, 7, 0]])
        for grids in ((binary, varied), (varied, binary)):
            x = solver.Expr(grids, "input")
            ordinary = [g.text for g in solver.backgrounds(x, 1)]
            self.assertEqual([g.text for g in solver.backgrounds(x, 1, -1)], ordinary)
            second = list(solver.backgrounds(x, 1, 1))[-1]
            self.assertEqual(
                [a.flat[0] for a in second.values],
                [5 if g is binary else 2 for g in grids],
            )

    def test_per_cell_displacement_transfers_to_new_reference_points(self):
        def sample(shape, groups):
            g = np.zeros(shape, int)
            y = g.copy()
            for i, j, cells in groups:
                g[i, j] = y[i, j] = 8
                for a, b, color in cells:
                    g[i + a, j + b] = y[i - a, j - b] = color
            return {"input": g, "output": y}

        demos = [
            sample((9, 15), [(3, 3, [(1, 2, 4), (-1, 1, 1)]), (5, 11, [(2, 1, 3)])]),
            sample((12, 9), [(5, 4, [(-3, -2, 2), (1, -3, 7), (2, 0, 1)])]),
            sample((15, 14), [(4, 5, [(-1, 3, 3)]), (11, 10, [(1, -2, 6), (3, 0, 1)])]),
        ]
        query = sample(
            (22, 24),
            [
                (8, 5, [(4, -1, 5), (-2, 0, 7)]),
                (15, 17, [(-1, -5, 9), (3, 4, 2)]),
                (3, 19, [(1, 3, 4)]),
            ],
        )
        result = solver.solve(demos, [query["input"]])
        self.assertEqual(result.exact_demos, len(demos))
        np.testing.assert_array_equal(result.outputs[0], query["output"])
        self.assertTrue({"shift", "nearest"} <= set(result.primitives))

    def test_alignment_moves_rare_colors_on_either_axis(self):
        def sample(colors, width, marker, spots, transpose):
            grid = np.repeat(np.array(colors)[:, None], width, axis=1)
            for row, col in spots:
                grid[row, col] = marker
            output = grid.copy()
            for col in output.T:
                keep = col[col != marker]
                col[: len(keep)] = keep
                col[len(keep) :] = marker
            return (grid.T, output.T) if transpose else (grid, output)

        pairs = [
            sample([1, 2, 3, 2, 3], 7, 4, [(1, 2), (2, 4)], False),
            sample([4, 3, 1, 4, 1, 3], 8, 5, [(2, 4), (3, 1), (0, 0)], True),
            sample([8, 2, 5, 2, 5], 6, 1, [(0, 3), (2, 3), (1, 5)], True),
            sample(
                [7, 9, 0, 8, 9, 7, 0], 12, 3, [(0, 0), (2, 0), (3, 8), (4, 11)], False
            ),
        ]
        inputs, outputs = zip(*pairs)
        pool = solver.Candidates(outputs[:3])
        solver.refine(pool, solver.Expr(inputs, "input"), True)
        self.assertTrue(pool.exact)
        self.assertTrue(solver.exact(pool.best, outputs))
        self.assertTrue({"orient", "ordinal", "rank"} <= pool.best.ops)

    def test_axis_inference_restores_query_orientations(self):
        def sample(colors, width, transpose):
            clean = np.repeat(np.array(colors)[:, None], width, axis=1)
            noisy = clean.copy()
            noisy[1, 1] = noisy[-1, -2] = 8
            return (noisy.T, clean.T) if transpose else (noisy, clean)

        examples = [
            sample([1, 2, 3], 5, False),
            sample([3, 1, 2, 1], 6, True),
            sample([4, 6, 5, 6], 7, True),
            sample([9, 7, 0], 8, False),
        ]
        inputs, outputs = zip(*examples)
        pool = solver.Candidates(outputs[:2])
        solver.refine(pool, solver.Expr(inputs, "input"), True)
        self.assertTrue(pool.exact)
        self.assertTrue(solver.exact(pool.best, outputs))
        self.assertTrue({"orient", "groups", "rank"} <= pool.best.ops)

    def test_object_color_inference_transfers_to_new_widths_and_colors(self):
        def sample(widths, colors, offsets):
            shape = max(offsets) + 5, sum(widths) + len(widths) + 1
            source = np.zeros(shape, int)
            target = source.copy()
            left = 1
            for i, (width, color, top) in enumerate(zip(widths, colors, offsets)):
                col = left + i % width
                source[0, col] = target[0, col] = color
                source[top : top + 3, left : left + width] = 5
                target[top : top + 3, left : left + width] = color
                left += width + 1
            return {"input": source, "output": target}

        demos = [
            sample([3, 4, 3], [1, 2, 3], [4, 3, 2]),
            sample([5, 3], [4, 8], [2, 4]),
            sample([4, 3, 6], [1, 8, 9], [5, 3, 2]),
        ]
        query = sample([3, 5, 3, 5], [6, 8, 9, 7], [5, 2, 4, 3])
        result = check_palette(demos, [query["input"]], np.roll(np.arange(10), 4))
        self.assertEqual(result.outputs, [query["output"].tolist()])
        self.assertTrue({"groups", "rank", "sight"} <= set(result.primitives))

    def test_boolean_comparison_evaluates_both_operands(self):
        left = np.array([[True, False], [True, False]])
        right = left.T.copy()
        a = solver.Expr((left, ~left), "a")
        b = solver.Expr((right, right), "b")
        program = solver.induce([(a, True), (b, True)], (left == right,))
        np.testing.assert_array_equal(program.values[0], left == right)
        np.testing.assert_array_equal(program.values[1], ~left == right)

    def test_position_within_a_line_transfers_to_more_lines(self):
        def sample(indices, ink):
            grid = np.full((len(indices), 4), 6)
            grid[np.arange(len(indices)), indices] = ink
            colors = np.take([0, 2, 8, 9], indices)
            return {"input": grid, "output": np.repeat(colors[:, None], 4, axis=1)}

        train = [
            sample([0, 3, 1, 2, 2, 1], 5),
            sample([2, 0, 3, 1, 1, 0, 3], 3),
            sample([1, 2, 1, 3, 2, 0, 0], 7),
        ]
        query = sample([3, 1, 3, 0, 2, 0, 1, 2, 3], 4)
        pred = check_palette(train, [query["input"]], np.arange(10)[::-1])
        self.assertEqual(pred.exact_demos, len(train))
        np.testing.assert_array_equal(pred.outputs[0], query["output"])

    def test_axis_comparison_transfers_to_rectangular_queries(self):
        def sample(height, width, color):
            grid = np.full((height, width), color)
            output = grid.copy()
            np.fill_diagonal(output[:, ::-1], 8)
            return {"input": grid, "output": output}

        demos = [sample(3, 5, 1), sample(6, 4, 2), sample(7, 7, 3)]
        query = sample(8, 10, 4)
        fit = check_palette(demos, [query["input"]], np.roll(np.arange(10), 4))
        self.assertEqual(fit.outputs, [query["output"].tolist()])
        self.assertTrue({"residue", "orient", "cmp"} <= set(fit.primitives))

    def test_nearest_copy_rejects_ties_at_new_separations(self):
        def sample(h, w, points):
            g = np.zeros((h, w), int)
            out = g.copy()
            for color, point in points.items():
                g[point] = color
            for y, x in np.ndindex(g.shape):
                order = sorted(
                    (abs(i - y) + abs(j - x), c) for c, (i, j) in points.items()
                )
                if order[0][0] != order[1][0]:
                    out[y, x] = order[0][1]
            return {"input": g, "output": out}

        train = [
            sample(7, 9, {3: (0, 2), 6: (4, 6)}),
            sample(9, 8, {1: (7, 0), 2: (1, 6), 4: (3, 2)}),
        ]
        q = sample(11, 12, {9: (1, 4), 3: (8, 3), 5: (6, 9), 1: (0, 10)})
        pred = check_palette(train, [q["input"]], np.roll(np.arange(10), 2))
        self.assertEqual(pred.outputs, [q["output"].tolist()])
        self.assertIn("nearest", pred.primitives)

    def test_period_from_support_extent_transfers_to_rectangular_grid(self):
        def sample(h, w, center, step, c):
            grid = np.zeros((h, w), int)
            row, col = center
            grid[row - step, col] = grid[row + step, col] = grid[
                row, col - step
            ] = grid[row, col + step] = c
            y, x = np.indices(grid.shape)
            distance = np.maximum(abs(y - row), abs(x - col))
            return {"input": grid, "output": np.where(distance % step == 0, c, 0)}

        demos = [
            sample(11, 14, (5, 4), 2, 4),
            sample(16, 13, (8, 8), 3, 7),
            sample(15, 17, (6, 10), 4, 1),
        ]
        q = sample(20, 24, (9, 16), 5, 9)
        pred = check_palette(demos, [q["input"]], np.roll(np.arange(10), 3))
        self.assertEqual(pred.outputs, [q["output"].tolist()])
        self.assertIn("residue", pred.primitives)

    def test_distance_features_distinguish_color_contact_from_foreground_range(self):
        grid = np.zeros((6, 9), int)
        grid[1, 2] = 3
        grid[4, 6] = 4
        x = solver.Expr((grid,), "input")
        bg = solver.Expr((0,), "background")
        fg = solver.call(dsl.cmp, x, bg, "ne")
        features = solver.fields(x, bg, fg, [])
        fields = [
            g.values[0] for g, paint in features if "nearest" in g.ops and not paint
        ]
        for diagonal in (False, True):
            distance = dsl.nearest(grid != 0, diagonal)[2]
            self.assertTrue(any(np.array_equal(a, distance) for a in fields))
            for color in (3, 4):
                by_color = dsl.nearest(grid == color, diagonal)[2]
                self.assertTrue(any(np.array_equal(a, by_color == 1) for a in fields))
                self.assertFalse(any(np.array_equal(a, by_color) for a in fields))

    def test_crossings_transfer_when_distances_change(self):
        def sample(height, width, row, col):
            grid = np.zeros((height, width), int)
            grid[:2, col] = 3
            grid[row, :2] = 6
            target = grid.copy()
            target[row, :] = 6
            target[:, col] = 3
            target[row, col] = 7
            return {"input": grid, "output": target}

        demos = [sample(7, 7, 4, 4), sample(8, 8, 3, 5), sample(9, 9, 5, 3)]
        queries = [sample(13, 11, 9, 7), sample(8, 14, 2, 12)]
        fit = check_palette(
            demos, [q["input"] for q in queries], np.roll(np.arange(10), 3)
        )
        self.assertEqual(fit.outputs, [q["output"].tolist() for q in queries])

    def test_visibility_predicates_preserve_intermediate_points(self):
        def sample(shape, points):
            grid = np.zeros(shape, int)
            for p in points:
                grid[p] = 4
            out = grid.copy()
            for source, target in ((grid, out), (grid.T, out.T)):
                for row, fill in zip(source, target):
                    ids = np.flatnonzero(row)
                    if len(ids) > 1:
                        fill[ids[0] : ids[-1]] = 7
            out[grid != 0] = grid[grid != 0]
            return {"input": grid, "output": out}

        demos = [
            sample((8, 9), [(1, 2), (1, 6), (6, 2), (2, 3), (5, 3)]),
            sample((6, 7), [(1, 1), (1, 5), (3, 2), (5, 5), (4, 2), (5, 1)]),
            sample((9, 10), [(0, 0), (0, 4), (0, 9), (1, 5), (6, 9), (7, 5)]),
        ]
        query = sample(
            (10, 13), [(1, 1), (1, 5), (1, 9), (5, 1), (5, 5), (8, 5), (3, 8)]
        )
        pred = check_palette(demos, [query["input"]], np.arange(10)[::-1])
        self.assertEqual(pred.outputs, [query["output"].tolist()])
        self.assertIn("sight", pred.primitives)

    def test_directional_copy_transfers_to_an_unseen_rotation_and_palette(self):
        def sample(h, w, k, block, ink):
            g = np.full((h, w), 6)
            g[3:6, 3 : w - 4] = block
            g[4, w - 2] = g[1, 1] = g[-1, 4] = ink
            y = g.copy()
            y[4, w - 4 : w - 2] = y[6:-1, 4] = ink
            return {"input": np.rot90(g, k), "output": np.rot90(y, k)}

        demos = [
            sample(11, 12, 0, 1, 2),
            sample(14, 13, 1, 4, 7),
            sample(12, 12, 2, 5, 0),
        ]
        query = sample(13, 15, 3, 8, 9)
        fit = check_palette(demos, [query["input"]], np.roll(np.arange(10), 2))
        self.assertEqual(fit.exact_demos, len(demos))
        self.assertEqual(fit.outputs, [query["output"].tolist()])
        self.assertTrue({"sight", "render"} <= set(fit.primitives))

    def test_region_counts_transfer_to_unevenly_spaced_bands(self):
        def sample(colors, heights, widths):
            output = np.array(colors)
            rows = sum(heights) + len(heights) - 1
            cols = sum(widths) + len(widths) - 1
            grid = np.zeros((rows, cols), int)
            row = 0
            for i, h in enumerate(heights):
                col = 0
                for j, w in enumerate(widths):
                    grid[row : row + h, col : col + w] = output[i, j]
                    grid[row, col] = 0
                    col += w + 1
                row += h + 1
            return {"input": grid, "output": output}

        demos = [
            sample([[2, 3], [5, 6]], [5, 2], [2, 5]),
            sample([[4, 1, 9], [1, 8, 7]], [2, 4], [4, 2, 3]),
            sample([[1, 4], [3, 8], [2, 1]], [3, 2, 3], [4, 5]),
        ]
        query = sample([[8, 1, 6], [2, 1, 9], [3, 4, 5]], [2, 3, 5], [6, 2, 2])
        pred = check_palette(demos, [query["input"]], np.roll(np.arange(10), 1))
        self.assertEqual(pred.outputs, [query["output"].tolist()])
        self.assertTrue({"rank", "count"} <= set(pred.primitives))

    def test_compactness_prefers_reusing_operators_on_equal_size_fits(self):
        local = solver.Expr((), "local", ops=frozenset({"shift", "cmp"}), cost=5)
        mixed = solver.Expr((), "mixed", ops=local.ops | {"rank"}, cost=5)
        self.assertIs(solver.shorter(mixed, local), local)
        self.assertIs(solver.shorter(local, mixed), local)

    def test_nearest_row_precedes_column_in_a_wider_query(self):
        def sample(size, points):
            x = np.zeros(size, int)
            for r, c, k in points:
                x[r, c] = k
            y = np.empty_like(x)
            for i, j in np.ndindex(size):
                _, _, y[i, j] = min(
                    points, key=lambda p: (abs(p[0] - i), abs(p[1] - j), p)
                )
            return {"input": x.tolist(), "output": y.tolist()}

        demos = [
            sample((6, 8), [(0, 1, 1), (1, 5, 2), (5, 0, 3)]),
            sample((7, 8), [(1, 2, 8), (1, 6, 2), (3, 7, 5), (5, 1, 6)]),
        ]
        q = sample((9, 15), [(0, 14, 7), (1, 3, 2), (2, 11, 6), (7, 1, 1), (7, 13, 9)])
        result = solver.solve(demos, [q["input"]])
        self.assertEqual(result.exact_demos, len(demos))
        self.assertEqual(result.outputs, [q["output"]])

    def test_edge_positions_transfer_from_constant_size_examples(self):
        def sample(h, w, ink):
            x = np.zeros((h, w), int)
            x[2, 2] = ink
            y = x.copy()
            y[-1, :] = 7
            y[:, -1] = 7
            return {"input": x.tolist(), "output": y.tolist()}

        demos = [sample(6, 7, 1), sample(6, 7, 3), sample(6, 7, 4)]
        q = sample(9, 11, 8)
        result = solver.solve(demos, [q["input"]])
        self.assertEqual(result.exact_demos, len(demos))
        self.assertEqual(result.outputs, [q["output"]])

    def test_directional_neighbors_transfer_to_larger_regions(self):
        def sample(size, origin, shape, dirs, ink):
            x = np.zeros(size, int)
            r, c = origin
            h, w = shape
            x[r : r + h, c : c + w] = ink
            y = x.copy()
            for i, j in dirs:
                row, col = r + (-1 if i < 0 else h), c + (-1 if j < 0 else w)
                x[row, col] = ink
                while 0 <= row < size[0] and 0 <= col < size[1]:
                    y[row, col] = ink
                    row += i
                    col += j
            return {"input": x.tolist(), "output": y.tolist()}

        demos = [
            sample((10, 11), (2, 3), (2, 3), [(1, 1)], 4),
            sample((12, 11), (5, 3), (3, 2), [(-1, 1), (1, 1)], 2),
            sample((10, 13), (4, 6), (3, 3), [(-1, -1), (1, 1), (1, -1)], 3),
        ]
        q = sample((13, 17), (5, 7), (4, 4), [(-1, 1), (1, -1)], 9)
        result = solver.solve(demos, [q["input"]])
        self.assertEqual(result.exact_demos, len(demos))
        self.assertEqual(result.outputs, [q["output"]])

    def test_region_histograms_transfer_to_larger_cells(self):
        def sample(side, counts, ink):
            counts = np.array(counts)
            h, w = counts.shape
            x = np.full((h * (side + 1) - 1, w * (side + 1) - 1), 7)
            for (i, j), n in np.ndenumerate(counts):
                r, c = i * (side + 1), j * (side + 1)
                block = x[r : r + side, c : c + side]
                block[:] = 0
                block[0, :n] = ink
            y = np.where(counts == 2, 6, 0)
            return {"input": x.tolist(), "output": y.tolist()}

        demos = [
            sample(3, [[2, 1, 2], [3, 0, 1]], 4),
            sample(4, [[0, 3, 1], [1, 2, 2]], 2),
            sample(4, [[2, 3, 1], [2, 0, 2]], 3),
        ]
        q = sample(5, [[1, 2, 3], [2, 2, 0]], 9)
        result = solver.solve(demos, [q["input"]])
        self.assertEqual(result.exact_demos, len(demos))
        self.assertEqual(result.outputs, [q["output"]])

    def test_turn_counts_transfer_to_longer_paths(self):
        def sample(size, ink, turns):
            g = np.zeros((size + 2, len(turns) * (size + 2)), int)
            y = g.copy()
            for i, n in enumerate(turns):
                start = i * (size + 2) + 1
                region = g[1:-1, start : start + size]
                region[0, :] = ink
                if n:
                    region[:, -1] = ink
                if n >= 2:
                    region[-1, :] = ink
                if n >= 3:
                    region[2:, 0] = ink
                y[1:-1, start : start + size] = (region != 0) * (n + 1)
            return {"input": g, "output": y}

        demos = [
            sample(4, 8, [1, 2, 0, 3]),
            sample(5, 5, [0, 3, 2, 1]),
            sample(5, 6, [3, 2, 1, 0]),
        ]
        q = sample(7, 9, [2, 3, 1])
        pred = check_palette(demos, [q["input"]], np.arange(10)[::-1])
        self.assertEqual(pred.outputs, [q["output"].tolist()])

    def test_rarest_symbol_count_keeps_tied_regions(self):
        def sample(width, ink, counts):
            g = np.zeros((5, len(counts) * (width + 1) - 1), int)
            y = g.copy()
            for i, count in enumerate(counts):
                col = i * (width + 1)
                g[0:count, col + 1] = ink
                if count == max(counts):
                    y[:, col : col + width] = ink
                if i:
                    y[:, col - 1] = g[:, col - 1] = 5
            return {"input": g, "output": y}

        demos = [
            sample(3, 2, [1, 2, 0]),
            sample(4, 6, [2, 1, 2]),
            sample(5, 7, [0, 1, 3]),
        ]
        q = sample(6, 9, [3, 2, 4, 4])
        pred = check_palette(demos, [q["input"]], np.roll(np.arange(10), 4))
        self.assertEqual(pred.outputs, [q["output"].tolist()])

    def test_boundary_features_transfer_across_object_sizes(self):
        def sample(height, width, color, gap_height, flip=False):
            grid = np.zeros((max(height, gap_height) + 4, 2 * width + 5), int)
            for start, h in ((1, gap_height), (width + 3, height)):
                box = grid[2 : h + 2, start : start + width]
                box[[0, -1], :] = color
                box[:, [0, -1]] = color
            grid[2, 2] = 0
            out = grid.copy()
            closed = out[:, width + 3 :]
            closed[closed != 0] = 9
            if flip:
                grid, out = np.fliplr(grid), np.fliplr(out)
            return {"input": grid, "output": out}

        demos = [sample(4, 4, 1, 3), sample(5, 6, 2, 7, True), sample(6, 5, 7, 5)]
        query = sample(7, 7, 3, 9, True)
        pred = check_palette(demos, [query["input"]], np.arange(10)[::-1])
        self.assertEqual(pred.outputs, [query["output"].tolist()])
        self.assertTrue({"neighbors", "count"} <= set(pred.primitives))

    def test_withheld_prediction_must_match_and_keep_query_order(self):
        inputs = tuple(np.array([[i]]) for i in (1, 2, 3, 4, 5))
        targets = tuple(v + 1 for v in inputs[:3])
        withheld = []

        def fit(source, labels):
            values = tuple(v + 1 for v in source.values)
            if len(labels) == 3:
                return solver.Expr(values, "original", cost=20)
            self.assertEqual(len(labels), 2)
            for value, label in zip(source.values, labels):
                np.testing.assert_array_equal(value + 1, label)
            key = source.values[2].item()
            withheld.append(key)
            if key == 2:
                return solver.Expr(values, "shorter", cost=10)
            return solver.Expr(
                values[:2] + (np.array([[9]]),) + values[3:], "bad", cost=1
            )

        with (
            patch.object(solver, "search", side_effect=fit),
            patch.object(solver, "augmented", return_value=None),
        ):
            result = solver.synthesize(solver.Expr(inputs, "input"), targets)
        self.assertEqual(withheld, [1, 2, 3])
        self.assertEqual(result.text, "shorter")
        self.assertEqual([g.item() for g in result.values], [2, 3, 4, 5, 6])

    def test_reflected_diagonal_period_transfers_to_an_unseen_width(self):
        def sample(height, width, color):
            grid = np.zeros((height, width), int)
            grid[-1, 0] = color
            out = grid.copy()
            col, direction = 0, 1
            for row in reversed(range(height - 1)):
                col += direction
                out[row, col] = color
                if col in (0, width - 1):
                    direction *= -1
            return {"input": grid, "output": out}

        demos = [sample(11, 3, 2), sample(13, 4, 8), sample(9, 2, 7)]
        query = sample(16, 6, 3)
        pred = check_palette(demos, [query["input"]], np.roll(np.arange(10), 3))
        self.assertEqual(pred.outputs, [query["output"].tolist()])
        self.assertTrue({"residue", "consensus"} <= set(pred.primitives))

    def test_coordinate_indexed_ranks_return_colors_or_counts(self):
        grid = np.array([[4, 4, 1], [2, 2, 4]])
        indices = np.array([[1, 0], [2, 1]])
        grid.setflags(write=False)
        np.testing.assert_array_equal(dsl.rank(grid, indices), [[2, 4], [1, 2]])
        np.testing.assert_array_equal(dsl.rank(grid, indices, stat=1), [[2, 3], [1, 2]])
        np.testing.assert_array_equal(
            dsl.cmp(indices, 1, "lt"), [[False, True], [False, False]]
        )

    def test_count_comparisons_transfer_to_a_larger_palette(self):
        def sample(counts, seed):
            rng = np.random.default_rng(seed)
            colors = rng.permutation(10)[: len(counts)]
            src = rng.permutation(np.repeat(colors, counts)).reshape(3, -1)
            target = np.where(np.arange(max(counts))[:, None] < counts, colors, 0)
            return {"input": src, "output": target}

        train = [sample([6, 4, 2], 0), sample([9, 5, 3, 1], 1), sample([8, 4, 2, 1], 2)]
        query = sample([11, 8, 6, 4, 1], 12)
        pred = check_palette(train, [query["input"]], np.roll(np.arange(10), 3))
        self.assertEqual(pred.outputs, [query["output"].tolist()])
        self.assertTrue({"rank", "cmp", "count", "groups"} <= set(pred.primitives))

    def test_count_rows_with_a_given_occupancy(self):
        def sample(h, w, count, seed):
            rng = np.random.default_rng(seed)
            source = np.full((h, w), 7)
            for i in range(h):
                size = 2 if i < count else rng.choice([0, 1, 3, 4, 5])
                source[i, rng.choice(w, size, replace=False)] = 8
            target = np.where(np.arange(12).reshape(3, 4) < count, 6, 7)
            return {"input": rng.permutation(source), "output": target}

        specs = [(10, 9, 3), (11, 14, 7), (8, 10, 1), (12, 9, 5)]
        demos = [sample(*spec, seed) for seed, spec in enumerate(specs)]
        query = sample(20, 11, 10, 4)
        pred = check_palette(demos, [query["input"]], np.roll(np.arange(10), 3))
        self.assertEqual(pred.exact_demos, len(demos))
        self.assertEqual(pred.outputs, [query["output"].tolist()])
        self.assertTrue({"count", "cmp", "residue"} <= set(pred.primitives))

    def test_frequency_order_transfers_to_larger_palettes(self):
        def sample(colors):
            order = np.repeat(np.arange(len(colors)), np.arange(1, len(colors) + 1))
            values = np.asarray(colors)
            return {"input": values[order][None], "output": values[::-1][order][None]}

        demos = [sample([2, 4, 6]), sample([3, 6, 1, 2])]
        query = sample([7, 5, 2, 1, 6])
        pred = check_palette(demos, [query["input"]], np.arange(10)[::-1])
        self.assertEqual(pred.outputs, [query["output"].tolist()])
        self.assertTrue({"rank", "ordinal"} <= set(pred.primitives))

    def test_selected_color_survives_a_frequency_reversal(self):
        def sample(size, color):
            g = np.full((3, 5), 8)
            g.ravel()[:size] = color
            return {"input": g, "output": np.full((1, size), color)}

        demos = [sample(1, 0), sample(2, 2), sample(6, 4)]
        query = sample(10, 1)
        fit = check_palette(demos, [query["input"]], np.roll(np.arange(10), 3))
        self.assertEqual(fit.outputs, [query["output"].tolist()])

    def test_comparisons_on_an_inferred_output_canvas(self):
        def sample(count, color):
            g = np.full((12, 14), 3)
            for i in range(count):
                g[3 * i % 12, 2 * i : 2 * i + 2] = color
            return {"input": g, "output": np.where(np.eye(count), color, 3)}

        demos = [sample(2, 1), sample(3, 8), sample(5, 0)]
        query = sample(4, 2)
        fit = check_palette(demos, [query["input"]], np.arange(10)[::-1])
        self.assertEqual(fit.outputs, [query["output"].tolist()])
        self.assertTrue({"count", "cmp", "residue"} <= set(fit.primitives))

    def test_matching_positions_transfer_unseen_colors(self):
        def sample(source, destinations):
            g = np.zeros((12, 13), dtype=int)
            pattern = np.array(source).reshape(2, 3)
            g[1:3, 1:4] = pattern
            y = np.zeros_like(g)
            for i, j in destinations:
                g[i : i + 2, j : j + 3] = 7
                y[i : i + 2, j : j + 3] = pattern
            return {"input": g, "output": y}

        train = [
            sample([1, 2, 3, 4, 2, 4], [(8, 5)]),
            sample([1, 3, 2, 4, 6, 5], [(8, 5), (4, 10)]),
        ]
        query = sample([9, 3, 8, 6, 2, 1], [(3, 6), (7, 2), (9, 10)])
        fit = check_palette(train, [query["input"]], np.arange(10)[::-1])
        self.assertEqual(fit.outputs, [query["output"].tolist()])
        self.assertTrue({"consensus", "measure", "groups"} <= set(fit.primitives))

    def test_multitest_uses_one_fit_without_labels(self):
        demo = {"input": [[1, 1]], "output": [[1, 1]]}
        query = {"input": [[1, 2]], "output": [[2, 1]]}
        task = {"train": [demo], "test": [demo, query]}
        self.assertEqual(solver.predict(task), [[[1, 1]], [[1, 2]]])
        first = evaluate("opaque", task)
        self.assertEqual(
            (first["rule"], first["exact_tests"], first["solved"]), ("input", 1, 0)
        )
        query["output"] = query["input"]
        second = evaluate("renamed", task)
        self.assertEqual((second["rule"], second["solved"]), ("input", 1))
        del query["output"]
        self.assertEqual(solver.predict(task), [[[1, 1]], [[1, 2]]])

    def test_foreground_relative_scaling(self):
        def padded(g):
            return np.pad(g, 3, constant_values=6).tolist()

        def enlarged(g):
            return g.repeat(2, 0).repeat(2, 1).tolist()

        examples = [np.array([[0, 5], [1, 2]]), np.array([[1, 3, 2], [4, 3, 0]])]
        train = [{"input": padded(g), "output": enlarged(g)} for g in examples]
        test = np.array([[0, 2], [8, 3], [1, 0]])
        pred = check_palette(train, [padded(test)], np.arange(10)[::-1])
        self.assertTrue({"resample", "crop"} <= set(pred.primitives))
        self.assertEqual(pred.outputs, [enlarged(test)])

    def test_background_can_be_nonzero(self):
        def sample(n, color, fill):
            g = np.full((n, n), fill)
            g[1:-1, 1:-1] = color
            g[2:-2, 2:-2] = fill
            y = g.copy()
            y[2:-2, 2:-2] = 5
            return {"input": g, "output": y}

        demos = [sample(6, 0, 9), sample(9, 1, 7)]
        q = sample(10, 2, 4)
        result = check_palette(demos, [q["input"]], np.roll(np.arange(10), 2))
        self.assertEqual(result.outputs, [q["output"].tolist()])

    def test_synthesizes_mirror(self):
        def pair(g):
            return {"input": g, "output": np.hstack([g, g[:, ::-1]])}

        demos = [pair(np.arange(6).reshape(2, 3)), pair(np.arange(4).reshape(2, 2))]
        q = pair(np.array([[5, 7], [4, 8], [8, 1]]))
        result = check_palette(demos, [q["input"]], np.arange(10)[::-1])
        self.assertEqual(result.outputs, [q["output"].tolist()])
        self.assertEqual(result.depth, 2)

    def test_combines_two_windows_with_a_shared_comparison(self):
        rng = np.random.default_rng(47)

        def sample(width):
            a, b = rng.integers(0, 2, (2, 5, width))
            source = np.vstack((a, np.full((1, width), 7), b))
            return {"input": source, "output": np.where(a == b, 4, 8)}

        train = [sample(w) for w in (4, 7, 8)]
        query = sample(6)
        fit = check_palette(train, [query["input"]], np.roll(np.arange(10), 5))
        self.assertEqual(fit.outputs, [query["output"].tolist()])
        self.assertTrue({"window", "cmp"} <= set(fit.primitives))

    def test_reflection_can_be_applied_to_just_one_source(self):
        def sample(h, seed):
            a, b = np.random.default_rng(seed).integers(0, 4, (2, h, 4))
            a[a == 2] = 0
            source = np.column_stack([a, np.full(h, 7), b])
            return {"input": source, "output": np.where(a == 0, b[:, ::-1], a)}

        train = [sample(6, 1), sample(6, 2)]
        query = sample(8, 3)
        fit = check_palette(train, [query["input"]], np.arange(10)[::-1])
        self.assertEqual(fit.outputs, [query["output"].tolist()])
        self.assertTrue({"window", "choose", "orient"} <= set(fit.primitives))

    def test_region_size_controls_resampling_across_axes(self):
        def sample(n, axis):
            i, j = np.indices((n, n))
            a = np.where((i + 2 * j) % 4 == 0, 7, np.where((i + j) % 3 == 0, 3, 9))
            mask = (i + j) % 2 == 0
            source = np.concatenate([a, np.where(mask, 5, 9)], axis=axis)
            output = np.where(np.tile(mask, (n, n)), a.repeat(n, 0).repeat(n, 1), 9)
            return {"input": source, "output": output}

        train = [sample(n, 1) for n in (3, 4, 2)]
        query = sample(5, 0)
        fit = check_palette(train, [query["input"]], np.arange(10)[::-1])
        self.assertEqual(fit.outputs, [query["output"].tolist()])
        self.assertTrue({"window", "resample", "choose"} <= set(fit.primitives))

    def test_scan_transfers_across_rotated_and_reflected_axes(self):
        def sample(h, w, marks, turns, action):
            grid = np.zeros((h, w), int)
            grid[0, marks] = 8
            grid[turns, 0] = 2
            result = grid.copy()
            for row in range(1, h):
                offset = int(row in turns)
                result[row, 1:] = 8 * (result[row - 1, 1 - offset : w - offset] == 8)
            return {
                "input": dsl.orient(grid, action),
                "output": dsl.orient(result, action),
            }

        demos = [
            sample(12, 15, [2, 4, 7, 8, 10], [2, 5, 9], 0),
            sample(9, 13, [1, 5, 7, 9], [2, 6], 4),
            sample(12, 12, [2, 5, 6, 7, 10], [3, 6, 10], 1),
        ]
        queries = [
            sample(16, 19, [1, 4, 5, 7, 10, 14], [2, 5, 8, 13], k) for k in range(8)
        ]
        result = solver.solve(demos, [q["input"] for q in queries])
        self.assertEqual(result.exact_demos, len(demos))
        for answer, query in zip(result.outputs, queries, strict=True):
            np.testing.assert_array_equal(answer, query["output"])

    def test_scan_combines_both_diagonals_of_an_earlier_row(self):
        def sample(h, w, seed, step):
            rng = np.random.default_rng(seed)
            grid = rng.integers(0, 8, (h, w))
            grid[rng.random(grid.shape) < 0.85] = 0
            target = grid.copy()
            for i in range(step, h):
                above = np.pad(target[i - step], step)
                left, right = above[: -2 * step], above[2 * step :]
                target[i] = np.where(grid[i], grid[i], np.where(left, left, right))
            return grid, target

        shapes = [(6, 14), (7, 18), (8, 15), (15, 26)]
        for step in (1, 4):
            with self.subTest(step=step):
                pairs = [sample(h, w, i, step) for i, (h, w) in enumerate(shapes)]
                inputs, outputs = zip(*pairs)
                x = solver.Expr(inputs, "input")
                bg = next(solver.backgrounds(x, 3))
                model = solver.recurrent([(x, True)], outputs[:3], bg, None, wide=True)
                self.assertIsNotNone(model)
                self.assertTrue(solver.exact(model, outputs))

    def test_scan_competes_with_a_larger_conditional_fit(self):
        def sample(h, w, seed):
            rng = np.random.default_rng(seed)
            grid = rng.integers(1, 6, (h, w))
            grid[rng.random(grid.shape) < 0.55] = 0
            grid[rng.random(grid.shape) < 0.32] = 1
            target = grid.copy()
            for i in range(3, h):
                above = np.pad(target[i - 3], 3, constant_values=1)
                left, right = above[:-6], above[6:]
                target[i] = np.where(
                    grid[i] == 1, np.where(left == 1, right, left), grid[i]
                )
            return {"input": grid, "output": target}

        shapes = [(6, 8), (7, 9), (8, 8), (13, 14)]
        *train, query = [sample(h, w, i) for i, (h, w) in enumerate(shapes)]
        fit = solver.solve(train, [query["input"]])
        self.assertEqual(fit.exact_demos, len(train))
        self.assertEqual(fit.outputs, [query["output"].tolist()])

    def test_scan_replays_from_inputs_on_a_longer_axis(self):
        def sample(h, w, seed, turn):
            rng = np.random.default_rng(seed)
            g = rng.integers(0, 8, (h, w))
            g[rng.random(g.shape) < 0.78] = 0
            target = g.copy()
            for j in range(2, w):
                holes = g[:, j] == 0
                target[holes, j] = target[holes, j - 2]
            return {"input": np.rot90(g, turn), "output": np.rot90(target, turn)}

        for turn in (0, 1):
            with self.subTest(turn=turn):
                shapes = [(6, 10), (4, 14), (7, 12)]
                train = [sample(h, w, seed, turn) for seed, (h, w) in enumerate(shapes)]
                query = sample(8, 23, 4, turn)
                fit = check_palette(train, [query["input"]], np.roll(np.arange(10), 4))
                self.assertEqual(fit.exact_demos, len(train))
                self.assertEqual(fit.outputs, [query["output"].tolist()])
                self.assertIn("scan(", fit.rule)
                self.assertIn("shift", fit.primitives)

    def test_color_relation_consistency_breaks_close_program_ties(self):
        inputs = (np.array([[1, 1, 0]]), np.array([[0, 1, 1]]), np.array([[1, 0, 1]]))
        source = solver.Expr(inputs, "input")
        expected = tuple(np.where(g, 2, 0) for g in inputs)
        pool = solver.Candidates(expected[:2], source)
        split = expected[:2] + (np.array([[2, 0, 1]]),)
        candidate = solver.Expr(split, "split", cost=3)
        pool.accept(candidate)
        self.assertEqual(candidate.cost, 3)
        self.assertEqual(pool.best.cost, pool.score[-1])
        self.assertGreater(pool.best.cost, candidate.cost)
        shared = solver.Expr(expected, "shared", cost=4)
        pool.accept(shared)
        self.assertIs(pool.best, shared)

    def test_color_relation_penalty_requires_agreement_among_demos(self):
        inputs = (np.array([[1, 0]]), np.array([[2, 1]]), np.array([[2, 0]]))
        source = solver.Expr(inputs, "input")
        targets = (np.array([[2]]), np.array([[2], [1]]))
        pool = solver.Candidates(targets, source)
        simple = solver.Expr(targets + (np.array([[1], [2], [3]]),), "simple", cost=2)
        pool.accept(simple)
        pool.accept(solver.Expr(targets + (np.array([[1]]),), "other", cost=3))
        self.assertIs(pool.best, simple)

    def test_crop_ranks_measurements_before_collapsing_equivalent_masks(self):
        demo = np.array([[0, 3, 5, 5, 0]])
        query = np.array([[0, 3, 3, 5, 0]])
        pair = np.array([[5, 5, 0, 3, 0, 3, 5, 5]])
        x = solver.Expr((demo, pair, query), "input")
        fg = solver.call(dsl.cmp, x, 0, "ne")
        color = solver.call(dsl.cmp, x, 3)
        neighbor = solver.call(dsl.shift, x, 0, 1, -1)
        after_blank = solver.call(dsl.cmp, neighbor, 0)
        np.testing.assert_array_equal(color.values[0], after_blank.values[0])
        np.testing.assert_array_equal(color.values[1], after_blank.values[1])
        self.assertFalse(np.array_equal(color.values[2], after_blank.values[2]))
        for order in ([after_blank, color], [color, after_blank]):
            targets = (np.array([[3]]), np.array([[3, 0, 3]]))
            pool = solver.Candidates(targets, x)
            solver.regions(x, pool, 0, fg, order)
            self.assertTrue(pool.exact)
            np.testing.assert_array_equal(pool.best.values[-1], [[3, 3]])

    def test_window_equivalence_includes_query_dimensions(self):
        demos = np.arange(16).reshape(4, 4)
        query = np.arange(36).reshape(6, 6)
        x = solver.Expr((demos, query), "input")
        windows = list(solver.windows(x, [np.array([[0]])]))
        matches = [g for g in windows if np.array_equal(g.values[0], [[3]])]
        shapes = {g.values[-1].shape for g in matches}
        self.assertIn((1, 1), shapes)
        self.assertIn((2, 1), shapes)
        self.assertTrue(any(np.array_equal(g.values[-1], [[3], [27]]) for g in matches))

    def test_global_foreground_box_transfers_across_colors_and_components(self):
        def sample(shape, points):
            grid = np.full(shape, 7)
            rows, cols = zip(*points)
            grid[rows, cols] = np.arange(1, len(points) + 1)
            out = grid.copy()
            box = out[min(rows) : max(rows) + 1, min(cols) : max(cols) + 1]
            box[box == 7] = 9
            return {"input": grid, "output": out}

        train = [
            sample((8, 10), [(1, 3), (5, 7)]),
            sample((11, 12), [(7, 2), (3, 9), (4, 4)]),
            sample((10, 9), [(8, 1), (1, 3), (5, 7)]),
        ]
        query = sample((13, 16), [(1, 12), (9, 1), (11, 8), (6, 14)])
        result = check_palette(train, [query["input"]], np.roll(np.arange(10), 3))
        self.assertEqual(result.outputs, [query["output"].tolist()])
        self.assertTrue({"groups", "cover"} <= set(result.primitives))

    def test_placement_transfers_to_new_shapes_and_colors(self):
        def sample(width, split, colors, starts):
            grid = np.full((width, width), colors[2])
            left = np.arange(5) < np.array(split)[:, None]
            for mask, color, (dy, dx) in zip((left, ~left), colors, starts):
                ys, xs = np.nonzero(mask)
                grid[ys + dy, xs - xs.min() + dx] = color
            return {"input": grid, "output": np.where(left, colors[0], colors[1])}

        train = [
            sample(12, [1, 2, 1, 2], [2, 3, 8], [(1, 1), (7, 6)]),
            sample(14, [3, 2, 3, 4], [5, 7, 0], [(9, 6), (2, 1)]),
            sample(13, [1, 3, 3, 2], [3, 2, 9], [(7, 1), (1, 5)]),
        ]
        query = sample(17, [4, 2, 3, 1], [9, 6, 4], [(2, 10), (11, 2)])
        fit = check_palette(train, [query["input"]], np.roll(np.arange(10), 3))
        self.assertEqual(fit.exact_demos, len(train))
        self.assertEqual(fit.outputs, [query["output"].tolist()])
        self.assertTrue({"groups", "select", "render"} <= set(fit.primitives))

    def test_placement_rejects_conflicting_and_oversized_regions(self):
        grid = np.array([[5, 5, 0, 6, 6]])
        parts = dsl.select(dsl.groups(grid, 4), grid != 0)
        self.assertIsNone(solver.placement(grid, parts, 0, (1, 3)))
        self.assertIsNone(solver.placement(grid, parts, 0, (2, 1)))

    def test_region_centers_transfer_to_mixed_rectangles(self):
        def sample(height, width, rectangles):
            grid = np.zeros((height, width), int)
            marks = np.zeros_like(grid)
            for i, j, dy, dx in rectangles:
                grid[i - dy : i + dy + 1, [j - dx, j + dx]] = 4
                grid[[i - dy, i + dy], j - dx : j + dx + 1] = 4
                marks[i, :] = marks[:, j] = 8
            return {"input": grid, "output": np.where(grid, grid, marks)}

        train = [
            sample(11, 12, [(3, 7, 2, 2)]),
            sample(14, 13, [(4, 3, 2, 2), (9, 9, 2, 2)]),
        ]
        queries = [
            sample(18, 21, [(6, 3, 2, 2), (12, 12, 3, 4)]),
            sample(15, 22, [(4, 4, 3, 2), (11, 14, 2, 4)]),
        ]
        prediction = solver.solve(train, [q["input"] for q in queries])
        self.assertEqual(prediction.exact_demos, len(train))
        self.assertEqual(prediction.outputs, [q["output"].tolist() for q in queries])

    def test_color_assignment_transfers_to_more_sites(self):
        def sample(h, w, points, colors):
            grid = np.zeros((h, w), int)
            target = grid.copy()
            for (i, j, dy, dx), color in zip(points, colors, strict=True):
                grid[i, j] = 8
                grid[i + dy, j + dx] = color
                target[i, j] = color
            return {"input": grid, "output": target}

        demos = [
            sample(10, 12, [(2, 3, -1, 1), (7, 3, 0, -2), (5, 9, 3, 0)], (3, 7, 1)),
            sample(9, 11, [(3, 2, 1, -1), (2, 7, -2, 1), (7, 8, 1, -3)], (5, 1, 6)),
            sample(11, 12, [(6, 5, 0, 2), (2, 9, -1, 0), (6, 1, 1, -1)], (1, 4, 7)),
        ]
        sites = [(3, 3, 1, -2), (10, 2, 0, 3), (5, 10, 1, 2), (12, 12, -1, 1)]
        query = sample(14, 16, sites, (7, 4, 3, 2))
        fit = solver.solve(demos, [query["input"]])
        self.assertEqual(fit.exact_demos, len(demos))
        self.assertEqual(fit.outputs, [query["output"].tolist()])

    def test_diagonal_symmetry_is_relative_to_each_component(self):
        grid = np.zeros((10, 12), int)
        grid[2:5, 4:7] = [[1, 1, 1], [1, 1, 0], [1, 0, 0]]
        grid[6:9, 8:11] = [[2, 2, 2], [2, 2, 0], [0, 2, 0]]
        grid[:2, :3] = 3
        parts = dsl.select(dsl.groups(grid, 4), grid > 0)
        attrs = dsl.measure(parts, grid)
        np.testing.assert_array_equal(attrs["diagonal"], grid == 1)

    def test_object_occupancy_uses_the_longer_axis(self):
        grid = np.array([[1, 1, 1, 1], [1, 1, 1, 1], [2, 2, 3, 3], [2, 2, 3, 4]])
        metrics = dsl.measure(dsl.groups(grid, 4), grid)
        self.assertEqual(metrics["occupancy"][0, 0], 500)
        self.assertEqual(metrics["occupancy"][2, 0], 1000)
        self.assertEqual(metrics["occupancy"][2, 2], 750)
        self.assertEqual(metrics["density"][0, 0], 1000)

    def test_frequency_roles_inside_inferred_regions(self):
        def sample(a, b, width):
            region = np.full((4, width), a)
            region[1:3, 1:-1] = b
            return {
                "input": np.pad(region, width - 1),
                "output": np.where(region == a, b, a),
            }

        train = [sample(1, 3, 4), sample(3, 6, 5), sample(4, 1, 6)]
        query = sample(8, 9, 7)
        fit = check_palette(train, [query["input"]], np.roll(np.arange(10), 2))
        self.assertEqual(fit.outputs, [query["output"].tolist()])
        self.assertTrue({"rank", "crop"} <= set(fit.primitives))

    def test_color_ranks_can_fill_different_output_positions(self):
        rng = np.random.default_rng(172)

        def sample(height):
            palette = rng.permutation(10)[:6]
            counts = [height * 9 - 25, 9, 7, 5, 3, 1]
            grid = rng.permutation(np.repeat(palette, counts)).reshape(height, 9)
            return {"input": grid, "output": palette[2:5, None]}

        train = [sample(h) for h in (4, 5, 6, 7, 8)]
        query = sample(10)
        fit = check_palette(train, [query["input"]], np.roll(np.arange(10), 3))
        self.assertEqual(fit.exact_demos, len(train))
        self.assertEqual(fit.outputs, [query["output"].tolist()])
        self.assertTrue({"rank", "residue"} <= set(fit.primitives))

    def test_region_selection_and_paint_color_transfer_together(self):
        def sample(pixels, scale, body, ink, height):
            grid = np.full((height, height + 3), 6)
            grid[1, :3] = ink
            region = np.where(pixels, body, 6)
            large = np.kron(region, np.ones((scale, scale), int))
            grid[2 : 2 + len(large), 4 : 4 + len(large)] = large
            return {"input": grid, "output": np.where(pixels, ink, 6)}

        train = [
            sample([[1, 0, 0], [1, 1, 0], [1, 0, 1]], 2, 4, 5, 10),
            sample([[1, 0, 1], [0, 1, 0], [1, 1, 0]], 3, 8, 3, 14),
            sample([[0, 0, 1], [0, 1, 0], [1, 1, 1]], 4, 5, 2, 18),
        ]
        query = sample([[0, 1, 0], [1, 1, 1], [0, 0, 1]], 5, 1, 9, 22)
        fit = check_palette(train, [query["input"]], np.arange(10)[::-1])
        self.assertEqual(fit.exact_demos, len(train))
        self.assertEqual(fit.outputs, [query["output"].tolist()])
        self.assertTrue({"rank", "crop", "window"} <= set(fit.primitives))

    def test_rank_is_relative(self):
        def sample(body, mark):
            g = np.full((9, 7), 4)
            g[1:5, 2:4] = body
            g[-1, -2] = mark
            return {"input": g, "output": np.where(g == body, mark, 4)}

        demos = [sample(0, 9), sample(6, 3)]
        query = sample(8, 2)
        result = check_palette(demos, [query["input"]], np.roll(np.arange(10), 2))
        self.assertEqual(result.outputs, [query["output"].tolist()])

    def test_blind_workers_return_only_totals(self):
        rows = [
            {
                "solved": 1,
                "demos": 2,
                "exact_demos": 2,
                "depth": 4,
                "primitives": "resample resample rank",
            },
            {
                "solved": 1,
                "demos": 3,
                "exact_demos": 1,
                "depth": 2,
                "primitives": "shift",
            },
            {
                "solved": 0,
                "demos": 2,
                "exact_demos": 2,
                "depth": 5,
                "primitives": "crop",
            },
        ]
        with patch("arc_heuristic.run.score_file", side_effect=rows):
            self.assertEqual(blind_batch(range(3)), (2, 6, 2))

    def test_repeated_operations_count_once(self):
        x = solver.Expr((np.array([[1, 2]]),), "input")
        y = solver.call(dsl.join, x, x, 0)
        z = solver.call(dsl.join, y, y, 1)
        self.assertEqual(z.depth, 2)
        self.assertEqual(z.ops, {"join"})

    def test_nonuniform_joins_with_unseen_values(self):
        def pair(grid):
            return {
                "input": grid,
                "output": np.vstack([grid, np.rot90(grid, 2), grid[:, ::-1]]),
            }

        demos = [pair(np.arange(6).reshape(2, 3)), pair(np.arange(4).reshape(2, 2))]
        query = pair(np.array([[7, 9], [3, 0], [8, 1]]))
        fit = check_palette(demos, [query["input"]], np.roll(np.arange(10), 3))
        self.assertEqual(fit.outputs, [query["output"].tolist()])
        self.assertEqual(set(fit.primitives), {"join", "orient"})

    def test_repeated_output_labels_transfer_to_different_arrangements(self):
        def sample(n, seed):
            grid = np.full((6 + seed % 3, 9 + seed % 2), 8)
            rng = np.random.default_rng(seed)
            grid.flat[rng.choice(grid.size, n, replace=False)] = 2
            label = np.random.default_rng(20 + n).integers(3, 8, size=(4, 4))
            return {"input": grid, "output": label}

        demos = [sample(n, i) for i, n in enumerate((2, 3, 7, 2, 7, 3))]
        queries = [sample(n, 111) for n in (7, 2)]
        result = check_palette(
            demos, [q["input"] for q in queries], np.arange(10)[::-1]
        )
        self.assertEqual(result.exact_demos, len(demos))
        np.testing.assert_array_equal(result.outputs, [q["output"] for q in queries])
        self.assertIn("lookup", result.primitives)

    def test_label_inference_rejects_conflicts_and_unseen_keys(self):
        a, b = np.eye(2, dtype=int), np.ones((2, 2), dtype=int)
        for sizes in ((1, 1, 2, 1), (1, 2, 1, 3)):
            grids = tuple((np.arange(8).reshape(2, 4) < n).astype(int) for n in sizes)
            x = solver.Expr(grids, "input")
            bg = solver.Expr((0,) * len(grids), "bg")
            fg = solver.call(dsl.cmp, x, bg, "ne")
            self.assertIsNone(solver.classify(x, [a, b, a], [(bg, fg, [])]))

    def test_object_count_controls_scale(self):
        def pair(grid):
            n = len(set(grid.flat)) - 1
            return {"input": grid, "output": grid.repeat(n, 0).repeat(n, 1)}

        demos = [
            pair(np.array([[1, 2, 0], [0, 0, 0]])),
            pair(np.array([[1, 0, 4], [2, 0, 0]])),
        ]
        q = pair(np.array([[0, 8, 0], [6, 7, 0], [0, 0, 9]]))
        fit = check_palette(demos, [q["input"]], np.arange(10)[::-1])
        self.assertEqual(fit.outputs, [q["output"].tolist()])

    def test_local_visibility_transfers_to_longer_gaps(self):
        def sample(h, w, y, x, horizontal, vertical):
            grid = np.zeros((h, w), int)
            grid[y, 0] = horizontal
            grid[-1, x] = vertical
            grid[y - 1 : y + 1, x : x + 2] = 8
            grid[y - 2, -1] = horizontal
            grid[0, 1] = vertical
            result = grid.copy()
            result[y, :x] = horizontal
            result[y + 1 :, x] = vertical
            return {"input": grid, "output": result}

        demos = [
            sample(8, 9, 3, 4, 2, 6),
            sample(9, 8, 4, 5, 4, 6),
            sample(10, 12, 5, 4, 2, 6),
        ]
        query = sample(14, 17, 5, 10, 4, 6)
        result = solver.solve(demos, [query["input"]])
        self.assertEqual(result.exact_demos, len(demos))
        self.assertEqual(result.outputs, [query["output"].tolist()])

    def test_complementary_boolean_splits_share_one_test(self):
        a = np.array([[False, True, True, False]])
        x = solver.Expr((a,), "mask")
        y = solver.Expr((~a,), "inverse")
        _, _, tests = solver.examples([(x, False), (y, False)], [a])
        self.assertEqual(len(tests), 1)
        np.testing.assert_array_equal(tests[0][2], ~a.ravel())
        fit = solver.induce([(x, False), (y, False)], [a.astype(int)])
        np.testing.assert_array_equal(fit.values[0], a)

    def test_balanced_weights_are_independent_of_grid_area(self):
        x = solver.Expr((np.zeros((3, 4)), np.zeros((6, 6))), "input")
        targets = [g.copy() for g in x.values]
        targets[0][0, 0] = 1
        targets[1][2:4] = 1
        weights = solver.weights_for(x, targets)
        self.assertTrue(np.isfinite(weights).all())
        for w, t in zip(np.split(weights, [12]), targets):
            self.assertAlmostEqual(float(w[t.ravel() == 1].sum()), 100, places=4)
            self.assertAlmostEqual(float(w[t.ravel() == 0].sum()), 100, places=4)

    def test_color_mapping_transfers_to_more_layers(self):
        def sample(count):
            g = np.zeros((7, 9), int)
            for i in range(count):
                g[1 + i, 2 + i] = i + 1
            return g, np.repeat(g.max(axis=1)[:, None], g.shape[1], axis=1)

        a, b, c = map(sample, [2, 3, 5])
        x = solver.Expr((a[0], b[0], c[0]), "input")
        bg = solver.Expr((0,) * 3, "bg")
        fg = solver.call(dsl.cmp, x, bg, "ne")
        result = solver.map_colors(x, bg, fg, [a[1], b[1]])
        np.testing.assert_array_equal(result.values[-1], c[1])

    def test_matching_can_precede_a_crop_at_a_new_scale(self):
        def sample(s, a, b, c):
            grid = np.zeros((9 + 2 * s, 8 + 3 * s), int)
            tile = np.array([[a, b], [c, c]])
            grid[1:3, 1:3] = tile
            grid[4, 4] = grid[7 + 2 * s, 7 + 2 * s] = 5
            large = tile.repeat(s, 0).repeat(s, 1)
            grid[6 : 6 + s, 6 : 6 + 2 * s] = large[:s]
            out = grid[4 : 8 + 2 * s, 4 : 8 + 2 * s].copy()
            out[2:-2, 2:-2] = large
            return {"input": grid, "output": out}

        demos = [sample(1, 1, 2, 3), sample(2, 4, 3, 7), sample(3, 2, 6, 4)]
        query = sample(5, 8, 4, 9)
        pred = check_palette(demos, [query["input"]], np.roll(np.arange(10), 3))
        self.assertEqual(pred.exact_demos, len(demos))
        self.assertEqual(pred.outputs, [query["output"].tolist()])
        self.assertTrue({"crop", "correspond", "render"} <= set(pred.primitives))

    def test_matching_transfers_to_new_displacements_and_colors(self):
        def sample(width, colors, offset):
            g = np.zeros((6, width), int)
            g[1, 1:4] = colors
            g[4, offset : offset + 2] = colors[:2]
            out = g.copy()
            out[4, offset + 2] = colors[-1]
            return g, out

        a = sample(9, [1, 2, 3], 5)
        b = sample(11, [3, 7, 1], 2)
        query = sample(16, [9, 8, 6], 13)
        inputs, targets = zip(a, b, query)
        x = solver.Expr(inputs, "input")
        bg = solver.Expr((0,) * 3, "bg")
        fg = solver.call(dsl.cmp, x, bg, "ne")
        model = solver.map_colors(x, bg, fg, targets[:-1])
        self.assertIn("correspond", model.ops)
        np.testing.assert_array_equal(model.values[-1], targets[-1])

    def test_layer_translation_uses_each_layers_height(self):
        def sample(heights):
            grid = np.zeros((20, len(heights) * 4 + 1), int)
            target = grid.copy()
            for j, h in enumerate(heights):
                cols = slice(j * 4 + 1, j * 4 + 3)
                grid[-h:, cols] = j + 1
                target[-2 * h : -h, cols] = j + 1
            return {"input": grid, "output": target}

        demos = [sample(h) for h in ([3, 5, 2], [6, 2, 4], [1, 5, 3])]
        query = sample([2, 7, 3, 8])
        pred = check_palette(demos, [query["input"]], np.roll(np.arange(10), 3))
        self.assertEqual(pred.outputs, [query["output"].tolist()])
        self.assertTrue({"shift", "render"} <= set(pred.primitives))

    def test_relative_translation_transfers_to_a_wider_gap(self):
        def sample(h, w, turn, direction):
            grid = np.zeros((h, w), int)
            grid[1:4, w - 3 : w - 1] = 2
            target = grid.copy()
            grid[1:3, 1:4] = 6
            target[1:3, w - 6 : w - 3] = 6
            return {
                "input": np.rot90(grid, turn)[:, ::direction],
                "output": np.rot90(target, turn)[:, ::direction],
            }

        specs = [(7, 12, 0, 1), (9, 13, 1, 1), (11, 15, 0, -1), (10, 10, 3, 1)]
        demos = [sample(*spec) for spec in specs]
        query = sample(13, 23, 3, -1)
        pred = check_palette(demos, [query["input"]], np.roll(np.arange(10), 3))
        self.assertEqual(pred.outputs, [query["output"].tolist()])
        self.assertIn("shift", pred.primitives)

    def test_matching_transfers_to_unseen_magnification(self):
        def sample(s, a, b, c):
            source = np.zeros((5 + s * 2, 6 + 3 * s), int)
            tile = np.array([[a, b], [c, c]])
            source[1:3, 1:3] = tile
            large = tile.repeat(s, 0).repeat(s, 1)
            source[4 : 4 + s, 4 : 4 + 2 * s] = large[:s]
            target = source.copy()
            target[4 : 4 + 2 * s, 4 : 4 + 2 * s] = large
            return {"input": source, "output": target}

        demos = [sample(1, 1, 2, 3), sample(2, 4, 3, 7), sample(2, 2, 6, 4)]
        query = sample(3, 8, 4, 9)
        pred = check_palette(demos, [query["input"]], np.roll(np.arange(10), 3))
        self.assertEqual(pred.exact_demos, len(demos))
        self.assertEqual(pred.outputs, [query["output"].tolist()])
        self.assertIn("correspond", pred.primitives)

    def test_layer_motion_transfers_to_new_distances(self):
        def sample(n, center, markers):
            source = np.zeros((n, n), int)
            target = source.copy()
            mid = n // 2
            source[mid, mid] = target[mid, mid] = center
            for (dy, dx), (distance, color) in zip(solver.ORTHOGONAL, markers):
                source[mid + dy * distance, mid + dx * distance] = color
                target[mid + dy, mid + dx] = color
            return source, target

        examples = [
            sample(11, 1, [(3, 4), (4, 5), (2, 6)]),
            sample(13, 2, [(2, 6), (4, 8), (4, 1), (5, 4)]),
            sample(9, 8, [(4, 1), (3, 2), (2, 3), (2, 4)]),
            sample(15, 6, [(6, 2), (7, 7), (2, 1), (5, 4)]),
        ]
        inputs, targets = zip(*examples)
        x = solver.Expr(inputs, "input")
        bg = next(solver.backgrounds(x, len(targets) - 1))
        fg = solver.call(dsl.cmp, x, bg, "ne")
        model = solver.map_colors(x, bg, fg, targets[:-1])
        for actual, expected in zip(model.values, targets, strict=True):
            np.testing.assert_array_equal(actual, expected)

    def test_color_layer_filter_transfers_to_more_colors(self):
        def sample(seed, height, width, colors):
            rng = np.random.default_rng(seed)
            grid = rng.integers(1, colors + 1, (height, width))
            grid[rng.random(grid.shape) < 0.65] = 0
            keep = np.zeros_like(grid, bool)
            for r, c in np.ndindex(grid.shape):
                for dy, dx in solver.ORTHOGONAL:
                    y, x = r + dy, c + dx
                    if 0 <= y < height and 0 <= x < width:
                        keep[r, c] |= grid[y, x] not in (0, grid[r, c])
            return grid, np.where(keep, grid, 0)

        pairs = [
            sample(1, 14, 12, 4),
            sample(2, 13, 15, 3),
            sample(3, 14, 12, 2),
            sample(4, 10, 9, 5),
        ]
        inputs, outputs = zip(*pairs)
        source = solver.Expr(inputs, "input")
        bg = solver.Expr((0,) * len(inputs), "bg")
        fg = solver.call(dsl.cmp, source, bg, "ne")
        result = solver.map_colors(source, bg, fg, outputs[:-1])
        for actual, expected in zip(result.values, outputs, strict=True):
            np.testing.assert_array_equal(actual, expected)

    def test_nearest_breaks_ties_in_reading_order(self):
        support = np.array([[True, False, True], [False, False, False]])
        rows, cols, distance = dsl.nearest(support, False)
        self.assertEqual((rows[1, 1], cols[1, 1], distance[1, 1]), (0, 0, 2))

    def test_augmentation_distinguishes_position_from_object_extent(self):
        def sample(height, width, row, col, colors):
            grid = np.zeros((height, width), int)
            grid[row, col : col + len(colors)] = colors
            return {"input": grid, "output": [colors]}

        demos = [sample(5, 6, 1, 1, [1, 2]), sample(7, 8, 1, 1, [5, 3])]
        queries = [sample(8, 8, 4, 3, [7, 1]), sample(6, 7, 0, 5, [4, 9])]
        pred = check_palette(demos, [q["input"] for q in queries], np.arange(10)[::-1])
        self.assertEqual(pred.outputs, [q["output"] for q in queries])
        self.assertIn("crop", pred.primitives)

    def test_partial_fit_on_transformed_demos_is_rejected(self):
        grid = np.array([[1, 2, 3], [4, 5, 6]])
        targets = (grid[:1],)
        source = solver.Expr((grid, grid + 1), "input")

        def partial_fit(batch, goals):
            self.assertEqual(len(goals), 3)
            self.assertEqual(len(batch.values), 4)
            np.testing.assert_array_equal(batch.values[-1], grid + 1)
            wrong = goals[1] + 1
            values = (goals[0], wrong, goals[2], grid[:1] + 1)
            return solver.Expr(values, "partial")

        with patch.object(solver, "search", side_effect=partial_fit):
            self.assertIsNone(solver.augmented(source, targets, (0, 1, 4)))

    def test_augmentation_preserves_the_query_batch(self):
        def sample(side, fill):
            g = np.full((side, side + 2), 4)
            g[1:-1, 1:-1] = fill
            g[2:-2, 2:-2] = 4
            target = g.copy()
            target[2:-2, 2:-2] = 7
            return g, target

        pairs = [sample(6, 0), sample(9, 3), sample(7, 6), sample(10, 2)]
        x = solver.Expr(tuple(a for a, _ in pairs), "input")
        result = solver.augmented(x, tuple(b for _, b in pairs[:2]), (0, 1, 4))
        self.assertEqual(len(result.values), 4)
        for actual, (_, expected) in zip(result.values, pairs, strict=True):
            np.testing.assert_array_equal(actual, expected)

    def test_crop_margin_is_clipped_without_wrapping(self):
        g = np.arange(36).reshape(6, 6)
        mask = np.zeros_like(g, dtype=bool)
        mask[:4, 2:] = True
        np.testing.assert_array_equal(dsl.crop(g, mask, 1), g[:5, 1:])
        np.testing.assert_array_equal(dsl.crop(g, mask, -1), g[1:3, 3:5])
        self.assertFalse(dsl.crop(g, mask, -3).size)
        np.testing.assert_array_equal(dsl.crop(g, mask, (1, 0)), g[:5, 2:])
        np.testing.assert_array_equal(dsl.crop(g, mask, (-1, 1)), g[1:3, 1:])

    def test_margin_transfer(self):
        def sample(side, offset, fill):
            grid = np.full((side + 6, side + 6), 8)
            grid[offset : offset + side, offset : offset + side] = fill
            grid[offset + 1 : offset + side - 1, offset + 1 : offset + side - 1] = 8
            grid[offset + 1, offset + 1] = 2
            out = grid[offset + 1 : offset + side - 1, offset + 1 : offset + side - 1]
            return {"input": grid, "output": out}

        d = [sample(4, 1, 0), sample(6, 4, 3)]
        q = sample(8, 2, 7)
        result = check_palette(d, [q["input"]], np.roll(np.arange(10), 1))
        self.assertEqual(result.outputs, [q["output"].tolist()])

    def test_residue_domains_vary_across_inputs(self):
        def sample(n):
            source = np.arange(n * n).reshape(n, n) % 5
            y = np.tile(source, (3, 3))
            g = y.copy()
            g[-n:, -n:] = 9
            return {"input": g, "output": y}

        q = sample(4)
        result = check_palette(
            [sample(2), sample(3)], [q["input"]], np.arange(10)[::-1]
        )
        self.assertEqual(result.outputs, [q["output"].tolist()])

    def test_partial_period_leaves_unsupported_classes_blank(self):
        def sample(v):
            g = np.array([[9, v, 9, 9, 9, 9, 9, 9]])
            y = np.array([[9, v, 9, 9, v, 9, 9, v]])
            return {"input": g, "output": y}

        q = sample(8)
        result = check_palette(
            [sample(0), sample(1)], [q["input"]], np.roll(np.arange(10), 4)
        )
        self.assertEqual(result.outputs, [q["output"].tolist()])
        self.assertIn("residue", result.primitives)

    def test_resampling_can_repeat_one_axis_and_magnify_the_other(self):
        grid = np.arange(6).reshape(2, 3)
        expected = np.tile(grid.repeat(2, axis=0), (1, 3))
        np.testing.assert_array_equal(dsl.resample(grid, 2, 3, 2, 1), expected)
        np.testing.assert_array_equal(dsl.resample(grid.T, 3, 2, 1, 2), expected.T)

    def test_scale_requires_every_boundary_to_align(self):
        source = np.array([[1, 2, 2], [1, 2, 2], [4, 3, 3]])
        grid = source.repeat(3, axis=0).repeat(3, axis=1)
        self.assertEqual(solver.pixel_scale(grid), 3)
        self.assertEqual(solver.pixel_scale(grid.T), 3)
        grid[1, 2] = 7
        self.assertEqual(solver.pixel_scale(grid), 1)

    def test_cropped_regions_can_be_resampled_at_unseen_scales(self):
        def sample(scale, pixels):
            patch = np.asarray(pixels)
            large = patch.repeat(scale, axis=0).repeat(scale, axis=1)
            grid = np.pad(large, ((1, 3), (2, 2)), constant_values=9)
            return {"input": grid, "output": np.tile(patch, (2, 2))}

        demos = [
            sample(4, [[5, 2, 1], [6, 6, 1]]),
            sample(3, [[8, 8, 1], [1, 1, 3], [5, 5, 1]]),
        ]
        query = sample(5, [[7, 8], [4, 4], [2, 8], [2, 8]])
        result = check_palette(demos, [query["input"]], np.arange(10)[::-1])
        np.testing.assert_array_equal(result.outputs[0], query["output"])
        self.assertEqual(result.exact_demos, len(demos))
        self.assertTrue({"window", "resample", "crop"} <= set(result.primitives))

    def test_partial_periods_extend_to_fixed_size(self):
        def sample(h, w):
            patch = np.arange(h * w).reshape(h, w) % 9
            output = np.tile(patch, (6, 6))[:11, :11]
            return {"input": output[: 2 * h - 1, : 2 * w - 1], "output": output}

        demos = [sample(3, 2), sample(2, 4)]
        query = sample(4, 3)
        pred = check_palette(demos, [query["input"]], np.roll(np.arange(10), 3))
        self.assertEqual(pred.outputs, [query["output"].tolist()])
        self.assertEqual(pred.primitives, ("window",))

    def test_reflected_sampling_uses_the_query_extent(self):
        def sample(height, width):
            grid = np.arange(height * width).reshape(height, width) % 8
            result = np.vstack([grid, grid[-2::-1], grid[1:]])
            return {"input": grid, "output": result}

        query = sample(6, 4)
        pred = check_palette(
            [sample(2, 5), sample(4, 3)], [query["input"]], np.arange(10)[::-1]
        )
        self.assertEqual(pred.outputs, [query["output"].tolist()])
        self.assertEqual(pred.primitives, ("window",))

    def test_edge_padding_accepts_different_margins_on_each_axis(self):
        def sample(height, width):
            grid = np.arange(height * width).reshape(height, width) % 10
            out = np.pad(grid, ((2, 2), (1, 1)), mode="edge")
            return {"input": grid, "output": out}

        query = sample(5, 2)
        pred = check_palette(
            [sample(3, 4), sample(2, 3)], [query["input"]], np.roll(np.arange(10), 4)
        )
        self.assertEqual(pred.outputs, [query["output"].tolist()])

    def test_dimensions_can_count_disconnected_axis_runs(self):
        def sample(h, w, color):
            grid = np.full((19, 17), 6)
            grid[1 : 3 * h : 3, : 4 * w : 4] = color
            grid[2 : 3 * h : 3, : 4 * w : 4] = color
            return {"input": grid, "output": np.full((h, w), color)}

        demos = [sample(2, 4, 1), sample(4, 3, 2), sample(3, 2, 0)]
        query = sample(5, 3, 8)
        pred = check_palette(demos, [query["input"]], np.arange(10)[::-1])
        self.assertEqual(pred.outputs, [query["output"].tolist()])
        self.assertTrue({"groups", "select", "count"} <= set(pred.primitives))

    def test_frequency_sampling_ignores_single_pixel_noise(self):
        def sample(seed, size):
            rng = np.random.default_rng(seed)
            out = rng.integers(1, 10, (2, 3))
            grid = out.repeat(size, 0).repeat(size, 1)
            for r, c in np.ndindex(out.shape):
                i, j = rng.integers(size, size=2)
                grid[r * size + i, c * size + j] = 0
            return {"input": grid, "output": out}

        demos = [sample(3, 3), sample(4, 4)]
        query = sample(6, 5)
        pred = check_palette(demos, [query["input"]], np.arange(10)[::-1])
        self.assertEqual(pred.outputs, [query["output"].tolist()])
        self.assertEqual(pred.primitives, ("rank",))

    def test_periods_transfer_across_axes_and_sizes(self):
        def sample(h, w, factors):
            patch = np.arange(h * w).reshape(h, w) % 7
            return {"input": np.tile(patch, factors), "output": patch}

        demos = [sample(3, 2, (1, 2)), sample(2, 5, (3, 1))]
        query = sample(4, 3, (2, 3))
        fit = check_palette(demos, [query["input"]], np.arange(10)[::-1])
        self.assertEqual(fit.outputs, [query["output"].tolist()])
        self.assertEqual(fit.primitives, ("window",))

    def test_residue_domain_rejects_conflicting_evidence(self):
        g = np.array([[2, 3, 2, 3], [2, 3, 2, 9]])
        y = np.array([[2, 3, 2, 3], [2, 3, 2, 3]])
        other = np.array([[1, 2, 3, 4], [5, 2, 3, 9]])
        proposed = list(solver.completions(solver.Expr((g, other), "input"), [y]))
        self.assertFalse(any("inferred_h" in expr.text for expr in proposed))
