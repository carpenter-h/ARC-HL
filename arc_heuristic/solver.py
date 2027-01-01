"""Bounded program synthesis from anonymous ARC demonstrations."""

import json
import sys
from collections import namedtuple
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import batched, chain, combinations, islice, product
from math import prod

import numpy as np

if __package__:
    from . import dsl
else:
    import dsl

ORTHOGONAL = ((0, 1), (1, 0), (0, -1), (-1, 0))
DIAGONAL = tuple(product((-1, 1), repeat=2))
AXES = ORTHOGONAL[::2], ORTHOGONAL[1::2]
STENCILS = (ORTHOGONAL, ORTHOGONAL + DIAGONAL, DIAGONAL) + AXES

Prediction = namedtuple("Prediction", "rule exact_demos outputs depth primitives")


@dataclass(eq=False)
class Expr:
    """Interpret a program on a batch, with the demonstrations first."""

    values: tuple
    text: str
    depth: int = 0
    ops: frozenset = frozenset()
    cost: int = 0
    step: object = None

    def signature(self, n):
        return tuple((x.shape, x.tobytes()) for x in self.values[:n])

    @property
    def shapes(self):
        return tuple(v.shape for v in self.values)

    def __getitem__(self, index):
        vals = tuple(v[index] for v in self.values)
        return replace(self, values=vals, text=f"{self.text}[{index}]")

    def bands(self):
        active = call(dsl.cmp, self, 0, "ne")
        return call(dsl.select, call(dsl.groups, active, 4), active)

    def attributes(self, fg):
        for k, grid in product((0, 4, 8), (self, fg)):
            rec = call(dsl.measure, call(dsl.groups, grid, k), self)
            yield from (rec[a] for a in sorted(rec.values[0].keys() - {"offset", "id"}))

    def projections(self, shape):
        for axis, factors in enumerate(((shape[0], 1), (1, shape[1]))):
            yield call(dsl.resample, call(dsl.count, self, axis), *factors)

    def expansions(self, targets, fg=None):
        sizes = list(zip(self.shapes, (t.shape for t in targets)))
        factors = [(c // a, d // b) for (a, b), (c, d) in sizes if c % a == d % b == 0]
        if len(factors) != len(sizes) or set(factors) == {(1, 1)}:
            return
        for h, w in self.dimensions(fg, factors):
            for dy, dx in dict.fromkeys(((h, w), (1, 1), (h, 1), (1, w))):
                yield call(dsl.resample, self, h, w, dy, dx)

    def statistics(self, fg):
        yield call(dsl.count, fg, None)
        for axis in (0, 1):
            yield call(dsl.count, call(dsl.count, fg, axis).bands(), None)
        for k, g in product((0, 4, 8), (self, fg)):
            yield call(dsl.count, call(dsl.select, call(dsl.groups, g, k), fg), None)
        yield call(dsl.count, call(dsl.groups, self, 0), None)
        yield call(dsl.count, call(dsl.cmp, self, call(dsl.rank, self, 0)), None)

    def dimensions(self, fg, shapes, bank=()):
        sizes = {(k,) * len(shapes): k for k in range(1, 31)}
        counts = list(self.statistics(fg)) if fg else []
        for g in chain((self,), islice(bank, 1)):
            counts.extend(replace(g, values=g.shapes, text=f"shape({g.text})"))
        for expr in counts:
            lengths = tuple(int(np.asarray(a).item()) for a in expr.values)
            if min(lengths) > 0 and max(lengths) <= 30:
                sizes.setdefault(lengths[: len(shapes)], replace(expr, values=lengths))
        if all(axis in sizes for axis in zip(*shapes)):
            yield tuple(map(sizes.get, zip(*shapes)))


@lru_cache(maxsize=256, typed=True)
def call(fn, *args):
    n = next(len(a.values) for a in args if isinstance(a, Expr))
    nodes = [a if isinstance(a, Expr) else Expr((a,) * n, str(a)) for a in args]

    def batch(state=None):
        batches = (a.step(state) if state and a.step else a.values for a in nodes)
        return tuple(fn(*row) for row in zip(*batches, strict=True))

    text = f"{fn.__name__}({','.join(a.text for a in nodes)})"
    depth = 1 + max(a.depth for a in nodes)
    ops = frozenset([fn.__name__]).union(*(a.ops for a in nodes))
    step = batch if any(a.step for a in nodes) else None
    return Expr(batch(), text, depth, ops, 1 + sum(a.cost for a in nodes), step)


def backgrounds(x, n, rank=0):
    modes = call(dsl.rank, x, 0)
    common = set.intersection(*(set(a.flat) for a in x.values[:n]))
    shared = [c for c in dict.fromkeys(x.values[0].flat) if c in common]
    shared.sort(key=lambda c: -sum(np.mean(a == c) for a in x.values[:n]))
    colors = tuple(m.flat[0] for m in modes.values)
    if not shared or set(colors[:n]) != {shared[0]}:
        yield replace(modes, values=colors)
    for c in shared[:3]:
        primary, pairs = set(colors[:n]) == {c}, zip(x.values, colors)
        values = tuple(c if not primary or c in g else v for g, v in pairs)
        yield Expr(values, "background" if primary else str(c))
    if rank and all(np.unique(g).size >= (3 if rank < 0 else 2) for g in x.values):
        yield call(dsl.rank, x, rank)


def selections(x, fg, attrs):
    yield fg
    yield from (call(dsl.extreme, a, fg, v) for a, v in product(attrs, (True, False)))
    yield from (call(dsl.cmp, x, int(c)) for c in dict.fromkeys(x.values[0].flat))


def cropping(x, masks, bg, targets):
    n, seen = len(targets), set()
    for m in masks:
        if (key := m.signature(n)) in seen or not all(v.any() for v in m.values):
            continue
        seen.add(key)
        raw = call(dsl.crop, x, m)
        for g in (raw, call(dsl.crop, call(dsl.choose, m, x, bg), m)):
            if min((steps := tuple(map(pixel_scale, g.values)))[:n]) > 1:
                stride = Expr(tuple(slice(None, None, k) for k in steps), "stride")
                yield call(dsl.window, g, stride, stride)
            yield g
        if raw.shapes[:n] == tuple(g.shape for g in targets):
            yield from (call(dsl.crop, g, m) for g in orientations(x))
        deltas = {tuple(np.subtract(t.shape, g)) for g, t in zip(raw.shapes, targets)}
        delta = deltas.pop() if len(deltas) == 1 else (0, 0)
        if any(delta) and all(k % 2 == 0 for k in delta):
            region = call(dsl.crop, x, m, tuple(int(k // 2) for k in delta))
            if all(g.size for g in region.values):
                yield region


def windows(x, targets):
    axes = []
    for dim, lengths in enumerate(zip(*x.shapes)):
        sizes = [(a.shape[dim], b.shape[dim]) for a, b in zip(x.values, targets)]
        h, k = sizes[0]
        options = [slice(None)] if h == k else []
        for i in range(h - k + 1) if h > k else ():
            options.extend((slice(i, i + k), slice(i, i - h + k or None)))
        for s in range(2, h // k + 2) if h > k else ():
            options.extend(slice(i, None, s) for i in range(s))
        valid = [s for s in options if all(len(range(a)[s]) == b for a, b in sizes)]
        if shrinking := any(a > b for a, b in sizes):
            diff = call(dsl.cmp, x, call(dsl.shift, x, 1 - dim, dim, -1), "ne")
            mask = call(dsl.cmp, call(dsl.count, diff, 1 - dim), 0, "ne")
            valid.append(replace(mask, values=tuple(a.ravel() for a in mask.values)))
        if (growing := k > h and all(b == k for _, b in sizes)) or shrinking:
            bounds = []
            for lines in (g.swapaxes(0, dim) for g in x.values):
                shifts = range(1, len(lines) + 1)
                i = next(i for i in shifts if np.array_equal(lines[i:], lines[:-i]))
                bounds.append(np.arange(k) % i if growing else slice(i))
            valid.append(Expr(tuple(bounds), f"period({dim},{k if growing else None})"))
        if k > h > 1:
            scale = (k - 1) // (h - 1)
            if all(b - 1 == scale * (a - 1) for a, b in sizes):
                pads = ((np.arange(n), (0, (scale - 1) * (n - 1))) for n in lengths)
                indices = tuple(np.pad(a, p, "reflect") for a, p in pads)
                valid.append(Expr(indices, f"reflect({dim},{scale})"))
            pad = (k - h) // 2
            if all(b - a == 2 * pad for a, b in sizes):
                indices = tuple(np.pad(np.arange(n), pad, "edge") for n in lengths)
                valid.append(Expr(indices, f"pad({dim},{pad})"))
        axes.append(valid)
    yield from (call(dsl.window, x, *pair) for pair in product(*axes))


def join_search(library, targets, depth=5):
    if match := next((g for g in library if exact(g, targets)), None):
        return match
    for axis, dim in product(range(2) if depth else (), repeat=2):
        cuts = [shape[dim] for shape in library[0].shapes]
        if any(c >= t.shape[axis] for t, c in zip(targets, cuts)):
            continue
        a, b = zip(*(np.split(t, [c], axis) for t, c in zip(targets, cuts)))
        left = join_search(library, a, depth - 1)
        if left and (right := join_search(library, b, depth - 1)):
            sizes = zip(left.shapes, right.shapes)
            if all(u[1 - axis] == v[1 - axis] for u, v in sizes):
                return call(dsl.join, left, right, axis)


def fit_lookup(x, targets):
    table, keys = np.arange(10), np.concatenate(x.values[: len(targets)], axis=None)
    table[keys] = values = np.concatenate(targets, axis=None)
    fixed = np.array_equal(table[keys], values)
    relative = (fixed and not x.ops) or ("crop" in x.ops and x.cost <= 4)
    if relative and all(set(t.flat) <= set(g.flat) for g, t in zip(x.values, targets)):
        n = min(len(set(g.flat)) for g in x.values)
        ranks = [call(dsl.rank, x, i) for i in range(n)]
        masks = [(call(dsl.cmp, x, r), False) for r in ranks]
        if model := induce([(r, True) for r in ranks] + masks, targets):
            return model
    return call(dsl.lookup, x, tuple(table.tolist())) if fixed else None


def exact(expr, targets):
    return all(map(np.array_equal, expr.values, targets))


def orientations(x):
    return (g for k in range(1, 8) if (g := call(dsl.orient, x, k)).shapes == x.shapes)


def fields(x, bg, fg, attrs, targets=()):
    yield x, True
    yield from ((call(dsl.rank, x, k), True) for k in (1, -1, 0, 2))
    yield from ((y, True) for y in orientations(x))
    shape = replace(x, values=x.shapes, text="shape")
    rows, cols = (call(dsl.residue, shape, *d) for d in ((30, 1), (1, 30)))
    coords = rows, call(dsl.orient, rows, 5), cols, call(dsl.orient, cols, 7)
    yield from ((call(dsl.cmp, a, 0), False) for a in coords)
    for distance, (i, j) in product((1, 2, 3), sorted(STENCILS[1])):
        yield call(dsl.shift, x, distance * i, distance * j, bg), True
        if distance == 1:
            yield call(dsl.sight, x, i, j, bg), True
    yield fg, False
    for sign in (1, -1):
        rays = []
        for i, j in DIAGONAL:
            # Codes 2 and 3 mean that both axial neighbors differ from the diagonal.
            offsets = ((sign * i, 0), (0, sign * j)) + ((i, j),) * 3
            counts = call(dsl.neighbors, fg, offsets)
            rays.append(call(dsl.sight, call(dsl.choose, fg, counts, -1), i, j, -1))
        codes = across(rays, DIAGONAL)
        for k in (2, 3):
            yield call(dsl.render, shape, (1,) * 4, call(dsl.cmp, codes, k), 0), False
    area = call(dsl.measure, call(dsl.groups, x, 0), x)["area"]
    for conn in (4, 8):
        part = call(dsl.measure, call(dsl.groups, x, conn), x)
        one = call(dsl.cmp, area, part["area"])
        yield one, False
        yield call(dsl.consensus, call(dsl.choose, one, x, bg), part["id"], bg), True
    yield from relations(x, fg)
    for axis, (ids, perp) in enumerate(((rows, cols), (cols, rows))):
        yield call(dsl.consensus, x, ids, bg), True
        parts = call(dsl.groups, ids, 0)
        yield call(dsl.rank, x, 0, None, None, None, parts), True
        full = call(dsl.extreme, call(dsl.count, fg, parts), fg, True)
        for mask in (None, full):
            key = call(dsl.rank, x, 0, mask, None, None, call(dsl.groups, perp, 0))
            cells = call(dsl.groups, key, 0, ids)
            if exact(pooled := call(dsl.rank, x, -1, fg, None, None, cells), targets):
                yield pooled, True
        for desc in (True, False):
            order = call(dsl.ordinal, fg, True, desc, 1 - axis)[1]
            indices = (ids, order) if axis == 0 else (order, ids)
            yield call(dsl.window, x, *indices), True
    yield from ((a, False) for a in coords)
    yield from ((call(dsl.cmp, *pair), False) for pair in combinations(coords, 2))
    for k in (2, 3, 4):
        for h, w in [(k, 1), (1, k), (k, k)]:
            yield call(dsl.residue, shape, h, w), False
        for periods in ((shape[0], k), (k, shape[1]), (k, k)):
            yield call(dsl.consensus, x, call(dsl.residue, shape, *periods), bg), True
    periods = [(60, k) for k in range(1, 5)]
    for axis, lengths in enumerate(zip(*x.shapes)):
        spans = tuple(max(1, 2 * (k - 1)) for k in lengths)
        periods.append((replace(shape, values=spans, text=f"span({axis})"), 1))
    for slope, (h, w) in product((-1, 1), periods):
        ids = call(dsl.residue, shape, h, w, None, (), slope)
        yield call(dsl.consensus, x, ids, bg), True
    for m in (masks := list(selections(x, fg, ()))):
        yield call(dsl.shift, m, 1, 1, False, call(dsl.choose, m, False, fg)), False
    for mask, diagonal in product(masks, (False, True)):
        sites = call(dsl.nearest, mask, diagonal)
        yield (sites[2] if mask is fg else call(dsl.cmp, sites[2], 1)), False
        if mask is fg:
            yield call(dsl.window, x, sites[0], sites[1]), True
    for desc in (False, True):
        yield call(dsl.rank, x, call(dsl.ordinal, area, True, desc, None, 0)[0]), True
    for support in (call(dsl.cmp, x, call(dsl.rank, x, k)) for k in (1, -1)):
        yield support, False
        yield from ((call(dsl.neighbors, support, st), False) for st in STENCILS)
    for conn, stencil in zip((4, 8), STENCILS):
        parts = call(dsl.groups, fg, conn)
        record = call(dsl.measure, parts, x)
        ids = call(dsl.choose, fg, record["offset"], 900)
        for k in (1, -1, 2):
            yield call(dsl.consensus, x, ids, call(dsl.rank, x, k)), True
        interior = call(dsl.choose, fg, False, call(dsl.cmp, record["edge"], 0))
        masks.append(call(dsl.extreme, record["radius"], interior, False))
        yield call(dsl.count, call(dsl.neighbors, interior, ORTHOGONAL), parts), False
        rare = call(dsl.cmp, x, call(dsl.rank, x, -1))
        yield call(dsl.extreme, call(dsl.count, rare, parts), fg, True), False
        degree = call(dsl.neighbors, fg, stencil)
        for k in range(1, conn // 2 + 1):
            level = call(dsl.cmp, degree, k)
            yield call(dsl.count, level, parts), False
            members = call(dsl.choose, fg, level, False)
            yield call(dsl.neighbors, members, STENCILS[1]), False
    yield from ((size, False) for m in masks for size in m.projections(shape))
    yield from ((a, False) for a in chain(attrs, selections(x, fg, attrs)))
    yield from ((call(dsl.neighbors, fg, st), False) for st in STENCILS)
    for weights in ((1, 30), (30, 1)):
        near = call(dsl.nearest, fg, False, False, None, weights)
        yield call(dsl.window, x, near[0], near[1]), True


def relations(x, fg):
    h, v = (call(dsl.cmp, call(dsl.neighbors, fg, st), 1) for st in AXES)
    corners = call(dsl.choose, fg, call(dsl.choose, h, v, False), False)
    for g, k in product((x, fg), (8, 4, 0)):
        parts = call(dsl.groups, g, k)
        box = call(dsl.cover, call(dsl.select, parts, fg), Expr(x.shapes, "shape"))
        yield box, False
        yield call(dsl.neighbors, box, ORTHOGONAL), False
        for m in islice(selections(x, fg, ()), 1, None):
            yield call(dsl.count, m, parts), False
            yield call(dsl.count, call(dsl.neighbors, m, ORTHOGONAL), parts), False
        yield call(dsl.count, corners, parts), False
        sizes = call(dsl.count, fg, parts)
        yield from ((call(dsl.ordinal, sizes, fg, d)[0], False) for d in (False, True))


def examples(features, targets):
    n, y = len(targets), np.concatenate(targets, axis=None)
    leaves, tests, colors, visited = [], [], [], set()
    for f, paint in features:
        v = np.concatenate(f.values[:n], axis=None)
        if paint:
            if not any((a < 0).any() for a in f.values):
                leaves.append((f, v))
            colors.append((f, v))
        for k in v[:1] if v.dtype == bool else dict.fromkeys(v.tolist()):
            if (mask := v == k).all() or mask.tobytes() in visited:
                continue
            visited.update((mask.tobytes(), (~mask).tobytes()))
            tests.append((f, int(k), mask))
    leaves.extend((int(c), np.full_like(y, c)) for c in dict.fromkeys(y))
    rays = [p for p in colors if "sight" in p[0].ops and "render" not in p[0].ops]
    for (a, u), (b, v) in chain(combinations(rays, 2), product(colors[:1], colors[1:])):
        if (mask := u == v).any() and not mask.all() and mask.tobytes() not in visited:
            tests.append((a, b, mask))
            visited.add(mask.tobytes())
    return y, leaves, tests


def induce(features, targets, depth=4, weights=None):
    """Search binary decision programs. Prefer a copy over memorizing colors."""
    y, leaves, tests = examples(features, targets)
    errors = np.array([v != y for _, v in leaves], np.float32, order="F")
    masks = np.array([m for _, _, m in tests], np.float32, order="F")

    def branch(ids, budget, linear=False):
        misses = errors[:, ids] * (1 if linear or weights is None else weights[ids])
        counts = misses.sum(axis=1)
        if counts[best := counts.argmin()] == 0:
            return leaves[best][0]
        if not budget or not tests:
            return None
        split = masks if len(ids) == len(y) else masks[:, ids]
        sizes = split.sum(axis=1)
        valid = (sizes > 0) & (sizes < len(ids))
        left = split @ misses.T
        right = counts - left
        yes, no = left.min(axis=1), right.min(axis=1)
        positive, negative = yes < 0.001, no < 0.001
        scores = -(yes + no)
        if linear:
            gain = np.maximum(positive * left[:, best], negative * right[:, best])
            valid &= gain > 0
            scores = gain - np.where(positive, sizes, len(ids) - sizes) / (len(ids) + 1)
        scores += 0.25 * (positive | negative)
        ids_by_gain = np.argsort(-scores, kind="stable")
        for i in ids_by_gain[valid[ids_by_gain]][: 1 if linear else 3]:
            a = branch(ids[match := split[i].astype(bool)], budget - 1, linear)
            b = branch(ids[~match], budget - 1, linear) if a is not None else None
            if b is not None:
                f, k, _ = tests[i]
                if f.values[0].dtype == bool and isinstance(k, int):
                    return call(dsl.choose, f, a, b) if k else call(dsl.choose, f, b, a)
                return call(dsl.choose, call(dsl.cmp, f, k), a, b)

    tree = branch(ids := np.arange(len(y)), depth)
    if isinstance(tree, int):
        return call(dsl.lookup, features[0][0], (tree,) * 10)
    return tree if tree and tree.cost <= 5 else shorter(tree, branch(ids, 6, True))


def descriptors(x, fg, targets, bank=()):
    for h, w in x.dimensions(fg, [t.shape for t in targets], bank):
        for k in (None, 0, 1, -1, *range(2, min(len(set(g.flat)) for g in x.values))):
            color = call(dsl.rank, x, k or 0, fg if k is None else None, 1, 1)
            if all(a.flat[0] >= 0 for a in color.values):
                yield call(dsl.resample, color, h, w), True
        yield from ((call(dsl.resample, s, h, w), False) for s in x.statistics(fg))
        parts = call(dsl.select, call(dsl.groups, fg, 4), fg)
        if all(len(p) == y.size for p, y in zip(parts.values, targets)):
            rare = call(dsl.cmp, x, call(dsl.rank, x, -1))
            yield call(dsl.rank, call(dsl.count, rare, parts), 0, fg, h, w), False
        for t in orientations(x):
            mismatch = call(dsl.cmp, x, t, "ne")
            yield call(dsl.resample, call(dsl.count, mismatch, None), h, w), False


def placement(grid, parts, bg, shape):
    """Maximize the second moment of a conflict-free union of translated regions."""
    axes = [range(-a.min(), d - a.max()) for p in parts for a, d in zip(p, shape)]
    if not parts or not 0 < prod(map(len, axes)) <= 10000:
        return
    weights = 1 + sum((2 * a - n + 1) ** 2 for a, n in zip(np.indices(shape), shape))
    best, answer, colors = -1, None, [grid[p] for p in parts]
    for trial in product(*axes):
        dest = [(i + a, j + b) for (i, j), (a, b) in zip(parts, batched(trial, 2))]
        board = dsl.render(shape, colors, dest, bg)
        valid = all(np.array_equal(board[p], c) for p, c in zip(dest, colors))
        if valid and (score := weights[board != bg].sum()) > best:
            best, answer = score, (colors, dest)
    return answer


def aligned_programs(x, fg, bank, targets):
    candidates = {}
    ranked = ((g, True) for g in sorted(bank, key=lambda z: z.cost))
    for g, paint in chain(descriptors(x, fg, targets, bank), ranked):
        candidates.setdefault(g.shapes, []).append((g, paint))
    for aligned in list(candidates.values())[:4]:
        aligned, g = aligned[:80], aligned[0][0]
        shape = replace(g, values=g.shapes, text=f"shape({g.text})")
        coords = [call(dsl.residue, shape, a, b) for a, b in ((30, 1), (1, 30))]
        stats = [(f, p) for f, p in aligned if f not in bank]
        numeric = coords + [f for f, p in stats if not p]
        aligned.extend((call(dsl.cmp, *p), False) for p in combinations(numeric, 2))
        simple = [(g, p) for g, p in aligned if g.cost == 1 and targets[0].size > 1]
        simple += [(call(dsl.orient, a, k), p) for a, p in simple for k in (5, 7)]
        same = (a for a in sorted(bank, key=bank.get) if a.shapes == g.shapes)
        crops = [(a, True) for a in same if "crop" in a.ops and "orient" not in a.ops]
        points = stats + [(a, False) for a in coords]
        for axis in coords:
            if all(i.max() < len(set(g.flat)) for i, g in zip(axis.values, x.values)):
                points.append((call(dsl.rank, x, axis), True))
                numeric.append(call(dsl.rank, x, axis, None, None, None, None, 1))
        for dim in (0, 1):
            sizes = call(dsl.count, fg, dim)
            for k in dict.fromkeys(sizes.values[0].flat):
                numeric.append(call(dsl.count, call(dsl.cmp, sizes, int(k)), None))
        index = call(dsl.residue, shape, 30, shape[1])
        pairs = product((*coords, index, call(dsl.orient, index, 7)), numeric)
        points.extend((call(dsl.cmp, a, b, "lt"), False) for a, b in pairs)
        for subset in (simple, points, stats + crops[:80], aligned):
            if len(subset) >= 2 and (model := induce(subset, targets)):
                yield model


def completions(x, targets):
    missing = {int(v) for a, b in zip(x.values, targets) for v in a[a != b]}
    shape = Expr(x.shapes, "shape")
    if len(missing) != 1:
        fg = call(dsl.cmp, x, call(dsl.rank, x, 0), "ne")
        for axes in ((0,), (1,), (0, 1)):
            ids = call(dsl.residue, shape, 60, 60, fg, axes)
            yield call(dsl.consensus, x, ids, call(dsl.rank, x, -1))
        return
    c = missing.pop()

    def domains(g, target=None):
        sizes = product(*(range(1, d + 1) for d in g.shape))
        for a, b in sorted(sizes, key=prod):
            ids = dsl.residue(g.shape, a, b)
            filled = dsl.consensus(g, ids, c)
            expected = target if target is not None else filled[:a, :b].ravel()[ids]
            supported = a * b <= g.size // 2 and c not in filled
            if (supported or target is not None) and np.array_equal(filled, expected):
                yield a, b

    for a, b in domains(x.values[0], targets[0]):
        yield call(dsl.consensus, x, call(dsl.residue, shape, a, b), c)
    fg = call(dsl.cmp, x, c, "ne")
    labels = call(dsl.choose, fg, x, -1)
    filled = call(dsl.consensus, x, call(dsl.residue, shape, 128, 128, labels, (3,)), c)
    yield filled
    ink = {int(v) for a, b in zip(x.values, targets) for v in b[a != b]}
    if len(ink) == 1:
        yield call(dsl.choose, call(dsl.cmp, filled, x), x, ink.pop())
    objects = call(dsl.measure, call(dsl.groups, x, 0), x)
    attrs = [objects[k] for k in ("box", "density", "area", "symmetric")]
    for anchor in selections(x, fg, attrs):
        for axes in ((0, 1, 2), (0, 1), (0,), (1,)):
            ids = call(dsl.residue, shape, 60, 60, anchor, axes)
            yield call(dsl.consensus, x, ids, c)
        for diagonal in (False, True):
            sites = call(dsl.nearest, anchor, diagonal)
            ids = call(dsl.residue, shape, 60, 60, None, (), 0, sites)
            yield call(dsl.consensus, x, ids, c)
    if None not in (sizes := [next(domains(g), None) for g in x.values]):
        h, w = zip(*sizes)
        ids = call(dsl.residue, shape, Expr(h, "inferred_h"), Expr(w, "inferred_w"))
        yield call(dsl.consensus, x, ids, c)


class Candidates:
    def __init__(self, targets, source=None):
        self.source, self.targets = source, targets
        self.shapes = tuple(g.shape for g in targets)
        self.seen, self.bank = set(), {}
        self.best, self.score, self.exact = None, (1, 0, 0), False

    def accept(self, g, errors=None):
        errors = errors or [0] * len(self.targets)
        if self.source and not any(errors):
            # Count distinct color transfers, or output colors for unaligned grids.
            sizes = []
            for a, b in zip(self.source.values, g.values):
                values = zip(a.flat, b.flat) if a.shape == b.shape else b.flat
                sizes.append(len(set(values)))
            if len(set(sizes[: len(errors)])) == 1 and len(set(sizes)) > 1:
                g = replace(g, cost=g.cost + 6)
        if (score := (-errors.count(0), sum(errors), g.cost)) < self.score:
            self.best, self.score, self.exact = g, score, not any(errors)

    def add(self, g):
        n, lengths = len(self.targets), tuple(chain.from_iterable(g.shapes))
        if g.shapes[:n] != self.shapes or not 0 < min(lengths) <= max(lengths) <= 30:
            return
        if (key := (g.signature(n), g.shapes)) in self.seen:
            return
        self.seen.add(key)
        errors = [np.mean(a != b) for a, b in zip(g.values, self.targets)]
        self.accept(g, errors)
        self.bank[g] = (sum(errors), g.cost)
        if sum(errors) and (fitted := fit_lookup(g, self.targets)):
            self.accept(fitted)


def geometry(x, pool, same):
    targets, library = pool.targets, [x] + [call(dsl.orient, x, k) for k in range(1, 8)]
    for start in (True, False) if not same else ():
        cuts = (slice(k) if start else slice(-k, None) for k in map(min, x.shapes))
        index = Expr(tuple(cuts), f"square({start})")
        library.append(call(dsl.window, x, index, index))
    for g in library:
        for candidate in chain([g], g.expansions(targets) if not same else ()):
            pool.add(candidate)
    if not (same or pool.exact) and (joined := join_search(library, targets)):
        pool.add(joined)
    if all(1 < b < a for a, b in zip(np.ravel(x.shapes), np.ravel(pool.shapes))):
        for i, bg in enumerate(backgrounds(x, len(targets), 1)):
            fg = call(dsl.cmp, x, bg, "ne")
            if i == 0 and len(set(pool.shapes)) == 1:
                shape = pool.shapes[0]
                parts = call(dsl.select, call(dsl.groups, fg, 8), fg)
                batch = zip(x.values, parts.values, bg.values)
                if all(plans := tuple(placement(*row, shape) for row in batch)):
                    plan = replace(parts, values=plans, text=f"place({parts.text})")
                    if exact(g := call(dsl.render, shape, *plan, bg), targets):
                        pool.add(g)
            axes = [call(dsl.count, fg, axis).bands() for axis in (1, 0)]
            for h, w in chain([axes], x.dimensions(fg, pool.shapes)):
                g = call(dsl.rank, x, 0, None, h, w)
                if all(a.size and a.min() >= 0 for a in g.values):
                    for k in (0, 2, 5, 7):
                        pool.add(call(dsl.orient, g, k) if k else g)
    for g in windows(x, targets) if not (same or pool.exact) else ():
        pool.add(g)


def pixel_scale(g):
    boundaries = [np.nonzero(a[1:] != a[:-1])[0] + 1 for a in (g, g.T)]
    return np.gcd.reduce(np.concatenate((g.shape, *boundaries)))


def regions(x, pool, bg, fg, attrs):
    stats = sorted(attrs + [g for g, _ in relations(x, fg)], key=lambda g: g.cost)
    for g in cropping(x, selections(x, fg, stats), bg, pool.targets):
        dims = list(zip(g.shapes, pool.shapes))
        if g.shapes[: len(dims)] == pool.shapes or all(a[::-1] == b for a, b in dims):
            for k in range(8):
                pool.add(call(dsl.orient, g, k) if k else g)
        if g.shapes[: len(dims)] != pool.shapes:
            divisible = all(a % b == c % d == 0 for (a, c), (b, d) in dims)
            pieces = windows(g, pool.targets) if divisible else ()
            for piece in chain(pieces, g.expansions(pool.targets)):
                pool.add(piece)


def expanded_fields(features, targets, fg, bg, width=6, depth=2):
    x, shape = features[0][0], Expr(fg.shapes, "shape")
    changed = np.concatenate([a != b for a, b in zip(x.values, targets)], axis=None)
    for diagonal in (False, True):
        unique = call(dsl.nearest, fg, diagonal, True, 2)
        yield call(dsl.window, x, unique[0], unique[1]), True
        yield unique[2], False
    p = call(dsl.nearest, call(dsl.cmp, fg, False), False)
    yield call(dsl.shift, x, 2, 2, call(dsl.rank, x, 0), p), True
    yield call(dsl.rank, x, -1, fg, None, None, call(dsl.groups, p[0], 0, p[1])), True
    region = call(dsl.crop, x, fg)
    spans = tuple(max(1, max(a) - 1) for a in region.shapes)
    span = replace(region, values=spans, text=f"span({region.text})")
    yield call(dsl.residue, shape, 1, span, fg, (0, 1, 2)), False
    partitions = [call(dsl.groups, x, k) for k in (0, 4, 8)]
    for parts, (i, j) in product(partitions[1:], ORTHOGONAL):
        ray = call(dsl.sight, x, i, j, bg)
        active = call(dsl.cmp, ray, bg, "ne")
        yield call(dsl.rank, ray, -1, active, None, None, parts), True
    extra = [(call(dsl.residue, shape, 60, 60, fg, (0, 1)), False)]
    for r in (range(2), range(-1, 2)):
        extra.append((call(dsl.neighbors, fg, tuple(product(r, repeat=2))), False))
    total, seen = changed.sum(), set()

    def improve(bank):
        ranked = []
        for field, k, m in examples(bank, targets)[2]:
            if (key := m.tobytes()) in seen:
                continue
            seen.update((key, (~m).tobytes()))
            size, hits = m.sum(), (m & changed).sum()
            positive = hits / (size + total)
            negative = (total - hits) / (len(m) - size + total)
            ranked.append((max(positive, negative), field, k, negative > positive))
        for _, f, k, invert in sorted(ranked, key=lambda t: -t[0])[:width]:
            direct = f.values[0].dtype == bool and bool(k) != invert
            yield f if direct else call(dsl.cmp, f, k, "ne" if invert else "eq")

    frontier, spans = list(improve(features + extra)), [fg]
    squares = (range(-1, 1), range(-1, 2))
    for _ in range(depth):
        pairs, spans = product(spans, ORTHOGONAL[:2]), []
        for m, (i, j) in pairs:
            a, b = (call(dsl.sight, m, i * k, j * k, False) for k in (-1, 1))
            spans.append(call(dsl.choose, a, b, False))
            yield call(dsl.choose, fg, False, spans[-1]), False
        options = (mask_steps(m, partitions, squares=squares) for m in frontier)
        frontier = list(improve((f, False) for f in chain.from_iterable(options)))
        yield from ((m, False) for m in frontier)


def mask_steps(m, partitions, directions=ORTHOGONAL, squares=()):
    yield from (call(dsl.neighbors, m, tuple(product(r, repeat=2))) for r in squares)
    for parts in partitions:
        yield call(dsl.cover, call(dsl.select, parts, m), Expr(m.shapes, "shape"))
        yield call(dsl.count, m, parts)
    for diagonal in (False, True):
        yield call(dsl.neighbors, m, STENCILS[diagonal])
        yield call(dsl.nearest, m, diagonal)[2]
    yield from (call(dsl.orient, m, k) for k in (2, 5, 7))
    yield from m.projections(Expr(m.shapes, "shape"))
    for (i, j), op in product(directions, (dsl.shift, dsl.sight)):
        yield call(op, m, i, j, False)


def refine(pool, x, same, scan=False):
    targets, sources = pool.targets, sorted(pool.bank, key=pool.bank.get)[:2]
    if same:
        ops = range(8) if scan else (0, 4)

        def key(a):
            return (a[0].sum(), a[:, 0].sum()) if scan else -(np.diff(a) != 0).sum()

        views = call(dsl.cmp, x, call(dsl.rank, x, 0), "ne") if scan else x
        ks = tuple(max(ops, key=lambda k: key(dsl.orient(g, k))) for g in views.values)
        axis = Expr(tuple(-k % 4 if k < 4 else k for k in ks), "inverse", cost=1)
        view = replace(call(dsl.orient, x, Expr(ks, "axis")), cost=0)
        sources = [view] if len(set(ks)) > 1 else []
        targets = tuple(map(dsl.orient, targets, ks))
    for source in sources:
        if not same and pool.exact and source.shapes != pool.best.shapes:
            continue
        for bg in islice(backgrounds(source, len(targets), -1), None if same else 1):
            fg = call(dsl.cmp, source, bg, "ne")
            bank = list(fields(source, bg, fg, list(source.attributes(fg)), targets))
            model = None if scan else induce(bank, targets)
            for wide in (False, True) if scan else ():
                model = recurrent(bank, targets, bg, model, wide)
            if model:
                pool.accept(call(dsl.orient, model, axis) if same else model)


def weights_for(x, targets):
    edits = ((a != b).ravel().astype(int) for a, b in zip(x.values, targets))
    return np.concatenate([100 / np.bincount(e)[e] for e in edits], dtype=np.float32)


def shorter(a, b):
    return b if b and (not a or b.cost + len(b.ops) < a.cost + len(a.ops)) else a


def across(fields, steps):
    values = tuple(np.stack(row) for row in zip(*(f.values for f in fields)))
    return replace(fields[0], values=values, text=f"map({fields[0].text},{steps})")


def recurrent(features, targets, bg, best, wide=False):
    """Read earlier cells in a scan with axis weights (2, 1) or (1, 2)."""
    x = features[0][0]
    prior = Expr(tuple(targets) + x.values[len(targets) :], "prior", step=lambda s: s)
    allowed = x.ops | {"shift", "sight", "cmp", "rank"}
    moves = [(dsl.shift, 1), (dsl.sight, -1)] + [(dsl.shift, k) for k in range(2, 6)]
    for (i, j), vertical in product(reversed(DIAGONAL), range(1 + wide)):
        steps = ((i, 0), (0, j), (i, j), ((i, -j) if vertical else (-i, j)))[: 3 + wide]
        bank = [v for v in features if v[0].ops <= allowed]
        for op, k in moves if wide else moves[:3]:
            bank.extend((call(op, prior, k * a, k * b, bg), True) for a, b in steps)
        if (m := induce(bank, targets)) and m.step:
            best = shorter(best, replace(m, cost=m.cost + 3))
    if best and best.step:
        state = x.values
        for _ in range(2 * max(map(sum, x.shapes))):
            state = best.step(state)
        return replace(best, values=state, step=None, text=f"scan({best.text})")
    return best


def compact_program(features, targets, fg, bg, primary=True):
    best, weights = induce(features, targets), weights_for(features[0][0], targets)
    if not best or best.cost > 8:
        x, shape = features[0][0], Expr(fg.shapes, "shape")
        colors = across([call(dsl.sight, x, *d, bg) for d in ORTHOGONAL], ORTHOGONAL)
        seen = call(dsl.cmp, colors, bg, "ne")
        axes = ORTHOGONAL, ORTHOGONAL[2:] + ORTHOGONAL[:2]
        supports = fg, call(dsl.cmp, x, call(dsl.rank, x, 1))
        varied = any(len(set(g.flat)) > 2 for g in x.values[: len(targets)])
        for a, b in ((seen, False), (False, seen)) if varied else ():
            bank = features[:5] + [(fg, False)]
            for op, m, steps in product((dsl.sight, dsl.shift), supports, axes):
                gates = across([call(op, m, *d, False) for d in steps], steps)
                mask = call(dsl.choose, gates, a, b)
                bank.append((call(dsl.render, shape, colors, mask, bg), True))
            best = shorter(best, induce(bank, targets))
        extra = list(expanded_fields(features, targets, fg, bg))
        best = shorter(best, induce(features + extra, targets))
        best = shorter(best, induce(features, targets, weights=weights))
    if not best or best.cost > 4:
        local = "neighbors shift", "sight shift", "nearest sight"
        for family in (*local, "orient consensus residue", "sight shift neighbors"):
            allowed = set(family.split()) | {"choose", "cmp", "rank"}
            subset = [(g, p) for g, p in features if g.ops <= allowed]
            w = weights if family == "sight shift neighbors" else None
            best = shorter(induce(subset, targets, weights=w), best)
    scan = not best or best.cost > 8
    return recurrent(features, targets, bg, best, not primary) if scan else best


def map_colors(x, bg, fg, targets, resize=False):
    """Bind a color variable per layer. Learn one shared binary predicate."""
    colors = tuple(list(dict.fromkeys(a[m])) for a, m in zip(x.values, fg.values))
    novel = any(set(y.flat) - set(g.flat) for g, y in zip(x.values, targets))
    if novel or not all(colors) or max(map(len, colors[: len(targets)])) < 2:
        return
    ids = [i for i, row in enumerate(colors) for _ in row]
    labels = Expr(tuple(chain.from_iterable(colors)), "color")
    source = replace(x, values=tuple(x.values[i] for i in ids))
    active = call(dsl.cmp, source, labels)
    support = replace(fg, values=tuple(fg.values[i] for i in ids))
    parts = [call(dsl.groups, source, k) for k in (0, 4)]
    parts.extend(call(dsl.groups, g, k) for g, k in product((active, support), (4, 8)))

    def render(model, base):
        values = iter(model.values)
        batches = tuple([next(values) for _ in row] for row in colors)
        layers = replace(model, values=batches, text=f"map(color,{model.text})")
        shape = Expr(x.shapes, "shape")
        return call(dsl.render, shape, Expr(colors, "colors"), layers, base)

    mode = call(dsl.cmp, x, call(dsl.rank, x, 0))
    color_parts = call(dsl.select, parts[0], active)
    box = call(dsl.cover, color_parts, Expr(source.shapes, "shape"))
    for groups in (parts[-1], call(dsl.groups, box, 4)):
        regions = call(dsl.select, groups, active)
        for turns, scale in ((1, 1), (4, 1), (1, 6)):
            matched = call(dsl.correspond, source, regions, labels, turns, scale)
            full = render(call(dsl.choose, active, False, matched), x)
            for m in selections(x, mode, ()) if resize else (None,):
                g = call(dsl.crop, full, m) if m else full
                if exact(g, targets) and all(a.size for a in g.values):
                    return g
    if resize:
        return
    goals = [y == c for y, row in zip(targets, colors) for c in row]
    other = call(dsl.choose, active, False, support)
    bank = [(active, True), (support, True)]
    moves = (call(dsl.shift, active, *d, False, True) for d in ORTHOGONAL)
    bank.extend((g, True) for g in moves if exact(g, goals))
    bank.extend((g, False) for g in mask_steps(active, parts, STENCILS[1]))
    model, weights = induce(bank, goals), weights_for(active, goals)
    if model is None or model.cost > 6:
        model = shorter(model, induce(bank, goals, weights=weights))
    if not model:
        bank.extend((g, False) for g in mask_steps(other, parts))
        for b, st in product((active, other), STENCILS):
            steps = tuple((-i, -j) for i, j in st)
            gates = across([call(dsl.sight, b, *d, False) for d in steps], steps)
            for a in (active, other):
                counts = call(dsl.neighbors, a, st, gates)
                bank.append((call(dsl.cmp, counts, 0, "ne"), False))
        model = induce(bank, goals) or induce(bank, goals, weights=weights)
    return render(model, bg) if model else None


def augmented(x, targets, actions):
    n, pairs = len(targets), product(actions, zip(x.values, targets))
    inputs, goals = zip(*((dsl.orient(a, k), dsl.orient(b, k)) for k, (a, b) in pairs))
    if exact(fit := search(Expr(inputs + x.values[n:], "input"), goals), goals):
        return replace(fit, values=fit.values[:n] + fit.values[len(goals) :])


def classify(x, targets, contexts):
    labels = [tuple(map(tuple, t.tolist())) for t in targets]
    classes = len(set(labels)) if len({t.shape for t in targets}) == 1 else 0
    for _, fg, _ in contexts if 1 < classes < len(targets) else ():
        for g in chain(x.statistics(fg), [call(dsl.rank, x, 0, fg, 1, 1)]):
            table = dict(zip(keys := tuple(a.item() for a in g.values), labels))
            if len(set(zip(keys, labels))) == classes == len(table) == len(set(keys)):
                args = tuple(table.values()), tuple(table)
                return call(dsl.lookup, replace(g, values=keys), *args)


def search(x, targets):
    pool, contexts = Candidates(targets, x), []
    n, same = len(targets), x.shapes[: len(targets)] == pool.shapes
    geometry(x, pool, same)
    if pool.exact and "window" not in pool.best.ops:
        return pool.best
    for g in completions(x, targets) if same else ():
        if exact(g, targets):
            return g
    for bg in backgrounds(x, n, 0 if same else 1):
        fg = call(dsl.cmp, x, bg, "ne")
        contexts.append((bg, fg, list(x.attributes(fg))))
        if same:
            bank = list(fields(x, *contexts[-1], targets))
            if model := compact_program(bank, targets, fg, bg, len(contexts) == 1):
                pool.accept(model)
        else:
            for g in x.expansions(targets, fg):
                pool.add(g)
            if pool.exact and "window" not in pool.best.ops:
                return pool.best
            regions(x, pool, *contexts[-1])
            if pool.exact and pool.best.ops.isdisjoint({"lookup", "window"}):
                return pool.best
        simple = pool.exact and (not same or pool.best.cost <= 6)
        if not simple and (mapped := map_colors(x, bg, fg, targets, not same)):
            pool.accept(mapped)
    if not same and pool.exact and "lookup" in pool.best.ops:
        penalty = sum(len(set(g.flat)) for g in targets) + 8
        pool.score = (-n, 0, pool.best.cost + penalty)
    for _, fg, _ in contexts if not same else ():
        for model in aligned_programs(x, fg, pool.bank, targets):
            pool.accept(model)
    if not pool.exact and (label := classify(x, targets, contexts)):
        return label
    if not pool.exact or pool.best.cost > (6 if same else 12):
        refine(pool, x, same)
    if same and not pool.exact:
        refine(pool, x, same, scan=True)
    return pool.best or x


def synthesize(x, targets):
    program, n = search(x, targets), len(targets)
    same = x.shapes[:n] == tuple(g.shape for g in targets)
    retry = program.cost > 6 if same else "window" in program.ops
    if retry and exact(program, targets):
        stable = augmented(x, targets, (0, 1, 4))
        budget = program.cost * 1.5 if same else program.cost + 2
        excluded = set() if same else {"lookup", "choose"}
        if stable and stable.cost <= budget and stable.ops.isdisjoint(excluded):
            program = stable
    if n >= 3 and program.cost >= 20 and exact(program, targets):
        for i in range(n):
            order = (*range(i), *range(i + 1, n), i)
            examples = tuple(targets[j] for j in order)
            batch = tuple(x.values[j] for j in order) + x.values[n:]
            model = search(Expr(batch, "input"), examples[:-1])
            if model.cost < program.cost and exact(model, examples):
                program = replace(model, values=program.values[:n] + model.values[n:])
    return program


def solve(train, inputs):
    """Canonicalize by encounter order, so no operation depends on color IDs."""
    sources = [p["input"] for p in train] + list(inputs)
    arrays = [np.asarray(g, int) for g in sources + [p["output"] for p in train]]
    palette = list(dict.fromkeys(c for g in arrays for c in g.flat))
    inverse = np.argsort(palette + [c for c in range(10) if c not in palette])
    grids = tuple(inverse[g] for g in arrays)
    x, targets = Expr(grids[: len(sources)], "input"), grids[len(sources) :]
    fit = synthesize(x, targets)
    call.cache_clear()
    matches = sum(map(np.array_equal, fit.values, targets))
    outputs = [np.take(palette, g).tolist() for g in fit.values[len(train) :]]
    return Prediction(fit.text, matches, outputs, fit.depth, tuple(sorted(fit.ops)))


def play(train, grid):
    return solve(train, [grid]).outputs[0]


def predict(task):
    return solve(task["train"], [q["input"] for q in task["test"]]).outputs


if __name__ == "__main__":
    data = json.load(sys.stdin)
    results = list(map(predict, data)) if isinstance(data, list) else predict(data)
    json.dump(results, sys.stdout)
