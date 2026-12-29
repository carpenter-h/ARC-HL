"""Induce block layouts and variable factors from examples, including self-tilings."""

from functools import partial
from itertools import product

import numpy as np

from .geometry import RULES as TRANSFORMS

SYMMETRIES = tuple(TRANSFORMS)[:8]


def _mosaic(grid, layout):
    if max(len(layout) * grid.shape[0], len(layout[0]) * grid.shape[1]) > 30:
        return None
    tiles = [[TRANSFORMS[name](grid) for name in row] for row in layout]
    if any(t.shape != grid.shape for row in tiles for t in row):
        return None
    return np.block(tiles)


def _layouts(demos):
    x, y = demos[0]
    h, w = x.shape
    rows, cols = y.shape[0] // h, y.shape[1] // w
    if not 2 <= rows * cols <= 16 or any(
        y.shape != (x.shape[0] * rows, x.shape[1] * cols) for x, y in demos
    ):
        return
    layout = [[] for _ in range(rows)]
    for i, j in product(range(rows), range(cols)):
        for name in SYMMETRIES:
            if all(
                np.array_equal(
                    TRANSFORMS[name](g),
                    t[
                        i * g.shape[0] : (i + 1) * g.shape[0],
                        j * g.shape[1] : (j + 1) * g.shape[1],
                    ],
                )
                for g, t in demos
            ):
                layout[i].append(name)
                break
        else:
            return
    code = "_".join("".join(str(SYMMETRIES.index(s)) for s in row) for row in layout)
    yield "mosaic_" + code, partial(_mosaic, layout=layout)


def _stamp(grid, mask, mode):
    if mask == "halves":
        if max(grid.shape) != min(grid.shape) * 2:
            return None
        a, b = np.split(grid, 2, axis=np.argmax(grid.shape))
        pattern, paint = sorted((a, b), key=lambda g: len(np.unique(g)))
        return np.kron(paint, pattern != 0)
    if mask == "nonzero":
        selected = grid != 0
    elif mask == "mode":
        selected = grid == np.bincount(grid.ravel()).argmax()
    else:
        selected = grid == mask
    if max(grid.shape) ** 2 > 30:
        return None
    if mode == "copy":
        return np.kron(selected, grid)
    return np.kron(grid, selected)


def _dynamic(grid, measure, op):
    n = {
        "colors": len(set(grid.flat) - {0}),
        "occupied": np.count_nonzero(grid),
        "empty": np.count_nonzero(grid == 0),
    }[measure]
    if n == 0 or max(grid.shape) * n > 30:
        return None
    if op == "scale":
        return np.repeat(np.repeat(grid, n, 0), n, 1)
    mask = np.arange(n * n).reshape(n, n) < np.count_nonzero(grid)
    return np.kron(mask, grid)


def candidates(demos):
    if not all(np.all(np.greater_equal(y.shape, x.shape)) for x, y in demos):
        return {}
    if all(x.shape == y.shape for x, y in demos):
        return {}
    rules = dict(_layouts(demos))
    for measure, op in product(("colors", "occupied", "empty"), ("scale", "prefix")):
        rules[f"dynamic_{measure}_{op}"] = partial(_dynamic, measure=measure, op=op)
    colors = sorted(set.intersection(*(set(x.flat) for x, _ in demos)))
    for mask, mode in product(["nonzero", "mode", *colors], ("copy", "paint")):
        rules[f"stamp_{mask}_{mode}"] = partial(_stamp, mask=mask, mode=mode)
    rules["stamp_halves"] = partial(_stamp, mask="halves", mode="paint")
    return {
        name: fn
        for name, fn in rules.items()
        if all(np.array_equal(fn(x), y) for x, y in demos)
    }
