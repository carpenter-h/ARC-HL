"""Fit one recoloring function or a solid rectangle from demonstration pairs."""

from functools import partial

import numpy as np

from .objects import _components


def _frequency_rank(grid):
    # The most common nonzero color has rank 1. Equal counts have equal rank.
    counts = np.bincount(grid.ravel(), minlength=10)
    counts[0] = 0
    rank = 1 + (counts[:, None] > counts).sum(axis=0)
    rank[0] = 0
    return rank[grid]


def _area(grid):
    sizes = np.zeros_like(grid)
    for cells in _components(grid, monochrome=True):
        rows, cols = zip(*cells)
        sizes[rows, cols] = len(cells)
    return sizes


def _neighbors(grid, diagonal):
    padded = np.pad(grid != 0, 1)
    windows = np.lib.stride_tricks.sliding_window_view(padded, (3, 3))
    if diagonal:
        return windows.sum(axis=(-1, -2)) - (grid != 0)
    return windows[..., [0, 1, 1, 2], [1, 0, 2, 1]].sum(axis=-1)


def _recolor(grid, feature, mapping):
    keys = feature(grid)
    result = grid.copy()
    for key, color in mapping.items():
        result[keys == key] = color
    return result


def _fit_map(demos, feature):
    # A feature value must either always be copied or always yield one color.
    # Feature values absent from the demonstrations are copied at prediction time.
    keys = np.concatenate([feature(x).ravel() for x, _ in demos])
    src = np.concatenate([x.ravel() for x, _ in demos])
    dst = np.concatenate([y.ravel() for _, y in demos])
    mapping = {}
    for key in np.unique(keys[src != dst]):
        values = dst[keys == key]
        if np.any(values != values[0]):
            return None
        mapping[int(key)] = int(values[0])
    return mapping


def _solid(grid, mode, shape):
    counts = np.bincount(grid.ravel(), minlength=10)
    if mode == "count":
        color = np.count_nonzero(counts[1:])
        if color > 9:
            return None
    else:
        if mode != "most":
            counts[0] = 0
        choices = np.flatnonzero(counts)
        if not choices.size:
            return None
        extreme = min if mode == "least_fg" else max
        winners = choices[counts[choices] == extreme(counts[choices])]
        if len(winners) != 1:
            return None
        color = winners[0]
    return np.full(shape, color, dtype=int)


def candidates(demos):
    rules = {}
    shape = demos[0][1].shape
    if all(y.shape == shape and np.all(y == y.flat[0]) for _, y in demos):
        for mode in ("most", "most_fg", "least_fg", "count"):
            rule = partial(_solid, mode=mode, shape=shape)
            if all(np.array_equal(rule(x), y) for x, y in demos):
                rules[f"color_{mode}_{shape[0]}x{shape[1]}"] = rule

    if any(x.shape != y.shape for x, y in demos):
        return rules
    features = {
        "map": lambda g: g,
        "rank": _frequency_rank,
        "area": _area,
        "neighbors4": lambda g: _neighbors(g, False),
        "neighbors8": lambda g: _neighbors(g, True),
    }
    for name, feature in features.items():
        mapping = _fit_map(demos, feature)
        if mapping:
            params = "_".join(f"{k}to{v}" for k, v in mapping.items())
            rules[f"color_{name}_{params}"] = partial(_recolor, feature=feature, mapping=mapping)
    return rules
