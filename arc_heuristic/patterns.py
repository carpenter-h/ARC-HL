"""Single-grid color and pattern rules. Spatial rules treat zero as empty."""

import numpy as np


def _swap(grid, foreground=False):
    colors = np.unique(grid[grid != 0] if foreground else grid)
    if len(colors) != 2:
        return None
    a, b = colors
    return np.where(grid == a, b, np.where(grid == b, a, grid))


def _frequency(grid, extreme, shape=(1, 1)):
    """Abstain on tied frequencies rather than using an arbitrary color order."""
    colors, counts = np.unique(grid, return_counts=True)
    choices = colors[counts == extreme(counts)]
    if len(choices) != 1:
        return None
    return np.full(shape, choices[0], dtype=grid.dtype)


def _compress(grid):
    """Keep one representative of each adjacent run of equal rows and columns."""
    rows = np.r_[True, (grid[1:] != grid[:-1]).any(axis=1)]
    cols = np.r_[True, (grid[:, 1:] != grid[:, :-1]).any(axis=0)]
    return grid[np.ix_(rows, cols)]


def _gravity(grid, axis, toward_end):
    """Pack cells against one edge, preserving their order along each line."""
    last = grid != 0 if toward_end else grid == 0
    order = np.argsort(last, axis=axis, kind="stable")
    return np.take_along_axis(grid, order, axis=axis)


def _connect(grid, axes):
    """Fill empty gaps between consecutive like-colored nonzero endpoints."""
    out = grid.copy()
    for axis in axes:
        # Use original endpoints even when drawing lines in both directions.
        for line, target in zip(grid.swapaxes(0, axis), out.swapaxes(0, axis)):
            points = np.flatnonzero(line)
            for left, right in zip(points, points[1:]):
                if right == left + 1 or line[left] != line[right]:
                    continue
                gap = target[left + 1 : right]
                if np.any((gap != 0) & (gap != line[left])):
                    return None  # Different colors compete for a crossing.
                gap[:] = line[left]
    return out


RULES = {
    "swap_two_colors": _swap,
    "swap_two_foreground_colors": lambda g: _swap(g, foreground=True),
    "most_frequent_cell": lambda g: _frequency(g, np.max),
    "least_frequent_cell": lambda g: _frequency(g, np.min),
    "fill_most_frequent": lambda g: _frequency(g, np.max, g.shape),
    "compress_repeats": _compress,
    "gravity_down": lambda g: _gravity(g, 0, True),
    "gravity_up": lambda g: _gravity(g, 0, False),
    "gravity_right": lambda g: _gravity(g, 1, True),
    "gravity_left": lambda g: _gravity(g, 1, False),
    "connect_rows": lambda g: _connect(g, (0,)),
    "connect_columns": lambda g: _connect(g, (1,)),
    "connect_both": lambda g: _connect(g, (0, 1)),
}
