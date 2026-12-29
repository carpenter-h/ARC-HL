"""Propagate observed colors, patterns and paths without changing the canvas."""

import numpy as np

from .dynamics import _boxes
from .fit_draw import _holes


def _copy_panel(grid):
    out = grid.copy()
    panels = list(_boxes(grid != 4))
    filled = [grid[a:c, b:d] for a, b, c, d, _ in panels if grid[a:c, b:d].any()]
    if len(filled) != 1 or len(panels) < 2:
        return None
    for a, b, c, d, _ in panels:
        if filled[0].shape != (c - a, d - b):
            return None
        out[a:c, b:d] = filled[0]
    return out


def _row_key(grid):
    return np.where(grid == 5, grid[:, :1], grid)


def _period(pattern, axis):
    for n in range(1, pattern.shape[axis]):
        if np.array_equal(
            pattern, pattern.take(np.arange(pattern.shape[axis]) % n, axis)
        ):
            return n


def _shifted_pattern(grid):
    """Advance each row by one column, then continue both periods to the edges."""
    mask = grid != grid[-1, -1]
    i, j = np.nonzero(mask)
    if not i.size or i.max() == len(grid) - 1 or j.max() == grid.shape[1] - 1:
        return None
    patch = grid[: i.max() + 1, : j.max() + 1]
    rows, cols = _period(patch, 0), _period(patch, 1)
    if not rows or not cols:
        return None
    r, c = np.indices(grid.shape)
    return patch[r % rows, (c + 1) % cols]


def _continue_columns(grid):
    cols = np.nonzero(grid)[1]
    if not cols.size:
        return None
    prefix = grid[:, : cols.max() + 1]
    period = _period(prefix, 1)
    if period:
        return prefix[:, np.arange(grid.shape[1]) % period]


def _panel_lines(grid):
    """Join matching endpoints through aligned cells in intermediate panels."""
    out = grid.copy()
    for a, b in ((grid, out), (grid.T, out.T)):
        stripes = np.flatnonzero(~a.any(axis=0))
        if not len(stripes):
            return None
        step = stripes[0] + 1
        for j in range(step - 1):
            for row, dest in zip(a[:, j::step], b[:, j::step]):
                for color in np.unique(row[row > 1]):
                    cols = np.flatnonzero(row == color)
                    dest[cols.min() : cols.max() + 1] = color
    return out


def _bottom_half(grid):
    out = grid.copy()
    for j in range(grid.shape[1]):
        occupied = np.flatnonzero(grid[:, j])
        out[occupied[(len(occupied) + 1) // 2 :], j] = 8
    return out


def _stairs(grid):
    points = np.argwhere(grid)
    if len(points) != 1:
        return None
    out = grid.copy()
    for sign in (-1, 1):
        i, j = points[0]
        for step in range(grid.size):
            if step % 4 < 2:
                i += sign
            else:
                j -= sign
            if not 0 <= i < len(grid) or not 0 <= j < grid.shape[1]:
                break
            out[i, j] = 5
    return out


def _multicolor_rays(grid):
    """Draw both diagonals through each rare marker, switching ink by substrate."""
    counts = np.bincount(grid.ravel(), minlength=10)
    base = np.argsort(-counts)[:2]
    marked = ~np.isin(grid, base)
    points = np.argwhere(marked)
    if not 1 <= len(points) <= 10:
        return None
    r, c = np.indices(grid.shape)
    draw = np.zeros_like(marked)
    mapping = {}
    for i, j in points:
        around = grid[max(0, i - 1) : i + 2, max(0, j - 1) : j + 2]
        color = np.bincount(around.ravel()).argmax()
        mapping[color] = grid[i, j]
        draw |= np.abs(r - i) == np.abs(c - j)
    if not all(color in mapping for color in base):
        return None
    out = grid.copy()
    for color in base:
        out[draw & (grid == color)] = mapping[color]
    return out


def _nearest_rings(grid):
    """Partition by closest marker in Manhattan distance. Leave ties empty."""
    points = np.argwhere(grid)
    if not 1 <= len(points) <= 4:
        return None
    delta = np.abs(np.indices(grid.shape)[None, :, :, :] - points[:, :, None, None])
    distances = delta.sum(axis=1)
    closest = distances == distances.min(axis=0)
    rings = delta.max(axis=1) % 2 == 0
    colors = grid[grid != 0][:, None, None]
    return np.where(closest.sum(0) == 1, (colors * closest * rings).sum(0), 0)


def _middle_column(grid):
    out = np.zeros_like(grid)
    j = grid.shape[1] // 2
    out[:, j] = grid[:, j]
    return out


def _size_class(grid):
    out = np.zeros_like(grid)
    for _, _, _, _, cells in _boxes(grid != 0):
        out[tuple(zip(*cells))] = 2 if len(cells) == 6 else 1
    return out


def _alternating_columns(grid):
    out = grid.copy()
    odd = out[:, ::-2]
    odd[odd != 0] = 3
    return out


def _reach_hub(grid):
    r, c = np.where(grid == 3)
    if not r.size:
        return None
    out = grid.copy()
    for i, j in np.argwhere((grid != 0) & (grid != 3)):
        if i in r:
            dest = c[np.argmin(abs(c - j))]
            out[i, min(j, dest) + 1 : max(j, dest)] = grid[i, j]
        elif j in c:
            dest = r[np.argmin(abs(r - i))]
            out[min(i, dest) + 1 : max(i, dest), j] = grid[i, j]
    return out


def _corner_path(grid):
    a, b = np.argwhere(grid == 8), np.argwhere(grid == 2)
    if len(a) != 1 or len(b) != 1:
        return None
    (i, j), (r, c) = a[0], b[0]
    out = grid.copy()
    out[min(i, r) : max(i, r) + 1, j] = 4
    out[r, min(j, c) : max(j, c) + 1] = 4
    out[grid != 0] = grid[grid != 0]
    return out


def _spill(grid):
    """Fill a frame and continue outward through every gap in its perimeter."""
    i, j = np.nonzero(grid)
    if not i.size:
        return None
    a, b, c, d = i.min(), j.min(), i.max(), j.max()
    out = grid.copy()
    out[a : c + 1, b : d + 1] = 8
    for col in range(b, d + 1):
        if not grid[a, col]:
            out[:a, col] = 8
        if not grid[c, col]:
            out[c + 1 :, col] = 8
    for row in range(a, c + 1):
        if not grid[row, b]:
            out[row, :b] = 8
        if not grid[row, d]:
            out[row, d + 1 :] = 8
    out[grid != 0] = grid[grid != 0]
    return out


def _holes_only(grid):
    return np.where(_holes(grid == 0), 3, 0)


def _attract_to_color(grid):
    if min(grid.shape) < 3:
        return None
    out = grid.copy()
    out[1:-1, 1:-1] = 0
    for i, j in np.argwhere(grid[1:-1, 1:-1]) + 1:
        color = grid[i, j]
        for r, c, dr, dc in (
            (i, 0, 0, 1),
            (i, -1, 0, -1),
            (0, j, 1, 0),
            (-1, j, -1, 0),
        ):
            if grid[r, c] == color:
                out[r + dr, c + dc] = color
                break
    return out


def _bridge(grid):
    """Join rectangles through the overlap of their interior spans."""
    for a in (grid, grid.T):
        pieces = list(_boxes(a != 0))
        if len(pieces) != 2:
            return None
        (_, left, bottom, right, _), (top, l2, _, r2, _) = pieces
        lo, hi = max(left, l2) + 1, min(right, r2) - 1
        if bottom < top and lo < hi:
            out = a.copy()
            out[bottom:top, lo:hi] = 8
            return out if a is grid else out.T


def _absorb_quadrants(grid):
    r, c = np.where(grid == 8)
    if len(r) != 4 or np.ptp(r) != 1 or np.ptp(c) != 1:
        return None
    out = np.zeros_like(grid)
    for i, j in np.argwhere((grid != 0) & (grid != 8)):
        out[r.min() + (i > r.min()), c.min() + (j > c.min())] = grid[i, j]
    return out


def _sidestep(grid):
    """Grow upward, moving right one cell before each obstacle."""
    out = grid.copy()
    for j in np.flatnonzero(grid[-1] == 2):
        for i in range(len(grid) - 1, -1, -1):
            out[i, j] = 2
            if i and grid[i - 1, j] == 5:
                j += 1
                if j >= grid.shape[1]:
                    return None
                out[i, j] = 2
    return out


def _fan(grid):
    r, c = np.nonzero(grid)
    if not r.size or np.ptp(c):
        return None
    i, j = np.indices(grid.shape)
    distance = abs(j - c[0])
    return np.where(distance <= r.max() - i, np.where(distance % 2, 8, 7), 0)


def _halos(grid):
    """Expand markers by half their width and project their shadows downward."""
    out = grid.copy()
    regions = list(_boxes(grid == 9))
    for a, b, c, d, _ in regions:
        out[c:, b:d] = 1
    for a, b, c, d, _ in regions:
        n = (d - b) // 2
        out[max(0, a - n) : c + n, max(0, b - n) : d + n] = 3
    out[grid == 9] = 9
    return out


def _approach(grid):
    a, b = np.argwhere(grid == 3), np.argwhere(grid == 4)
    if len(a) != 1 or len(b) != 1:
        return None
    out = grid.copy()
    out[tuple(a[0])] = 0
    out[tuple(a[0] + np.sign(b[0] - a[0]))] = 3
    return out


_RULES = (
    _copy_panel,
    _row_key,
    _shifted_pattern,
    _continue_columns,
    _panel_lines,
    _bottom_half,
    _stairs,
    _multicolor_rays,
    _nearest_rings,
    _middle_column,
    _size_class,
    _alternating_columns,
    _reach_hub,
    _corner_path,
    _spill,
    _holes_only,
    _attract_to_color,
    _bridge,
    _absorb_quadrants,
    _sidestep,
    _fan,
    _halos,
    _approach,
)


def candidates(demos):
    if not demos or any(x.shape != y.shape for x, y in demos):
        return {}
    return {
        "propagate" + fn.__name__: fn
        for fn in _RULES
        if all(np.array_equal(fn(x), y) for x, y in demos)
    }
