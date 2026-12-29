"""Shape-changing rules for sequences, tiles, frames and sparse markers."""

from functools import partial

import numpy as np

from . import fit_color, fit_draw


def _histogram(grid):
    colors, counts = np.unique(grid[grid != 0], return_counts=True)
    if not len(colors) or max(counts) > 30:
        return None
    order = np.argsort(-counts, kind="stable")
    rows = np.arange(max(counts))[:, None]
    return np.where(rows < counts[order], colors[order], 0)


def _pack(grid):
    cells = grid[grid != 0]
    if 0 < cells.size <= 30:
        return cells[None, :]


def _extend(grid, axis, mode):
    """Infer the shortest row period, allowing a constant sideways drift."""
    a = grid.swapaxes(0, axis)
    h, w = a.shape
    n = {"square": w, "double": 2 * h, "plus_width": h + w}[mode]
    if not h < n <= 30:
        return None
    for period in range(1, h):
        first, rest = a[:-period], a[period:]
        if np.array_equal(first, rest):
            return a[np.arange(n) % period].swapaxes(0, axis)
        # A translated repeat must preserve the foreground without wraparound.
        r, c = np.nonzero(first)
        rr, cc = np.nonzero(rest)
        if not c.size or not np.array_equal(r, rr):
            continue
        shift = cc[0] - c[0]
        if not np.all(cc - c == shift) or not np.array_equal(first[r, c], rest[rr, cc]):
            continue
        result = np.zeros((n, w), dtype=a.dtype)
        result[:h] = a
        for i in range(h, n):
            cols = np.flatnonzero(result[i - period])
            cols = cols[(cols + shift >= 0) & (cols + shift < w)]
            result[i, cols + shift] = result[i - period, cols]
        return result.swapaxes(0, axis)


def _reflect(grid, axis):
    """Continue through four alternating passes, sharing the endpoint rows."""
    h = grid.shape[axis]
    if h < 2 or 4 * (h - 1) + 1 > 30:
        return None
    indices = np.arange(4 * (h - 1) + 1) % (2 * (h - 1))
    return grid.take(np.minimum(indices, 2 * (h - 1) - indices), axis=axis)


def _grow_bar(grid):
    if grid.shape[0] != 1 or grid.shape[1] < 2 or not grid[0, 0]:
        return None
    w = grid.shape[1]
    i, j = np.indices((w // 2, w))
    return np.where(j < np.count_nonzero(grid) + i, grid[0, 0], 0)


def _edge_pad(grid):
    if max(grid.shape) > 28:
        return None
    out = np.pad(grid, 1, mode="edge")
    out[np.ix_([0, -1], [0, -1])] = 0
    return out


def _corner_rings(grid):
    """Concentric L-shaped rings repeat the nonempty diagonal sequence."""
    h, w = grid.shape
    colors = grid.diagonal()
    colors = colors[colors != 0]
    if h != w or h > 15 or not colors.size:
        return None
    i, j = np.indices((2 * h, 2 * w))
    return colors[np.maximum(i, j) % colors.size]


def _block_zoom(grid):
    """Pool each 2x2 cell block by its marker, then double the whole canvas."""
    h, w = grid.shape
    if h % 2 or w % 2 or max(h, w) > 15:
        return None
    blocks = grid.reshape(h // 2, 2, w // 2, 2)
    marker = blocks.max(axis=(1, 3))
    if np.any((blocks != 0) & (blocks != marker[:, None, :, None])):
        return None
    return marker.repeat(4, 0).repeat(4, 1)


def _diagonals(grid, strip=False):
    """Project rays from a strip along the rising diagonal, or a grid down-right."""
    h, w = grid.shape
    if strip:
        n = w * np.count_nonzero(grid)
        if h != 1 or not 0 < n <= 30:
            return None
        shape = (n, n)
    else:
        if max(h, w) > 15:
            return None
        shape = (2 * h, 2 * w)
    out = np.zeros(shape, dtype=grid.dtype)
    for i, j in zip(*np.nonzero(grid)):
        if strip:
            k = np.arange(n - j)
            out[n - 1 - k, j + k] = grid[i, j]
        else:
            k = np.arange(min(2 * h - i, 2 * w - j))
            out[i + k, j + k] = grid[i, j]
    return out


def _frame_zoom(grid, ink):
    """Enlarge by palette size. Project the inner rectangle's corners to the frame."""
    scale = len(set(grid.flat) - {0})
    if not scale or max(grid.shape) * scale > 30:
        return None
    out = grid.repeat(scale, 0).repeat(scale, 1)
    r, c = np.nonzero(out[:-scale, :-scale])
    if not r.size:
        return None
    h, w = out.shape
    for i, di in ((r.min(), -1), (r.max(), 1)):
        for j, dj in ((c.min(), -1), (c.max(), 1)):
            y, x = i + di, j + dj
            while 0 <= y < h and 0 <= x < w and not out[y, x]:
                out[y, x] = ink
                y, x = y + di, x + dj
    return out


def _corner_blocks(grid):
    """A square at a corner points to a second square via its odd-colored cell."""
    h, w = grid.shape
    if h != w or h * h > 30:
        return None
    colors, counts = np.unique(grid[grid != 0], return_counts=True)
    if len(colors) != 2 or min(counts) != 1:
        return None
    r, c = np.nonzero(grid)
    side = int(np.sqrt(len(r)))
    if side < 2 or side**2 != len(r) or np.ptp(r) != np.ptp(c) or np.ptp(r) != side - 1:
        return None
    corner = np.array([r.min(), c.min()])
    marker = np.argwhere(grid == colors[counts.argmin()])[0]
    if not np.isin(marker - corner, [0, side - 1]).all():
        return None
    direction = 2 * (marker - corner) // (side - 1) - 1
    if not np.array_equal(corner, np.where(direction > 0, 0, h - side)):
        return None
    n, size = h * h, h * h // 2
    out = np.zeros((n, n), dtype=grid.dtype)
    for step in range(2):
        i, j = np.where(direction > 0, 0, n - size) + step * size * direction
        out[i : i + size, j : j + size] = colors[counts.argmax()]
    return out


def _then(grid, first, second):
    mid = first(grid)
    return None if mid is None else second(mid)


def _tile(grid):
    if max(grid.shape) <= 15:
        return np.tile(grid, (2, 2))


def candidates(demos):
    """Return only operations that reproduce every demonstration."""
    if not demos or all(x.shape == y.shape for x, y in demos):
        return {}
    rules = {"pack": _pack, "histogram": _histogram}
    if all(a.shape[0] <= b.shape[0] and a.shape[1] <= b.shape[1] for a, b in demos):
        rules.update(
            edge_pad=_edge_pad,
            corner_rings=_corner_rings,
            corner_blocks=_corner_blocks,
            block_zoom=_block_zoom,
            grow_bar=_grow_bar,
            diagonals=_diagonals,
            strip_diagonals=partial(_diagonals, strip=True),
        )
        added = set.intersection(*(set(b.flat) - set(a.flat) - {0} for a, b in demos))
        for ink in sorted(added):
            rules[f"frame_zoom_{ink}"] = partial(_frame_zoom, ink=ink)
        for axis in (0, 1):
            rules[f"reflect_{axis}"] = partial(_reflect, axis=axis)
            if all(a.shape[1 - axis] == b.shape[1 - axis] for a, b in demos):
                for mode in ("double", "square", "plus_width"):
                    rules[f"extend_{axis}_{mode}"] = partial(
                        _extend, axis=axis, mode=mode
                    )
        rules["tile"] = _tile
    fits = {}
    for name, rule in rules.items():
        pairs = [(rule(x), y) for x, y in demos]
        if not all(a is not None and a.shape == b.shape for a, b in pairs):
            continue
        if all(np.array_equal(a, b) for a, b in pairs):
            fits[f"spatial_{name}"] = rule
        elif name == "tile" or name.startswith("extend_"):
            family = fit_draw if name == "tile" else fit_color
            for tail, operation in family.candidates(pairs).items():
                fits[f"spatial_{name}_{tail}"] = partial(
                    _then, first=rule, second=operation
                )
    return fits
