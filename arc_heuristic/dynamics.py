"""Whole-grid actions driven by frames, reference objects and moving markers."""

from itertools import product

import numpy as np

from .induce_objects import _groups
from .objects import _components


def _boxes(mask):
    """Yield half-open bounding boxes and the original cells."""
    for cells in _components(mask, False):
        r, c = np.asarray(cells).T
        yield r.min(), c.min(), r.max() + 1, c.max() + 1, cells


def _boundary(grid, color):
    grid[[0, -1], :] = grid[:, [0, -1]] = color


def _border(grid):
    out = grid.copy()
    _boundary(out, 8)
    return out


def _centerlines(grid):
    out = grid.copy()
    for a, b, c, d, _ in _boxes(grid == 1):
        out[(a + c) // 2, :] = out[:, (b + d) // 2] = 6
    out[grid == 1] = 1
    return out


def _overflow(grid):
    """Fill each open frame and spill the marker color over its top."""
    out = grid.copy()
    for a, b, c, d, _ in _boxes(grid == 1):
        box = out[a:c, b:d]
        markers = np.unique(box[box > 1])
        if not a or len(markers) != 1:
            return None
        box[box == 0] = markers[0]
        out[a - 1, b:d] = markers[0]
    return out


def _square_holes(grid):
    out = grid.copy()
    for a, b, c, d, cells in _boxes(grid == 0):
        if a and b and c < len(grid) and d < grid.shape[1]:
            if c - a == d - b and len(cells) == (c - a) ** 2:
                out[a:c, b:d] = 2
    return out


def _empty_windows(grid):
    if min(grid.shape) < 3:
        return None
    windows = np.lib.stride_tricks.sliding_window_view(grid, (3, 3))
    out = grid.copy()
    for i, j in np.argwhere(~windows.any(axis=(2, 3))):
        if not out[i : i + 3, j : j + 3].any():
            out[i : i + 3, j : j + 3] = 1
    return out


def _repair_lines(grid):
    """Repair a broken frame and any supported internal partitions."""
    r, c = np.nonzero(grid)
    if not r.size:
        return None
    out = grid.copy()
    box = out[r.min() : r.max() + 1, c.min() : c.max() + 1]
    rows = np.count_nonzero(box, axis=1) > 3
    cols = np.count_nonzero(box, axis=0) > 3
    box[(rows[:, None] | cols[None, :]) & (box == 0)] = 2
    return out


def _double_frame(grid):
    out = grid.copy()
    for a, b, c, d, _ in _boxes(grid == 6):
        if not a or not b or c == len(grid) or d == grid.shape[1]:
            return None
        _boundary(out[a - 1 : c + 1, b - 1 : d + 1], 3)
        box = out[a:c, b:d]
        box[box != 6] = 4
    return out


def _box_gaps(grid):
    out = grid.copy()
    for cells in _groups(grid, "diagonal"):
        i, j = np.asarray(cells).T
        box = out[i.min() : i.max() + 1, j.min() : j.max() + 1]
        box[box == 0] = 7
    return out


def _interior_by_size(grid):
    boxes = sorted(_boxes(grid != 0), key=lambda b: len(b[-1]))
    out = grid.copy()
    if len(boxes) != 2:
        return None
    for rank, (a, b, c, d, _) in enumerate(boxes, 1):
        out[a + 1 : c - 1, b + 1 : d - 1] = rank
    return out


def _concentric(grid):
    points = np.argwhere(grid)
    if len(points) != 3:
        return None
    center = points[1]
    step = abs(center[0] - points[0, 0])
    if not step or not np.array_equal(2 * center, points[0] + points[2]):
        return None
    r, c = np.indices(grid.shape)
    rings = np.maximum(abs(r - center[0]), abs(c - center[1])) % step == 0
    return np.where(rings, grid[tuple(center)], 0)


def _intersection(grid):
    out = grid.copy()
    for i in np.flatnonzero(grid.all(axis=1)):
        for j in np.flatnonzero(grid.all(axis=0)):
            out[max(i - 1, 0) : i + 2, max(j - 1, 0) : j + 2] = 4
            out[i, j] = grid[i, j]
    return out


def _opposite_edges(grid):
    """Discard noise, connecting like-colored endpoints on opposite edges."""
    out = np.zeros_like(grid)
    colors, counts = np.unique(grid[grid != 0], return_counts=True)
    if not len(colors):
        return None
    color = colors[counts.argmin()]
    for a, b in ((grid, out), (grid.T, out.T)):
        for row in np.flatnonzero((a[:, 0] == color) & (a[:, -1] == color)):
            b[row] = a[row, 0]
    return out


def _palette_code(grid):
    out = np.zeros_like(grid)
    n = np.unique(grid).size
    if n == 1:
        out[0] = 5
    elif n in (2, 3):
        np.fill_diagonal(out if n == 2 else out[:, ::-1], 5)
    return out


def _panel_colors(grid):
    out = grid.copy()
    for a, b, c, d, _ in _boxes(grid != 5):
        color = grid[a:c, b:d].max()
        if color > 4:
            return None
        out[a:c, b:d] = color + 5
    return out


def _panel_address(grid):
    """Move the marked panel to the address encoded by its marker's position."""
    points = np.argwhere(grid == 4)
    if len(points) != 1:
        return None
    i, j = points[0]
    boxes = list(_boxes(grid != 5))
    out = np.where(grid == 5, 5, 0)
    for a, b, c, d, _ in boxes:
        if a <= i < c and b <= j < d:
            n = d - b
            if len(boxes) != (c - a) * n:
                return None
            u, v, w, z, _ = boxes[(i - a) * n + j - b]
            if (w - u, z - v) == (c - a, d - b):
                out[u:w, v:z] = grid[a:c, b:d]
                return out


def _band(grid, color):
    for axis in (0, 1):
        a = grid.swapaxes(0, axis)
        rows = np.flatnonzero((a == color).all(axis=1))
        if rows.size:
            return a, axis, rows[0], rows[-1] + 1


def _adhere(grid):
    band = _band(grid, 5)
    if not band:
        return None
    a, axis, start, stop = band
    above = np.count_nonzero(a[:start], axis=0)
    below = np.count_nonzero(a[stop:], axis=0)
    r = np.arange(len(a))[:, None]
    return np.where((start - above <= r) & (r < stop + below), 5, 0).swapaxes(0, axis)


def _push_to_band(grid):
    band = _band(grid, 2)
    if not band:
        return None
    a, axis, start, stop = band
    r, c = np.where(a == 3)
    if not r.size:
        return None
    out = np.where(a == 2, 2, 0)
    offset = start - 1 - r.max() if r.max() < start else stop - r.min()
    r = r + offset
    line = r.min() - 1 if r.max() < start else r.max() + 1
    if not 0 <= line < len(a) or r.min() < 0 or r.max() >= len(a):
        return None
    out[r, c] = 3
    out[line] = 8
    return out.swapaxes(0, axis)


def _lift(grid):
    out = np.zeros_like(grid)
    for a, b, c, d, _ in _boxes(grid != 0):
        if a < c - a:
            return None
        out[2 * a - c : a, b:d] = grid[a:c, b:d]
    return out


def _slide_frame(grid):
    out = np.where(grid == 2, 0, grid)
    r, c = np.nonzero(grid == 2)
    if not r.size:
        return None
    horizontal = np.ptp(np.where(grid == 3)[1]) if np.any(grid == 3) else 0
    if horizontal:
        c += 2
    else:
        r += 2
    if r.max() >= len(grid) or c.max() >= grid.shape[1]:
        return None
    out[r, c] = 2
    return out


def _fold(grid):
    """Reflect the free pieces through their nearest enclosing bracket."""
    walls = list(_boxes(grid == 2))
    if len(walls) != 2:
        return None
    axis = int(walls[0][0] == walls[1][0])
    a = grid.swapaxes(0, axis)
    limits = np.nonzero(a == 2)[0]
    r, c = np.nonzero(a == 5)
    r = 2 * np.where(r < limits.min(), limits.min(), limits.max()) - r
    if np.any((r < 0) | (r >= len(a))):
        return None
    out = np.where(a == 5, 0, a)
    out[r, c] = 5
    return out.swapaxes(0, axis)


def _fit_notches(grid):
    """Match each ceiling notch to the top silhouette of one free piece."""
    out = np.where(grid == 5, 0, grid)
    rows = np.nonzero(grid == 2)[0]
    pieces = list(_boxes(grid == 5))
    if not rows.size or not pieces:
        return None
    top = out[: rows.max() + 1]
    for a, b, _, _, gap in _boxes(top == 0):
        for piece in pieces:
            u, _, _, _, cells = piece
            r, c = np.asarray(cells).T
            r = r - u + a
            c = c - c[r < len(top)].min() + b
            if r.max() >= len(grid) or c.min() < 0 or c.max() >= grid.shape[1]:
                continue
            if set(zip(r[r < len(top)], c[r < len(top)])) == set(gap):
                out[r, c] = 1
                pieces.remove(piece)
                break
        else:
            return None
    return out if not pieces else None


def _offset_lines(grid):
    out = grid.copy()
    walls = list(_boxes(grid == 2))
    if len(walls) != 2:
        return None
    offset = walls[1][0] - walls[0][0]
    for r, c in np.argwhere(grid == 8):
        j = np.flatnonzero(grid[r] == 2)
        if len(j) != 1:
            return None
        out[r, min(j[0], c) + 1 : max(j[0], c)] = 8
        out[r, c] = 4
        if r + offset >= len(grid):
            return None
        target = out[r + offset]
        target[target == 0] = 8
    return out


def _reflect_axes(grid):
    """Find the symmetric hub and mirror all other colors about its center."""
    out = grid.copy()
    for color in np.unique(grid[grid != 0]):
        mask = grid == color
        r, c = np.nonzero(mask)
        box = mask[r.min() : r.max() + 1, c.min() : c.max() + 1]
        if min(box.shape) < 2 or not np.array_equal(box, box[::-1, ::-1]):
            continue
        i, j = np.nonzero((grid != 0) & ~mask)
        for u, v in product((i, r.min() + r.max() - i), (j, c.min() + c.max() - j)):
            if np.any((u < 0) | (v < 0) | (u >= len(grid)) | (v >= grid.shape[1])):
                break
            out[u, v] = grid[i, j]
        else:
            return out


def _bounce(grid):
    band = _band(grid, 2)
    if not band:
        return None
    a, axis, _, _ = band
    r, c = np.nonzero(a == 8)
    if len(r) < 2 or np.ptp(c) != np.ptp(r):
        return None
    if c[0] in (0, a.shape[1] - 1):
        r, c = r[::-1], c[::-1]
    i, j = r[0], c[0]
    di, dj = np.sign(i - r[1]), np.sign(j - c[1])
    if not di or not dj:
        return None
    out = a.copy()
    while 0 <= j + dj < a.shape[1] and 0 <= i + di < len(a):
        if a[i + di, j + dj] == 2:
            di = -di
        i, j = i + di, j + dj
        if not 0 <= i < len(a):
            break
        out[i, j] = 3
    return out.swapaxes(0, axis)


def _slanted_rays(grid):
    out = grid.copy()
    for color, direction in ((1, -1), (2, 1)):
        r, c = np.nonzero(grid == color)
        if not r.size:
            return None
        i, j = (r.min(), c.min()) if direction < 0 else (r.max(), c.max())
        while 0 <= i < len(grid) and 0 <= j < grid.shape[1]:
            out[i, j] = color
            i, j = i + direction, j + direction
    return out


def _elbow_rays(grid):
    out = grid.copy()
    for a, b, c, d, cells in _boxes(grid != 0):
        if c - a != 2 or d - b != 2 or len(cells) != 3:
            return None
        i, j = np.argwhere(grid[a:c, b:d] == 0)[0]
        di, dj = 2 * i - 1, 2 * j - 1
        i, j = a + i + di, b + j + dj
        while 0 <= i < len(grid) and 0 <= j < grid.shape[1]:
            out[i, j] = grid[cells[0]]
            i, j = i + di, j + dj
    return out


def _roof(grid):
    out = grid.copy()
    for a, b, c, d, cells in _boxes(grid != 0):
        if len(cells) < 4 or d - b <= 2:
            continue
        color = grid[cells[0]]
        for j in range(b, d):
            rows = np.flatnonzero(grid[:, j] == color)
            if not len(rows):
                continue
            start = rows[-1] + 1
            markers = np.flatnonzero(grid[start:, j])
            if len(markers):
                out[start:, j] = grid[start + markers[0], j]
        return out


def _restore_crosses(grid):
    """Complete crosses hidden by nonzero clutter, largest support first."""
    if np.count_nonzero(grid == 2) < 3 or not np.any(grid == 5):
        return None
    best = None
    for radius in (2, 3):
        out = grid.copy()
        remaining = grid == 2
        steps = np.arange(-radius, radius + 1)
        zeros = np.zeros_like(steps)
        di, dj = np.r_[steps, zeros], np.r_[zeros, steps]
        possible = []
        for i, j in np.argwhere(grid != 0):
            r, c = i + di, j + dj
            inside = (0 <= r) & (r < len(grid)) & (0 <= c) & (c < grid.shape[1])
            r, c = r[inside], c[inside]
            if np.all(grid[r, c]):
                coords = set(zip(r.tolist(), c.tolist()))
                hits = {p for p in coords if remaining[p]}
                if len(hits) >= 3:
                    possible.append((len(hits), coords, hits))
        for _, coords, hits in sorted(possible, key=lambda item: -item[0]):
            if not all(remaining[p] for p in hits):
                continue
            for p in coords:
                if grid[p] == 5:
                    out[p] = 8
                remaining[p] = False
        misses = remaining.sum()
        if best is None or misses < best[0]:
            best = misses, out
    return best[1]


def _copy_stamps(grid):
    """Complete scaled copies of a reference using its repeated colored anchors."""
    bg = np.bincount(grid.ravel()).argmax()
    parts = list(_boxes(grid != bg))
    source = [box for box in parts if len({grid[p] for p in box[-1]}) >= 2]
    if not source:
        return None
    # A reference may itself be connected only diagonally.
    y, x = np.asarray([p for box in source for p in box[-1]]).T
    stamp = grid[y.min() : y.max() + 1, x.min() : x.max() + 1]
    anchors = [box for box in parts if box not in source]
    if not anchors or len(anchors) > 20:
        return None
    marker_colors = {grid[box[-1][0]] for box in anchors}
    ink = set(stamp.flat) - marker_colors - {bg}
    if len(ink) != 1:
        return None
    ink = ink.pop()
    out = grid.copy()
    for i, j, u, v, coords in anchors:
        size = u - i
        if v - j != size or len(coords) != size**2:
            return None
        color = grid[i, j]
        for k in range(4):
            tile = np.rot90(stamp, k)
            for r, s in np.argwhere(tile == color):
                rows, cols = np.nonzero((tile != bg) & (tile != ink))
                top, left = i - r * size, j - s * size
                if not all(
                    0 <= top + y * size < len(grid)
                    and 0 <= left + x * size < grid.shape[1]
                    and np.all(
                        grid[
                            top + y * size : top + (y + 1) * size,
                            left + x * size : left + (x + 1) * size,
                        ]
                        == tile[y, x]
                    )
                    for y, x in zip(rows, cols)
                ):
                    continue
                zoom = tile.repeat(size, 0).repeat(size, 1)
                y, x = np.where(zoom == ink)
                y, x = y + top, x + left
                inside = (y >= 0) & (x >= 0) & (y < len(grid)) & (x < grid.shape[1])
                out[y[inside], x[inside]] = ink
                break
            else:
                continue
            break
        else:
            return None
    return out


def _paint_pairs(grid):
    """Rebuild a two-color template at adjacent marker pairs, adapting the paint."""
    parts = list(_boxes(grid != 0))
    if not 2 <= len(parts) <= 12:
        return None
    source = [
        box for box in parts if len(box[-1]) < (box[2] - box[0]) * (box[3] - box[1])
    ]
    if len(source) != 1:
        return None
    a, b, c, d, cells = source[0]
    tile = grid[a:c, b:d]
    colors, counts = np.unique(tile[tile != 0], return_counts=True)
    if len(colors) != 2 or counts.min() != 1:
        return None
    anchor, paint = colors[counts.argmin()], colors[counts.argmax()]
    out = grid.copy()
    for i, j, u, v, region in parts:
        if region == cells:
            continue
        patch = grid[i:u, j:v]
        size = min(patch.shape)
        if max(patch.shape) != size * 2 or not np.any(patch == anchor):
            return None
        others = patch[patch != anchor]
        if not len(others):
            return None
        delta = np.sign(
            np.argwhere(patch != anchor).mean(0) - np.argwhere(patch == anchor).mean(0)
        )
        for k in range(4):
            stamp = np.rot90(tile, k)
            point = np.argwhere(stamp == anchor)[0]
            neighbor = point + delta.astype(int)
            if (
                not np.all((neighbor >= 0) & (neighbor < stamp.shape))
                or stamp[tuple(neighbor)] != paint
            ):
                continue
            y, x = np.nonzero(stamp.repeat(size, 0).repeat(size, 1) == paint)
            origin = (
                np.array([i, j]) + np.argwhere(patch == anchor).min(0) - point * size
            )
            y, x = y + origin[0], x + origin[1]
            if np.any((y < 0) | (x < 0) | (y >= len(grid)) | (x >= grid.shape[1])):
                continue
            out[y, x] = others[0]
            break
        else:
            return None
    return out


_RULES = (
    _border,
    _centerlines,
    _overflow,
    _square_holes,
    _empty_windows,
    _repair_lines,
    _double_frame,
    _box_gaps,
    _interior_by_size,
    _concentric,
    _intersection,
    _opposite_edges,
    _palette_code,
    _panel_colors,
    _panel_address,
    _adhere,
    _push_to_band,
    _lift,
    _slide_frame,
    _fold,
    _fit_notches,
    _offset_lines,
    _reflect_axes,
    _bounce,
    _slanted_rays,
    _elbow_rays,
    _roof,
    _restore_crosses,
    _copy_stamps,
    _paint_pairs,
)


def candidates(demos):
    if not demos or any(x.shape != y.shape for x, y in demos):
        return {}
    return {
        "dynamics" + fn.__name__: fn
        for fn in _RULES
        if all(np.array_equal(fn(x), y) for x, y in demos)
    }
