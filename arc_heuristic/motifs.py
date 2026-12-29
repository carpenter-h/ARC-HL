"""Shape completion, periodic patterns, and marker-directed transformations."""

from itertools import product

import numpy as np

from .objects import _components, crop_foreground


def _periodic(g):
    """Fit the smallest repeating rectangular tile with no conflicting evidence."""
    if not np.any(g == 0) or not g.any():
        return
    h, w = g.shape
    r, c = np.nonzero(g)
    n = len(set(g.flat) - {0})
    phase = (r + c) % n
    pattern = np.zeros(n, int)
    pattern[phase] = g[r, c]
    if pattern.all() and np.array_equal(pattern[phase], g[r, c]):
        return pattern[np.indices(g.shape).sum(0) % n]
    for a in range(1, h + 1):
        for b in range(1, w + 1):
            if a * b > len(r):
                break
            tile = np.zeros((a, b), int)
            tile[r % a, c % b] = g[r, c]
            if tile.all() and np.array_equal(tile[r % a, c % b], g[r, c]):
                return np.tile(tile, (h // a + 1, w // b + 1))[:h, :w]


def _lines(g):
    """Connect aligned cells even across grid dividers, leaving dividers intact."""
    out = g.copy()
    dividers = {row[0] for row in g if (row == row[0]).all()}
    for color in set(g.flat) - {0} - dividers:
        for src, dst in ((g, out), (g.T, out.T)):
            for row, target in zip(src, dst):
                points = np.flatnonzero(row == color)
                if len(points) >= 2:
                    area = slice(points[0], points[-1] + 1)
                    target[area][row[area] == 0] = color
    return out


def _panel_key(g):
    h, w = g.shape
    if (h + 1) % 3 or (w + 1) % 3 or min(h, w) < 5:
        return
    a, b = (h + 1) // 3, (w + 1) // 3
    panels = [
        (slice(i, i + a - 1), slice(j, j + b - 1))
        for i in range(0, h, a)
        for j in range(0, w, b)
    ]
    if a != 4 or b != 4:
        return
    # Find the one panel lacking a color present in all other panels.
    for color in sorted(set(g.flat) - {0}):
        missing = [p for p in panels if color not in g[p]]
        if len(missing) == 1:
            out = g.copy()
            for p, value in zip(panels, g[missing[0]].flat):
                out[p] = value
            return out


def _toward(g):
    moving = np.argwhere(g == 2)
    target = np.argwhere(g == 8)
    if not len(moving) or not len(target):
        return
    for axis in (0, 1):
        if not set(moving[:, 1 - axis]) & set(target[:, 1 - axis]):
            continue
        direction = np.sign(target[0, axis] - moving[0, axis])
        if not direction:
            continue
        out = g.copy()
        out[g == 2] = 0
        for _ in range(g.shape[axis]):
            moving[:, axis] += direction
            if (moving < 0).any() or (moving >= g.shape).any():
                break
            if (out[tuple(moving.T)] == 8).any():
                moving[:, axis] -= direction
                out[tuple(moving.T)] = 2
                return out


def _stripe(g):
    pts = np.argwhere(g)
    if len(pts) != 2:
        return
    axis = np.argmax(g.shape)
    view = g if axis == 0 else g.T
    a, b = sorted(pts[:, axis])
    if a == b:
        return
    out = np.zeros_like(view)
    for r in range(a, len(view), b - a):
        marker = view[a if ((r - a) // (b - a)) % 2 == 0 else b]
        out[r] = marker[marker != 0][0]
    return out if axis == 0 else out.T


def _move_to_lines(g):
    for src in (g, g.T):
        bars = {
            row[0]: i for i, row in enumerate(src) if row[0] and (row == row[0]).all()
        }
        if not bars:
            continue
        out = np.zeros_like(src)
        for color, center in bars.items():
            out[center] = color
            r, c = np.where(src == color)
            out[center + np.sign(r - center), c] = color
        return out if src is g else out.T


def _color_axes(g):
    out = g.copy()
    for color in (2, 1, 3):
        r, c = np.where(g == color)
        if color == 2:
            out[:, c] = color
        else:
            out[r, :] = color
    return out


def _double_frame(g):
    points = np.argwhere(g)
    if len(points) != 2:
        return
    out = g.copy()
    for half, (r, c) in zip(np.array_split(out, 2), points):
        out[r] = half[:, [0, -1]] = g[r, c]
    out[0] = out[0, 0]
    out[-1] = out[-1, 0]
    return out


def _offsets(g):
    out = g.copy()
    for color, paint, diag in ((1, 7, False), (2, 4, True)):
        r, c = np.where(g == color)
        for i, j in product(range(-1, 2), repeat=2):
            if (abs(i) + abs(j)) == 1 + diag:
                a, b = r + i, c + j
                valid = (a >= 0) & (b >= 0) & (a < len(g)) & (b < g.shape[1])
                out[a[valid], b[valid]] = paint
    out[g != 0] = g[g != 0]
    return out


def _star(g):
    out = g.copy()
    for r, c in np.argwhere(g):
        if min(r, c) < 1 or r + 1 >= len(g) or c + 1 >= g.shape[1]:
            continue
        around = g[[r - 1, r + 1, r, r], [c, c, c - 1, c + 1]]
        if not around[0] or not (around == around[0]).all() or around[0] == g[r, c]:
            continue
        for i, j in product(range(-2, 3), repeat=2):
            if 0 <= r + i < len(g) and 0 <= c + j < g.shape[1]:
                if abs(i) == abs(j):
                    out[r + i, c + j] = g[r, c]
                elif not i * j:
                    out[r + i, c + j] = around[0]
    return out


def _rotations(g):
    tile = crop_foreground(g)
    if tile is None or tile.shape[0] != tile.shape[1]:
        return
    acc = tile.copy()
    for k in range(1, 4):
        rotated = np.rot90(tile, k)
        if np.any((acc != 0) & (rotated != 0) & (acc != rotated)):
            return
        acc = np.maximum(acc, rotated)
    out = g.copy()
    r, c = np.argwhere(g).min(0)
    out[r : r + len(acc), c : c + len(acc)] = acc
    return out


def _half_turn(g):
    if set(g.flat) != {0, 1}:
        return
    points = np.argwhere(g)
    axis = points[:, 0].min() + points[:, 0].max()
    options = []
    for col in range(points[:, 1].max(), g.shape[1] + points[:, 1].min()):
        other = (axis, col) - points
        out = g.copy()
        out[tuple(other.T)] = 2
        out[g != 0] = 1
        options.append((np.count_nonzero(out == 2), out))
    return min(options, key=lambda x: x[0])[1]


def _tile_cover(g):
    """Exact cover by squares and straight trominoes."""
    if not g.any() or len(set(g.flat) - {0}) != 1 or np.count_nonzero(g) > 80:
        return
    board = g.copy()
    shapes = [
        (8, ((0, 0), (0, 1), (1, 0), (1, 1))),
        (2, ((0, 0), (0, 1), (0, 2))),
        (2, ((0, 0), (1, 0), (2, 0))),
    ]

    def fill(left):
        if not left:
            return True
        r, c = min(left)
        for color, shape in shapes:
            piece = {(r + i, c + j) for i, j in shape}
            if piece <= left and fill(left - piece):
                board[tuple(zip(*piece))] = color
                return True
        return False

    if fill(set(zip(*np.nonzero(g)))):
        return board


def _propagate(g):
    """Repeat a prototype in directions indicated by fragments of it."""
    colors = set(g.flat) - {0}
    if len(colors) < 2:
        return
    source = max(colors, key=lambda col: np.count_nonzero(g == col))
    points = np.argwhere(g == source)
    lo, hi = points.min(0), points.max(0)
    step = hi - lo + 2
    out = g.copy()
    for color in colors - {source}:
        markers = np.argwhere(g == color)
        directions = (markers > hi).astype(int) - (markers < lo)
        for direction in np.unique(directions, axis=0):
            if not direction.any():
                return
            for n in range(1, max(g.shape)):
                shifted = points + n * step * direction
                valid = shifted[((shifted >= 0) & (shifted < g.shape)).all(axis=1)]
                if not len(valid):
                    break
                out[tuple(valid.T)] = color
    return out


def _register(g):
    """Transfer a multicolor shape by matching its colored anchors under D4."""
    regions = [r for r in _components(g, False) if len(r) > 3]
    if not regions or len(regions) > 5:
        return
    out = g.copy()
    for cells in regions:
        out[tuple(zip(*cells))] = 0
    for cells in regions:
        values = g[tuple(zip(*cells))]
        anchors = [c for c in set(values) if (values == c).sum() == 1]
        if len(anchors) < 2:
            return
        offsets = np.array(cells) - np.array(cells[values.tolist().index(anchors[0])])
        match = None
        for center in np.argwhere(out == anchors[0]):
            for a, b, rev in product((1, -1), (1, -1), (False, True)):
                coords = center + (a, b) * (offsets[:, ::-1] if rev else offsets)
                if ((coords < 0) | (coords >= g.shape)).any():
                    continue
                hits = out[tuple(coords.T)]
                if np.array_equal(hits, np.where(np.isin(values, anchors), values, 0)):
                    match = coords
        if match is None:
            return
        out[tuple(match.T)] = values
    return out


RULES = (
    _periodic,
    _lines,
    _panel_key,
    _toward,
    _stripe,
    _move_to_lines,
    _color_axes,
    _double_frame,
    _offsets,
    _star,
    _rotations,
    _half_turn,
    _tile_cover,
    _propagate,
    _register,
)


def candidates(demos):
    if any(x.shape != y.shape for x, y in demos):
        return {}
    return {
        "motif" + fn.__name__: fn
        for fn in RULES
        if all(np.array_equal(fn(x), y) for x, y in demos)
    }
