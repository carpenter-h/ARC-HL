"""Rules for alignment, ray drawing, and completing groups of markers."""

import numpy as np
from .objects import _components


def _align(g):
    if 1 not in g:
        return
    start = np.where(g == 1)[0].min()
    out = np.zeros_like(g)
    for color in set(g.flat) - {0}:
        r, c = np.where(g == color)
        rr = r - r.min() + start
        if rr.max() >= len(g):
            return
        out[rr, c] = color
    return out


def _panels(g, vote):
    rows = np.flatnonzero((g == g[:, :1]).all(1) & (g[:, 0] != 0))
    if g.shape[0] != g.shape[1] or not len(rows):
        return
    step = rows[0] + 1
    if step < 2 or (len(g) + 1) % step or not (g[:, rows] == g[rows[0], 0]).all():
        return
    out = g.copy()
    cells = [
        out[r : r + step - 1, c : c + step - 1]
        for r in range(0, len(g), step)
        for c in range(0, len(g), step)
    ]
    if vote:
        n = max(map(np.count_nonzero, cells))
        for cell in cells:
            cell[:] = cell.max() if np.count_nonzero(cell) == n else 0
    else:
        mask = np.any(cells, axis=0)
        for cell in cells:
            cell[(cell == 0) & mask] = g[rows[0], 0]
    return out


def _corner_rays(g):
    pts = np.argwhere(g)
    if len(pts) != 4 or not (np.ptp(pts, axis=0) == 1).all() or 2 not in g:
        return
    out = g.copy()
    paint = g[(g != 0) & (g != 2)]
    if not paint.size:
        return
    for corner in np.argwhere(g == 2):
        sign = 2 * (corner - pts.min(0)) - 1
        for k in range(max(g.shape)):
            coords = pts + k * sign
            valid = ((coords >= 0) & (coords < g.shape)).all(1)
            out[tuple(coords[valid].T)] = paint[0]
    return out


def _project(g, inner):
    if inner:
        base, block = 0, 8
    else:
        counts = np.bincount(g.ravel())
        base = counts.argmax()
        counts[base] = 0
        block = counts.argmax()
    if block == base or block not in g:
        return
    out = g.copy()
    for i, j in np.argwhere((g != base) & (g != block)):
        for view, r, c in ((g, i, j), (g.T, j, i)):
            hits = np.flatnonzero(view[r] == block)
            if len(hits):
                dest = out if view is g else out.T
                k = hits[np.argmin(abs(hits - c))]
                if inner:
                    dest[r, k] = g[i, j]
                else:
                    dest[r, min(k, c) + 1 : max(k, c)] = g[i, j]
    return out


def _diagonals(g):
    out = g.copy()
    for color in set(g.flat) - {0}:
        pts = np.argwhere(g == color)
        if len(pts) != 2 or np.ptp(pts[:, 0]) != np.ptp(pts[:, 1]):
            return
        path = pts[0] + np.arange(len(g))[: pts[1, 0] - pts[0, 0] + 1, None] * np.sign(
            pts[1] - pts[0]
        )
        out[tuple(path.T)] = color
    return out


def _corner_pairs(g):
    if set(g.flat) != {0, 3}:
        return
    out = g.copy()
    parts = [np.array(cells) for cells in _components(g, True)]
    for a in parts:
        for b in parts:
            d = b.min(0) - a.min(0)
            if (abs(d) == np.ptp(a, axis=0) + 1).all():
                points = a + d * (-1, 2)
                for r, c in points:
                    if 0 <= r < len(g) and 0 <= c < g.shape[1]:
                        out[r, c] = 8
    return out


def _intersections(g):
    out = g.copy()
    out[np.ix_(g[:, -1] != 0, g[0] != 0)] = 2
    return out


def _fill_cutouts(g):
    if 5 not in g:
        return
    out = g.copy()

    def key(cells):
        origin = min(cells)
        return tuple(sorted((r - origin[0], c - origin[1]) for r, c in cells))

    shapes = {key(piece): piece for piece in _components(np.where(g == 5, 0, g), True)}
    for hole in _components(g == 0, False):
        if any(r in (0, len(g) - 1) or c in (0, g.shape[1] - 1) for r, c in hole):
            continue
        piece = shapes.get(key(hole))
        if piece is None:
            continue
        out[tuple(zip(*hole))] = g[piece[0]]
        out[tuple(zip(*piece))] = 0
    return out


def _crosses(g):
    out = g.copy()
    if np.count_nonzero(g) > 15:
        return
    for r, c in np.argwhere(g):
        out[r, :] = out[:, c] = g[r, c]
    for r, c in np.argwhere(g):
        for i, j in np.argwhere(g):
            if g[r, c] != g[i, j]:
                out[r, j] = 2
    return out


def _arrow(g):
    counts = np.bincount(g.ravel())
    dots = np.argwhere((g != 0) & (counts[g] == 1))
    if len(dots) != 1:
        return
    pt = dots[0]
    direction = np.sign(np.argwhere(g).sum(0) - pt * np.count_nonzero(g))
    out = g.copy()
    for k in range(max(g.shape)):
        q = pt + k * direction
        if (q < 0).any() or (q >= g.shape).any():
            break
        if not g[tuple(q)]:
            out[tuple(q)] = g[tuple(pt)]
    return out


def _spiral(g):
    if g.any() or g.shape[0] != g.shape[1]:
        return
    out = g.copy()
    r, c = 0, -1
    for length, (dr, dc) in zip(
        [len(g)] + [k for k in range(len(g) - 1, 0, -2) for _ in range(2)],
        [(0, 1), (1, 0), (0, -1), (-1, 0)] * len(g),
    ):
        for _ in range(length):
            r, c = r + dr, c + dc
            out[r, c] = 3
    return out


def _bridge(g):
    out = g.copy()
    mid = g.shape[1] // 2
    for row in out:
        if row[0] and row[-1]:
            row[:mid], row[mid], row[mid + 1 :] = row[0], 5, row[-1]
    return out


def _mirror(g):
    edge = np.argwhere(g == 2)
    pts = np.argwhere((g != 0) & (g != 2))
    if not len(edge) or not len(pts):
        return
    axis = np.argmin(np.ptp(edge, axis=0))
    boundary = edge[0, axis]
    other = pts.copy()
    other[:, axis] = 2 * boundary + np.sign(pts[0, axis] - boundary) - pts[:, axis]
    if ((other < 0) | (other >= g.shape)).any():
        return
    out = np.full_like(g, 3)
    out[tuple(pts.T)] = out[tuple(other.T)] = g[tuple(pts.T)]
    return out


def _elbow(g):
    green, red = np.argwhere(g == 3), np.argwhere(g == 2)
    if len(green) != 2 or len(red) != 2:
        return
    if green[0, 1] == green[1, 1]:
        rotated = _elbow(g.T)
        return rotated.T if rotated is not None else None
    r, c = green[0]
    a, b = red[0]
    for direction in (1, -1):
        k = c
        while 0 <= k + direction < g.shape[1] and g[r, k + direction] in (0, 3):
            k += direction
        out = g.copy()
        out[r, min(k, c) : max(k, c) + 1] = 3
        out[min(a, r) : max(a, r) + 1, k] = 3
        out[a, min(b, k) : max(b, k) + 1] = 3
        if not np.any((out != g) & (g == 8)):
            out[g == 2] = 2
            return out


def _stencil(g):
    """Extend the long arms of a sparse reference shape through each solid panel."""
    if len(set(g.flat)) < 4 or min(g.shape) < 12:
        return
    bg = g[0, 0]
    regions = list(_components(g != bg, False))
    if not regions:
        return
    source = min(regions, key=len)
    coords = np.array(source)
    center = (coords.min(0) + coords.max(0)) // 2
    if tuple(center) not in source:
        return
    out = g.copy()
    out[tuple(coords.T)] = bg
    for cells in regions:
        if cells is source:
            continue
        r, c = np.array(cells).T
        for i, j in cells:
            if g[i, j] != g[tuple(center)]:
                continue
            for u, v in source:
                dr, dc = (u, v) - center
                for n in range(
                    1, max(g.shape) if abs(dr) + abs(dc) == 2 and not dr * dc else 2
                ):
                    x, y = (
                        i + dr + (n - 1) * np.sign(dr),
                        j + dc + (n - 1) * np.sign(dc),
                    )
                    if not (r.min() <= x <= r.max() and c.min() <= y <= c.max()):
                        break
                    out[x, y] = g[u, v]
    return out


RULES = {
    f.__name__: f
    for f in (
        _align,
        _corner_rays,
        _diagonals,
        _corner_pairs,
        _intersections,
        _fill_cutouts,
        _crosses,
        _arrow,
        _spiral,
        _bridge,
        _mirror,
        _elbow,
        _stencil,
    )
}
RULES.update(
    _vote=lambda g: _panels(g, True),
    _union=lambda g: _panels(g, False),
    _inside=lambda g: _project(g, True),
    _outside=lambda g: _project(g, False),
)


def candidates(demos):
    if any(x.shape != y.shape for x, y in demos):
        return {}
    return {
        "path" + name: fn
        for name, fn in RULES.items()
        if all(np.array_equal(fn(x), y) for x, y in demos)
    }
