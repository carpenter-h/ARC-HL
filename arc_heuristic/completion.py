"""Complete partial symmetric, segmented or repeated shapes."""

from itertools import product

import numpy as np

from .induce_objects import _groups
from .objects import _components, crop_foreground


def _bounds(points):
    r, c = np.array(points).T
    return np.s_[r.min() : r.max() + 1, c.min() : c.max() + 1]


def _frequent(g):
    pieces = _groups(g, "diagonal")
    if not pieces:
        return
    locations = {}
    for cells in pieces:
        shape = tuple(sorted(map(tuple, np.array(cells) - np.min(cells, 0))))
        locations.setdefault((g[cells[0]], shape), []).append(cells)
    cells = max(locations.values(), key=len)[0]
    return g[_bounds(cells)]


def _unique_dot(g):
    counts = np.bincount(g.ravel())
    dots = np.argwhere(counts[g] == 1)
    if len(dots) != 1:
        return
    i, j = dots[0]
    out = np.zeros_like(g)
    out[max(i - 1, 0) : i + 2, max(j - 1, 0) : j + 2] = 2
    out[i, j] = g[i, j]
    return out


def _repeat(g):
    template = crop_foreground(np.where(g == 8, 0, g))
    if template is None:
        return
    out = np.zeros_like(g)
    for cells in _components(g == 8, False):
        box = _bounds(cells)
        if g[box].shape != template.shape:
            return
        out[box] = template
    return out


def _inside(g):
    if 8 not in g:
        return
    out = g.copy()
    region = out[_bounds(np.argwhere(g == 8))]
    region[region != 8] = 3
    return out


def _occlusion(g):
    for color in sorted(set(g.flat) - {0}):
        box = _bounds(np.argwhere(g == color))
        if not (g[box] == color).all():
            continue
        result = g.copy()
        result[box] = 0
        # Infer a symmetry axis from the uncovered portion. The obstruction
        # may conceal the outermost column of the original object.
        points = np.argwhere(result)
        if not len(points):
            continue
        for axis in range(points[:, 1].max(), g.shape[1] + points[:, 1].min()):
            reflected = points.copy()
            reflected[:, 1] = axis - reflected[:, 1]
            source = result[tuple(points.T)]
            visible = g[tuple(reflected.T)]
            if ((visible == color) | (visible == source)).all():
                result[tuple(reflected.T)] = source
                return result


def _dihedral(g):
    if g.shape[0] != g.shape[1] or 9 not in g:
        return
    out = g.copy()
    for r, c in np.argwhere(g == 9):
        for a, b in product((r, len(g) + 1 - r), (c, len(g) + 1 - c)):
            if a < len(g) and b < len(g):
                if g[a, b] != 9:
                    out[r, c] = g[a, b]
                elif g[b, a] != 9:
                    out[r, c] = g[b, a]
    return out


def _copy_patch(g):
    if g.shape[1] < 4 or not (g[:, 3] == 5).all():
        return
    out = g.copy()
    for r, c in np.argwhere(g == 1):
        if r < 1 or c < 4 or r + 1 >= len(g) or c + 1 >= g.shape[1]:
            return
        out[r - 1 : r + 2, c - 1 : c + 2] = g[:3, :3]
    return out


def _orient(g):
    if not {1, 2, 3, 4} <= set(g.flat):
        return
    regions = _groups((g != 0).astype(int), "diagonal")
    if len(regions) < 2:
        return
    source = max(regions, key=len)
    patch = g[_bounds(source)]
    out = g.copy()
    for cells in regions:
        if cells is source:
            continue
        coords = np.array(cells)
        colors = g[tuple(coords.T)]
        if 2 not in colors:
            return
        anchor = coords[colors.tolist().index(2)]
        for k, mirror in product(range(4), (False, True)):
            tile = np.rot90(patch if not mirror else patch.T, k)
            anchors = np.argwhere(tile == 2)
            if len(anchors) != 1:
                return
            delta = anchor - anchors[0]
            positions = np.argwhere(tile) + delta
            if ((positions < 0) | (positions >= g.shape)).any():
                continue
            predicted = coords - delta
            if ((predicted < 0) | (predicted >= tile.shape)).any():
                continue
            if np.array_equal(tile[tuple(predicted.T)], colors):
                out[tuple(positions.T)] = tile[tile != 0]
                break
    return out


def _dotted_box(g):
    out = g.copy()
    points = set(zip(*np.where(g == 2)))
    if len(points) > 60:
        return
    while points:
        cluster = [points.pop()]
        for r, c in cluster:
            near = {p for p in points if max(abs(r - p[0]), abs(c - p[1])) <= 2}
            cluster.extend(near)
            points -= near
        tile = out[_bounds(cluster)]
        tile[tile != 2] = 4
    return out


def _panel_stamp(g):
    bars = np.flatnonzero((g == g[:, :1]).all(1))
    if not len(bars) or bars[0] < 1:
        return
    step = bars[0] + 1
    small = g[::step, ::step]
    source = max(_components(small, False), key=len, default=None)
    if source is None or len(source) < 3:
        return
    center = np.min(source, 0) + 1
    if tuple(center) not in source:
        return
    pattern = small[_bounds(source)]
    if pattern.shape != (3, 3):
        return
    out = g.copy()
    for r, c in np.argwhere(small == small[tuple(center)]):
        for i, j in np.argwhere(pattern):
            x, y = (r + i - 1) * step, (c + j - 1) * step
            if x >= 0 and y >= 0:
                out[x : x + step - 1, y : y + step - 1] = pattern[i, j]
    return out


def _waves(g):
    if g[1:].any():
        return
    out = g.copy()
    out[::2] = g[0]
    for j in np.flatnonzero(g[0]):
        out[1::2, max(0, j - 1) : j + 2 : 2] = g[0, j]
    return out


def _diagonal(g):
    if len(g) != g.shape[1]:
        return
    out = g.copy()
    out[-1, 1:] = 4
    np.fill_diagonal(out[:-1, 1:][:, ::-1], 2)
    return out


def _perforate(g):
    out = g.copy()
    for cells in _components(g, True):
        tile = out[_bounds(cells)]
        if tile.shape[1] == 3:
            tile = tile.T
        if len(tile) != 3:
            return
        tile[1, 1::2] = 0
    return out


def _grow(g):
    out = g.copy()
    for cells in _components(g, False):
        box = _bounds(cells)
        tile = g[box]
        if min(tile.shape) < 3 or tile.shape[0] != tile.shape[1]:
            return
        r, c = np.min(cells, axis=0)
        w = len(tile)
        k = w - 2
        out[max(0, r - k) : r + w + k, c : c + w] = tile[0, 0]
        out[r : r + w, max(0, c - k) : c + w + k] = tile[0, 0]
        out[box] = tile[1, 1]
        out[box][1:-1, 1:-1] = tile[0, 0]
    return out


def _anchor_copy(g):
    out = g.copy()
    for k in (2, 3):
        seeds = np.argwhere(g == k)
        if len(seeds) < 2:
            continue
        for cells in _groups((g != 0).astype(int), "diagonal"):
            if len(cells) < 2 or sum(g[p] == k for p in cells) != 1:
                continue
            origin = next(p for p in cells if g[p] == k)
            delta = np.array(cells) - origin
            if k == 2:
                delta[:, 1] *= -1
            for center in seeds:
                if tuple(center) != origin:
                    positions = center + delta
                    if ((positions < 0) | (positions >= g.shape)).any():
                        return
                    out[tuple(positions.T)] = g[tuple(zip(*cells))]
    return out


def _rectangle(g):
    """Largest all-zero rectangle at least two cells in each direction."""
    if min(g.shape) > 8:
        return
    best = 0
    out = g.copy()
    for i in range(len(g)):
        free = g[i] == 0
        for j in range(i + 1, len(g)):
            free &= g[j] == 0
            edges = np.flatnonzero(np.diff(np.r_[False, free, False]))
            for a, b in edges.reshape(-1, 2):
                area = (j - i + 1) * (b - a)
                if b - a >= 2 and area > best:
                    best = area
                    out = g.copy()
                    out[i : j + 1, a:b] = 6
    return out


RULES = (
    _unique_dot,
    _repeat,
    _inside,
    _occlusion,
    _dihedral,
    _copy_patch,
    _orient,
    _dotted_box,
    _panel_stamp,
    _waves,
    _diagonal,
    _perforate,
    _grow,
    _anchor_copy,
    _rectangle,
)


def candidates(demos):
    rules = RULES if all(x.shape == y.shape for x, y in demos) else (_frequent,)
    return {
        "complete" + fn.__name__: fn
        for fn in rules
        if all(np.array_equal(fn(x), y) for x, y in demos)
    }
