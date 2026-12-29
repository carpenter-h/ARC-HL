"""Infer missing pattern, symmetry, and object relationships from examples."""

from functools import partial

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .objects import _components, crop_foreground
from .relations import _bbox


def _bounce(g, ink):
    h, w = g.shape
    if w < 2 or np.count_nonzero(g) != 1:
        return None
    out = np.full_like(g, ink)
    phase = np.arange(h) % (2 * w - 2)
    out[h - 1 - np.arange(h), np.minimum(phase, 2 * w - 2 - phase)] = g.max()
    return out


def _cross(g):
    out = g.copy()
    for view in (out, out.T):
        row = view[np.count_nonzero(view, axis=1).argmax()]
        points = np.flatnonzero(row)
        if len(points) < 2:
            return None
        row[:] = row[points][(np.arange(len(row)) - points[0]) % len(points)]
    return out


def _stripes(g):
    def majority(grid):
        values = [np.bincount(row).argmax() for row in grid]
        return np.broadcast_to(np.array(values)[:, None], grid.shape)

    return min((majority(g), majority(g.T).T), key=lambda x: np.count_nonzero(x != g))


def _complete_turns(g):
    """Rotate around the center of the largest solid square, including half-cells."""
    for side in range(min(g.shape), 1, -1):
        starts = np.argwhere(sliding_window_view(g != 0, (side, side)).all(axis=(2, 3)))
        if len(starts) == 1:
            x, y = 2 * starts[0] + side - 1
            r, c = np.nonzero(g)
            out = g.copy()
            for _ in range(3):
                r, c = c + (x - y) // 2, (x + y) // 2 - r
                if (
                    r.min() < 0
                    or c.min() < 0
                    or r.max() >= len(g)
                    or c.max() >= g.shape[1]
                ):
                    return None
                out[r, c] = g[g != 0]
            return out


def _slide(g):
    r, c = (np.flatnonzero(g.all(axis=a)) for a in (1, 0))
    if len(r) != 1 or len(c) != 1:
        return None
    ink = g[r[0], c[0]]
    offset = np.count_nonzero((g != 0) & (g != ink))
    i, j = r[0] + offset, c[0] - offset
    if i < len(g) and j >= 0:
        out = np.zeros_like(g)
        out[i, :] = out[:, j] = ink
        return out


def _negative_space(g, ink):
    template = crop_foreground(g == ink)
    if template is None:
        return None
    out = g.copy()
    r, c, _, _ = _bbox(g == ink)
    h, w = template.shape
    patches = sliding_window_view(out, template.shape)
    # A line motif continues on its own axis. Closed motifs preserve their holes.
    hole = np.zeros_like(template)
    for cells in _components(~template, False):
        rows, cols = zip(*cells)
        if min(rows) and min(cols) and max(rows) < h - 1 and max(cols) < w - 1:
            hole[rows, cols] = True
    for i, j in np.ndindex(patches.shape[:2]):
        if (h == 1 and i != r) or (w == 1 and j != c):
            continue
        window = patches[i, j]
        if not window[template].any() and window[hole].all():
            out[i : i + h, j : j + w][template] = ink
    return out


def _pockets(g, ink):
    """Fill closed rectangles and sideways U shapes cut by the canvas edge."""
    out = g.copy()
    for cells in _components(g == 0, False):
        r, c = zip(*cells)
        sides = (0 in r, 0 in c, len(g) - 1 in r, g.shape[1] - 1 in c)
        rectangle = len(cells) == (max(r) - min(r) + 1) * (max(c) - min(c) + 1)
        if not rectangle or sides[0] or sides[2] or sum(sides) > 1:
            continue
        if sides[1] or sides[3]:
            # The two horizontal arms must turn at the back of the U.
            # Through-lines form junctions, not the corners of a clipped box.
            beyond = max(c) + 2 if sides[1] else min(c) - 2
            if 0 <= beyond < g.shape[1] and g[[min(r) - 1, max(r) + 1], beyond].any():
                continue
        out[r, c] = ink
    return out


def _paint_tiles(g, marker):
    pattern = crop_foreground(np.where(g == marker, 0, g))
    if pattern is None:
        return None
    out = g.copy()
    for cells in _components(g == marker, False):
        r, c = zip(*cells)
        target = out[min(r) : max(r) + 1, min(c) : max(c) + 1]
        if target.shape != pattern.shape:
            return None
        target[:] = pattern
    return out


def _march(g):
    """Step a zero-shaped stencil diagonally through the lone guide pixel."""
    counts = np.bincount(g.ravel())
    colors = np.flatnonzero(counts == 1)
    if len(colors) != 1 or not (g == 0).any():
        return None
    ink = colors[0]
    seed = np.argwhere(g == ink)[0]
    points = np.argwhere(g == 0)
    for delta in sorted(seed - points, key=lambda v: abs(v[0])):
        if not delta[0] or abs(delta[0]) != abs(delta[1]):
            continue
        shifted = points + delta
        out = g.copy()
        while True:
            valid = ((shifted >= 0) & (shifted < g.shape)).all(axis=1)
            if not valid.any():
                return out
            r, c = shifted[valid].T
            if (g[r, c] == 0).any():
                break
            out[r, c] = ink
            shifted = shifted + delta


def _midpoint(g, ink):
    points = np.argwhere(g)
    if len(points) != 2:
        return None
    r, c = points.sum(axis=0) // 2
    if r and c and r < len(g) - 1 and c < g.shape[1] - 1:
        out = g.copy()
        out[r - 1 : r + 2, c] = out[r, c - 1 : c + 2] = ink
        return out


def _weave(g):
    out = g.copy()
    out[:, 1::2] = g[::-1, 1::2]
    return out


def _diagonals(g):
    out = g.copy()
    np.fill_diagonal(out, 0)
    np.fill_diagonal(out[:, ::-1], 0)
    return out


def _rays(g):
    """Extend diagonal rays from corners of the partial outer border."""
    colors = np.unique(g[g != 0])
    if len(colors) != 2:
        return None
    inner, outer = sorted(colors, key=lambda k: crop_foreground(g == k).size)
    out = g.copy()
    a, b, c, d = _bbox(g == outer)
    for i, di in ((a, -1), (c, 1)):
        for j, dj in ((b, -1), (d, 1)):
            if g[i, j] != outer:
                continue
            r, s = i + di, j + dj
            while 0 <= r < len(g) and 0 <= s < g.shape[1]:
                out[r, s] = inner
                r, s = r + di, s + dj
    return out


def _tracks(g):
    for base in (g, g.T):
        tracks = np.flatnonzero(base.all(axis=1))
        if not tracks.size:
            continue
        out = base.copy()
        for i, j in np.argwhere(base):
            if i in tracks:
                continue
            for direction in (-1, 1):
                nearest = tracks[direction * (tracks - i) > 0]
                if not nearest.size:
                    continue
                r = nearest[0] if direction > 0 else nearest[-1]
                out[i:r:direction, j] = base[i, j]
                out[r - 1 : r + 2, j - 1 : j + 2] = base[r, j]
                out[r, j] = base[i, j]
        return out if base is g else out.T


def _bridges(g, ink):
    out = g.copy()
    for row in out[1:-1]:
        positions = np.flatnonzero(row)
        if positions.size:
            segment = row[positions[0] : positions[-1]]
            segment[segment == 0] = ink
    return out


def _staircase(g, marker):
    """Copy rays from one edge, offsetting them after each side marker."""
    for k in range(4):
        base = np.rot90(g, k)
        src = np.argwhere((base != 0) & (base != marker))
        if not len(src) or src[:, 0].any():
            continue
        out = base.copy()
        cols = src[:, 1].copy()
        for row in out:
            cols += int(row[0] == marker) - int(row[-1] == marker)
            valid = (cols >= 0) & (cols < len(row))
            row[cols[valid]] = base[0, src[valid, 1]]
        return np.rot90(out, -k)


def _channels(g):
    """Project protruding cells across the inset rectangle and beyond the frame."""
    if not g.any():
        return None
    a, b, c, d = _bbox(g)
    border = g[a, b]
    inner = (g != 0) & (g != border)
    if not border or not inner.any():
        return None
    out = g.copy()
    for mask, dst, src in ((inner, out, g), (inner.T, out.T, g.T)):
        # Rows shorter than the main solid rectangle are protrusions.
        sizes = mask.sum(axis=1)
        width = np.bincount(sizes[sizes > 0]).argmax()
        for row in np.flatnonzero((sizes > 0) & (sizes < width)):
            for col in np.flatnonzero(mask[row]):
                dst[:, col] = np.where(src[:, col], border, src[row, col])
    return out


def _dashed(g, ink):
    if np.count_nonzero(g) != 4:
        return None
    a, b, c, d = _bbox(g)
    if min(a, b) == 0 or c + 1 == len(g) or d + 1 == g.shape[1]:
        return None
    out = g.copy()
    for i in (a, c):
        for j in (b, d):
            out[i - 1 : i + 2, j - 1 : j + 2] = g[i, d + b - j]
            out[i, j] = g[i, j]
        for j in range(b + 2, d - 1):
            if min(j - b, d - j) % 2 == 0:
                out[i, j] = ink
    for i in range(a + 2, c - 1):
        if min(i - a, c - i) % 2 == 0:
            out[i, [b, d]] = ink
    return out


def _reflect(g, marker):
    if not (g == marker).any():
        return None
    for base in (g, g.T):
        a, b, c, d = _bbox(base == marker)
        if not (base[a, b : d + 1] == marker).all():
            continue
        out = np.where(base == marker, marker, 0)
        for i, j in np.argwhere((base != marker) & (base != 0)):
            r = 2 * (a if i - a < c - i else c) - i
            if 0 <= r < len(base):
                out[r, j] = base[i, j]
        return out if base is g else out.T


def _layers(g, ink):
    """Continue concentric, evenly spaced rectangular outlines off the canvas."""
    regions = []
    for cells in _components(g, False):
        r, c = zip(*cells)
        regions.append(np.array([min(r), min(c), max(r), max(c)]))
    if len(regions) < 2:
        return None
    regions.sort(key=lambda v: (v[2] - v[0]) + (v[3] - v[1]))
    delta = regions[1] - regions[0]
    if not delta.any() or (delta[:2] > 0).any() or (delta[2:] < 0).any():
        return None
    out = np.where(g, g, ink)
    color = g.max()
    a, b, c, d = regions[-1] + delta
    for _ in range(max(g.shape)):
        if delta[0] and a >= 0:
            out[a, max(b, 0) : d + 1] = color
        if delta[1] and b >= 0:
            out[max(a, 0) : c + 1, b] = color
        if delta[2] and c < len(g):
            out[c, max(b, 0) : d + 1] = color
        if delta[3] and d < g.shape[1]:
            out[max(a, 0) : c + 1, d] = color
        a, b, c, d = np.array([a, b, c, d]) + delta
    return out


def _tails(g, ink):
    out = g.copy()
    for cells in _components(g, False):
        r, c = zip(*cells)
        length = len({g[p] for p in cells})
        out[max(r) + 1 : max(r) + 1 + length, min(c) : max(c) + 1] = ink
    return out


def _rules(demos):
    yield "cross", _cross
    yield "stripes", _stripes
    yield "turns", _complete_turns
    yield "slide", _slide
    yield "march", _march
    yield "weave", _weave
    yield "diagonals", _diagonals
    yield "rays", _rays
    yield "tracks", _tracks
    yield "channels", _channels
    common = set.intersection(*(set(x.flat) for x, _ in demos)) - {0}
    changes = set.union(*(set(y[x != y]) for x, y in demos)) - {0}
    for k in sorted(common):
        yield f"tiles_{k}", partial(_paint_tiles, marker=k)
        yield f"staircase_{k}", partial(_staircase, marker=k)
        yield f"reflect_{k}", partial(_reflect, marker=k)
    for k in sorted(changes):
        yield f"dashed_{k}", partial(_dashed, ink=k)
    for k in sorted(changes - common):
        yield f"bounce_{k}", partial(_bounce, ink=k)
        yield f"layers_{k}", partial(_layers, ink=k)
    if len(changes) == 1:
        k = next(iter(changes))
        for name, fn in (
            ("negative", _negative_space),
            ("pockets", _pockets),
            ("midpoint", _midpoint),
            ("bridges", _bridges),
            ("tails", _tails),
        ):
            yield f"{name}_{k}", partial(fn, ink=k)


def candidates(demos):
    if not demos or any(x.shape != y.shape for x, y in demos):
        return {}
    return {
        "restore_" + name: rule
        for name, rule in _rules(demos)
        if all(np.array_equal(rule(x), y) for x, y in demos)
    }
