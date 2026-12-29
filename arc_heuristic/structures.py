"""Structural transformations fitted to same-size input and output grids."""

from collections import Counter
from functools import partial
from itertools import combinations

import numpy as np

from .extract import _bounds, _mode
from .induce_objects import _groups
from .objects import _components


def _relocate(g):
    for k in np.unique(g[g != 0]):
        loc = _bounds(g == k)
        target = g[loc]
        h, w = target.shape
        if (
            min(h, w) < 3
            or (g == k).sum() != 4
            or not (target[:: h - 1, :: w - 1] == k).all()
        ):
            continue
        mask = (g != 0) & (g != k)
        box = _bounds(mask)
        if box and g[box].shape == (h - 2, w - 2):
            out = np.where(g == k, g, 0)
            out[loc][1:-1, 1:-1] = np.where(mask[box], g[box], 0)
            return out


def _join(g, color, start):
    points = np.argwhere(g)
    if len(points) != 2:
        return
    if g[tuple(points[0])] != start:
        points = points[::-1]
    (r, c), (i, j) = points
    out = g.copy()
    out[r, min(c, j) : max(c, j) + 1] = color
    out[min(i, r) : max(i, r) + 1, j] = color
    out[g != 0] = g[g != 0]
    return out


def _bounce(g):
    width = g.shape[1] - 1
    if not width or np.count_nonzero(g) != 1 or not g[-1, 0]:
        return
    out = g.copy()
    rows = np.arange(len(g))
    cols = width - np.abs((rows % (2 * width)) - width)
    out[-rows - 1, cols] = g[-1, 0]
    return out


def _magnet(g):
    """Move isolated dots up to the outside of the largest solid rectangle."""
    boxes = list(_components(g, True))
    if not boxes:
        return
    main = max(boxes, key=len)
    r, c = zip(*main)
    out = g.copy()
    for cells in boxes:
        if cells is main:
            continue
        if len(cells) != 1:
            return
        a, b = cells[0]
        i = np.clip(a, min(r) - 1, max(r) + 1)
        j = np.clip(b, min(c) - 1, max(c) + 1)
        out[a, b] = 0
        out[i, j] = g[a, b]
    return out


def _diagonal(g, color):
    out = g.copy()
    for r, c in zip(*np.nonzero(g)):
        if r and c and out[r - 1, c - 1] == g[r, c]:
            out[r, c] = color
    return out


def _endbars(g, largest, smallest):
    counts = np.count_nonzero(g, axis=0)
    if counts.any():
        out = np.zeros_like(g)
        out[:, counts == max(counts)] = largest
        out[:, counts == min(counts[counts > 0])] = smallest
        return np.where(g, out, 0)


def _triangle(g, upper, lower):
    r, c = np.nonzero(g)
    if len(r) and r.min() == r.max():
        rows, cols = np.indices(g.shape)
        ink = np.where(rows < r[0], upper, lower)
        return np.where((rows != r[0]) & (rows + cols <= r[0] + c.max()), ink, g)


def _bridges(g, color):
    out = g.copy()
    mask = (g[:, :-2] == g[:, 2:]) & (g[:, :-2] != 0) & (g[:, 1:-1] == 0)
    out[:, 1:-1][mask] = color
    return out


def _offset(g, wedge):
    """Draw a parallel diagonal one blank cell beyond each wedge."""
    colors = np.unique(g[(g != 0) & (g != wedge)])
    if len(colors) != 1:
        return
    line = colors[0]
    r, c = np.nonzero(g == line)
    if not len(r) or len(set(c - r)) != 1:
        return
    offsets = np.subtract.outer(np.arange(g.shape[1]), np.arange(len(g))).T
    base = c[0] - r[0]
    other = offsets[(g != 0) & (g != line)]
    if other.size:
        values = [base]
        if other.min() < base:
            values.append(other.min() - 2)
        if other.max() > base:
            values.append(other.max() + 2)
        return np.where(np.isin(offsets, values), line, 0)


def _windows(g, color):
    out = g.copy()
    for i in range(len(g) - 1):
        for j in range(g.shape[1] - 1):
            if not out[i : i + 2, j : j + 2].any():
                h, w = 2, 2
                while i + h < len(g) and not out[i + h, j : j + w].any():
                    h += 1
                while j + w < g.shape[1] and not out[i : i + h, j + w].any():
                    w += 1
                out[i : i + h, j : j + w] = color
    return out


def _palette(g):
    ink = Counter(g[g != 0])
    if len(ink) == 2:
        main, dot = ink.most_common()
        if dot[1] == 1:
            return np.where(g == main[0], dot[0], 0)


def _spray(g, color):
    """Fill an open rectangle. Project its opening straight out with two diagonal rays."""
    if not g.any():
        return
    for n in range(4):
        x = np.rot90(g, n)
        r, c = _bounds(x)
        box = x[r, c]
        gaps = np.flatnonzero(box[0] == 0)
        if not len(gaps) or not box[-1].all() or not box[:, (0, -1)].all():
            continue
        out = x.copy()
        out[r, c][box == 0] = color
        start, stop = c.start + gaps[0], c.start + gaps[-1]
        out[: r.start, start : stop + 1] = color
        for i in range(r.start):
            delta = r.start - i
            for j in (start - delta, stop + delta):
                if 0 <= j < x.shape[1]:
                    out[i, j] = color
        return np.rot90(out, -n)


def _attract(g):
    centers = [k for k, count in Counter(g[g != 0]).items() if count == 1]
    out = np.zeros_like(g)
    anchors = np.argwhere(np.isin(g, centers))
    for i, j in anchors:
        out[i, j] = g[i, j]
    for r, c in np.argwhere((g != 0) & ~np.isin(g, centers)):
        options = [(i, j) for i, j in anchors if i == r or j == c]
        if len(options) != 1:
            return
        i, j = options[0]
        out[i + np.sign(r - i), j + np.sign(c - j)] = g[r, c]
    return out


def _rectangles(g, color):
    out = g.copy()
    # Search for isolated corner dots only on sparse grids.
    if np.count_nonzero(g) > 50:
        return
    for r, s in combinations(np.flatnonzero(g.any(axis=1)), 2):
        for c, d in combinations(np.flatnonzero((g[r] != 0) & (g[r] == g[s])), 2):
            out[r + 1 : s, c + 1 : d] = color
    return out


def _odd_shape(g, unique, repeated):
    groups = _groups(g, "diagonal")
    keys = []
    for cells in groups:
        r, c = np.asarray(cells).T
        keys.append(tuple(sorted(zip(r - r.min(), c - c.min()))))
    counts = Counter(keys)
    out = g.copy()
    for cells, key in zip(groups, keys):
        out[tuple(zip(*cells))] = unique if counts[key] == 1 else repeated
    return out


def _outline(g, color):
    out = g.copy()
    for cells in _components(g, True):
        if len(cells) == 2:
            for i, j in cells:
                out[max(i - 1, 0) : i + 2, max(j - 1, 0) : j + 2] = color
    return np.where(g, g, out)


def _loops(g, color):
    bg = _mode(g)
    out = g.copy()
    for cells in _components(np.where(g != bg, g + 1, 0), True):
        r, c = np.asarray(cells).T
        mask = np.ones((np.ptp(r) + 1, np.ptp(c) + 1), dtype=bool)
        mask[r - r.min(), c - c.min()] = False
        for hole in _components(mask, True):
            if all(
                0 < i < len(mask) - 1 and 0 < j < mask.shape[1] - 1 for i, j in hole
            ):
                out[r, c] = color
                break
    return out


def _project(g):
    """Extend a marked edge with the short-side length controlling the band radius."""
    out = g.copy()
    for cells in _components(g, False):
        r, c = zip(*cells)
        box = g[min(r) : max(r) + 1, min(c) : max(c) + 1]
        if not box.all() or min(box.shape) < 2:
            return
        base = _mode(box)
        marks = np.argwhere(box != base)
        if len(marks) != 1:
            return
        i, j = marks[0]
        view = out if len(box) > box.shape[1] else out.T
        if view is not out:
            box, i, j, r, c = box.T, j, i, c, r
        radius = box.shape[1] - 1
        band = slice(None, min(c)) if j == 0 else slice(max(c) + 1, None)
        center = min(r) + i
        view[max(0, center - radius) : center + radius + 1, band] = base
        view[center, band] = box[i, j]
    return out


def _stretch(g):
    boxes = list(_components(g, False))
    if len(boxes) == 2:
        large, marker = sorted(boxes, key=len, reverse=True)
        if len(marker) != 1:
            return
        r, c = zip(*large)
        b = g[min(r) : max(r) + 1, min(c) : max(c) + 1]
        if min(b.shape) < 3:
            return
        out = np.zeros_like(g)
        i, j = _bounds(g)
        out[i, j] = b[0, 0]
        out[i, j][1:-1, 1:-1] = b[1, 1]
        return out


def _clasp(g):
    for x in (g, g.T):
        r, c = np.nonzero(x)
        if len(r) == 2 and c[0] == c[1] and 2 <= c[0] < x.shape[1] - 2:
            out = x.copy()
            j = c[0]
            m = sum(r) // 2
            if r[0] > m - 1 or r[1] < m + 2:
                return
            for a, b in ((r[0], m - 1), (r[1], m + 2)):
                ink = x[a, j]
                out[min(a, b) : max(a, b) + 1, j] = ink
                out[b, j - 2 : j + 3] = ink
                out[b + np.sign(m - b), [j - 2, j + 2]] = ink
            return out if x is g else out.T


def _branches(g, color):
    """Erode wide empty corridors, preserving their openings at the grid boundary."""
    corridors = []
    for turn in range(4):
        x = np.rot90(g, turn)
        h, w = x.shape
        depth = np.where(x.any(axis=1), np.argmax(x != 0, axis=1), w)
        edges = np.diff(np.r_[0, depth >= w // 2, 0])
        for i, j in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
            if j - i >= 3:
                stop = depth[i:j].min()
                corridors.append(((j - i) * stop, turn, i, j, stop))
    out = g.copy()
    # The widest main passage can run from edge to edge. A shorter arm
    # terminates at the first junction, even if scattered blank cells extend past it.
    for _, turn, i, j, stop in sorted(corridors, reverse=True):
        y = np.rot90(out, turn)
        h, w = y.shape
        first, last = i + int(i > 0), j - int(j < h)
        if stop < w:
            junctions = np.flatnonzero(np.all(y[first:last] == color, axis=0))
            stop = min(stop - 1, junctions[0]) if junctions.size else stop - 1
        y[first:last, :stop] = color
    return out


def _reflect(g):
    """Use multicolored 2×2 junctions to mirror a shape into adjacent quadrants."""
    out = g.copy()
    if min(g.shape) < 2:
        return
    groups = {cell: cells for cells in _groups(g, "diagonal") for cell in cells}
    for i, j in np.ndindex(len(g) - 1, g.shape[1] - 1):
        quad = g[i : i + 2, j : j + 2]
        colors = quad[quad != 0]
        if len(colors) < 3 or len(set(colors)) != len(colors):
            continue
        quadrants = np.argwhere(quad != 0)
        for di, dj in quadrants:
            cells = groups[(i + di, j + dj)]
            if len(cells) == 1:
                continue
            for r, c in cells:
                for u, v in quadrants:
                    a = r if u == di else 2 * i + 1 - r
                    b = c if v == dj else 2 * j + 1 - c
                    if 0 <= a < len(g) and 0 <= b < g.shape[1]:
                        out[a, b] = quad[u, v]
    return out


def _maze(g):
    colors = Counter(g[g != 0])
    if len(colors) != 3:
        return
    wall, a, b = (k for k, _ in colors.most_common())
    out = g.copy()
    for cells in _components(g != wall, True):
        for r, c in cells:
            if g[r, c]:
                order = [a, b] if g[r, c] == a else [b, a]
                for i, j in cells:
                    out[i, j] = order[(i + j - r - c) % 2]
                break
    return out


def _repair(g, marker):
    out = g.copy()
    for x in (
        g[::-1],
        g[:, ::-1],
        g[::-1, ::-1],
        g.T,
        g.T[::-1],
        g.T[:, ::-1],
        g.T[::-1, ::-1],
    ):
        if x.shape == g.shape:
            mask = (out == marker) & (x != marker)
            out[mask] = x[mask]
    return out


def _rays(g):
    out = g.copy()
    if not g[-1].all() or len(g) < 2:
        return
    center = g[-1, g.shape[1] // 2]
    edge = np.flatnonzero(g[-1] == center)
    for i in range(2, len(g)):
        d = i - 1
        for j in (edge.min() - d, edge.max() + d):
            if 0 <= j < g.shape[1]:
                out[-i - 1, j] = center
    return out


def _swap_cross(g):
    rows = np.flatnonzero(g.all(axis=1))
    cols = np.flatnonzero(g.all(axis=0))
    if 0 < len(rows) < len(g) and 0 < len(cols) < g.shape[1]:
        out = g.copy()
        h = g[rows[0], np.flatnonzero(~g.all(axis=0))[0]]
        v = g[np.flatnonzero(~g.all(axis=1))[0], cols[0]]
        out[np.ix_(rows, cols)] = h if g[rows[0], cols[0]] == v else v
        return out


def _cycle(g):
    out = g.copy()
    if len(g) > 2:
        out[2:] = np.resize(g[0], len(g) - 2)[:, None]
    return out


def _rings(g):
    if len(g) == g.shape[1]:
        i, j = np.indices(g.shape)
        layer = np.minimum.reduce([i, j, len(g) - 1 - i, len(g) - 1 - j])
        palette = g.diagonal()[: layer.max() + 1]
        period = len(set(palette))
        return palette[(layer - 1) % period]


def _lines(g, color):
    out = g.copy()
    rows = np.flatnonzero(np.count_nonzero(g, axis=1) >= 2)
    cols = np.flatnonzero(np.count_nonzero(g, axis=0) >= 2)
    if len(rows) == len(cols) == 1:
        out[rows] = _mode(g[rows][g[rows] != 0])
        out[:, cols] = _mode(g[:, cols][g[:, cols] != 0])
        out[rows, cols] = color
        return out


def _sorted(g):
    lines = [row[row != 0] for row in g if row.any()]
    out = np.zeros_like(g)
    for i, row in enumerate(sorted(lines, key=len, reverse=True)):
        out[-i - 1, -len(row) :] = row
    return out


def _lookup(g, mapping):
    if np.all(np.count_nonzero(g, axis=1) == 1):
        return np.array(
            [np.full(len(row), mapping.get(np.argmax(row != 0), 0)) for row in g]
        )


def _periodic(g, color, period):
    out = g.copy()
    cols = out[:, ::period]
    cols[cols != 0] = color
    return out


def _programs(demos):
    yield from {
        "relocate": _relocate,
        "bounce": _bounce,
        "magnet": _magnet,
        "palette": _palette,
        "attract": _attract,
        "project": _project,
        "stretch": _stretch,
        "clasp": _clasp,
        "maze": _maze,
        "rays": _rays,
        "swap_cross": _swap_cross,
        "cycle": _cycle,
        "rings": _rings,
        "sorted": _sorted,
        "reflect": _reflect,
    }.items()
    x, y = demos[0]
    mapping = {
        np.argmax(row != 0): target[0] for a, b in demos for row, target in zip(a, b)
    }
    yield "column_color", partial(_lookup, mapping=mapping)
    for k in np.unique(x[x != 0]):
        yield f"offset_{k}", partial(_offset, wedge=k)
    for k in np.unique(x[x != y]):
        yield f"repair_{k}", partial(_repair, marker=k)
    inks = np.unique(y[(x != y) & (y != 0)])
    if len(inks) == 2:
        for a, b in (inks, inks[::-1]):
            yield f"endbars_{a}_{b}", partial(_endbars, largest=a, smallest=b)
            yield f"triangle_{a}_{b}", partial(_triangle, upper=a, lower=b)
            yield f"odd_{a}_{b}", partial(_odd_shape, unique=a, repeated=b)
    for k in np.setdiff1d(inks, x):
        yield f"lines_{k}", partial(_lines, color=k)
    if len(inks) == 1:
        k = inks[0]
        for f in (
            _diagonal,
            _bridges,
            _windows,
            _spray,
            _rectangles,
            _outline,
            _loops,
            _branches,
        ):
            yield f"{f.__name__[1:]}_{k}", partial(f, color=k)
        for start in np.unique(x[x != 0]):
            yield f"join_{start}_{k}", partial(_join, start=start, color=k)
        for p in range(2, x.shape[1]):
            yield f"periodic_{p}_{k}", partial(_periodic, period=p, color=k)


def candidates(demos):
    """Keep only parameter choices that reproduce every demonstration exactly."""
    if not demos or any(x.shape != y.shape for x, y in demos):
        return {}
    return {
        f"structure_{name}": rule
        for name, rule in _programs(demos)
        if all(np.array_equal(rule(x), y) for x, y in demos)
    }
