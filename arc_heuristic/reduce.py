"""Infer smaller grids by reading panels, aligning pieces, or decoding a stencil."""

from functools import partial
from itertools import permutations

import numpy as np

from .objects import _components, crop_foreground


def _bands(lines):
    """Slices of adjacent cells between separator lines."""
    edges = np.flatnonzero(np.diff(np.r_[False, ~lines, False]))
    return [slice(i, j) for i, j in edges.reshape(-1, 2)]


def _runs(mask):
    return [s.stop - s.start for line in (*mask, *mask.T) for s in _bands(~line)]


def _panels(g, divider, mode, ink=None):
    rows = _bands((g == divider).all(axis=1))
    cols = _bands((g == divider).all(axis=0))
    if min(len(rows), len(cols)) < 2:
        return None
    out = np.zeros((len(rows), len(cols)), int)
    special = []
    for i, row in enumerate(rows):
        for j, col in enumerate(cols):
            panel = g[row, col]
            if mode == "color":
                colors = np.unique(panel[panel != divider])
                if len(colors) != 1:
                    return None
                out[i, j] = colors[0]
            elif mode == "count":
                if np.count_nonzero(panel) == 2:
                    out[i, j] = ink
            elif np.unique(panel).size > 1:
                special.append(panel)
    if mode == "exception":
        return special[0] if len(special) == 1 else None
    return out


def _summarize(g, mode="color"):
    # Discover the divider anew when its color varies across examples.
    for color in np.unique(g):
        result = _panels(g, color, mode)
        if result is not None:
            return result
    return None


def _stripes(g):
    for grid in (g, g.T):
        first = list(dict.fromkeys(grid[0]))
        if len(first) > 1 and all(list(dict.fromkeys(row)) == first for row in grid):
            result = np.array([first])
            return result if grid is g else result.T
    return None


def _asymmetric(g):
    if g.shape[0] % g.shape[1]:
        return None
    blocks = np.vsplit(g, g.shape[0] // g.shape[1])
    odd = [block for block in blocks if not np.array_equal(block, block.T)]
    return odd[0] if len(odd) == 1 else None


def _duplicate(g):
    for axis, size in enumerate(g.shape):
        if size % 2 == 0:
            a, b = np.split(g, 2, axis)
            if np.array_equal(a, b):
                return a
    return None


def _overlay(g, order):
    h, w = g.shape
    if h % 2 or w % 2:
        return None
    panels = [part for row in np.vsplit(g, 2) for part in np.hsplit(row, 2)]
    result = np.zeros_like(panels[0])
    for index in order:
        result = np.where(panels[index], panels[index], result)
    return result


def _mirror(g):
    h, w = g.shape
    if not (h % 2 and w % 2 and h > 1 and w > 1):
        return None
    ink = g[h // 2, w // 2]
    part = np.where(g[: h // 2, : w // 2], ink, 0)
    pair = np.hstack((part, part[:, ::-1]))
    return np.vstack((pair, pair[::-1]))


def _palette(g, corners=False):
    if corners:
        if min(g.shape) < 5:
            return None
        palette = g[:: g.shape[0] - 1, :: g.shape[1] - 1]
        mask = g[2:-2, 2:-2]
    else:
        # Find a cross of full lines in a single color.
        rows = np.flatnonzero((g == g[:, :1]).all(axis=1))
        cols = np.flatnonzero((g == g[:1]).all(axis=0))
        if len(rows) != 1 or len(cols) != 1:
            return None
        rr = _bands(np.arange(len(g)) == rows[0])
        cc = _bands(np.arange(g.shape[1]) == cols[0])
        if len(rr) != 2 or len(cc) != 2:
            return None
        parts = sorted((g[r, c] for r in rr for c in cc), key=lambda a: a.size)
        palette, mask = parts[0], parts[-1]
    h, w = mask.shape
    a, b = palette.shape
    if not min(h, w) or h % a or w % b:
        return None
    return np.where(mask, palette.repeat(h // a, 0).repeat(w // b, 1), 0)


def _vertices(g):
    """Read colored cells from four matching intersections of a lattice."""
    vertices = g[np.ix_(g.all(axis=1), g.all(axis=0))]
    if min(vertices.shape) < 2:
        return None
    bg = np.bincount(vertices.ravel()).argmax()
    boxes = np.lib.stride_tricks.sliding_window_view(vertices, (2, 2))
    values = boxes[:, :, 0, 0]
    match = (boxes == values[:, :, None, None]).all(axis=(2, 3))
    return crop_foreground(np.where(match & (values != bg), values, 0))


def _project_to_border(g):
    rows, cols = (np.flatnonzero(g.all(axis=a)) for a in (1, 0))
    if len(rows) != 2 or len(cols) != 2:
        return None
    result = g[rows[0] : rows[1] + 1, cols[0] : cols[1] + 1].copy()
    for view in (result, result[::-1], result.T, result.T[::-1]):
        for line in view.T[1:-1]:
            hits = np.flatnonzero(line[1:-1] == line[0])
            if hits.size:
                line[1 : hits[-1] + 1] = line[0]
    return result


def _marked(g, marker, fill):
    # Flood from the marker using all eight neighbors, including diagonals.
    found = g == marker
    todo = list(zip(*np.nonzero(found)))
    for i, j in todo:
        for r in range(max(i - 1, 0), min(i + 2, g.shape[0])):
            for c in range(max(j - 1, 0), min(j + 2, g.shape[1])):
                if g[r, c] and not found[r, c]:
                    found[r, c] = True
                    todo.append((r, c))
    mask = np.where(found, g, 0)
    other = np.unique(mask[(mask != marker) & (mask != 0)])
    if len(other) == 1:
        mask[mask == marker] = other[0] if fill else 0
        return crop_foreground(mask)


def _anchored(g, marker):
    """Superimpose pieces on their shared anchor, preserving relative offsets."""
    padded = np.pad(g, 1)
    out = np.zeros((3, 3), int)
    for i, j in np.argwhere(g == marker):
        part = padded[i : i + 3, j : j + 3]
        out = np.where(part, part, out)
    return out


def _chain(g, marker):
    """Join consecutive pieces by horizontally aligning their connector cells."""
    parts = []
    row = None
    for region in _bands(~g.any(axis=0)):
        piece = g[:, region]
        connectors = sorted(zip(*np.nonzero(piece == marker)), key=lambda p: p[1])
        color = np.unique(piece[(piece != marker) & (piece != 0)])
        if not connectors or len(color) != 1:
            return None
        shift = 0 if row is None else row - connectors[0][0]
        row = connectors[-1][0] + shift
        occupied = np.nonzero(piece)[0] + shift
        if occupied.min() < 0 or occupied.max() >= len(g):
            return None
        parts.append(np.roll(np.where(piece, color[0], 0), shift, axis=0))
    if parts:
        return np.hstack(parts)


def _pack(g):
    """Tile a square with two distinct color shapes, without rotation."""
    colors = np.unique(g[g != 0])
    side = int(np.sqrt(np.count_nonzero(g)))
    if len(colors) != 2 or side**2 != np.count_nonzero(g):
        return None
    a, b = [crop_foreground(g == k) for k in colors]
    for i in range(side - a.shape[0] + 1):
        for j in range(side - a.shape[1] + 1):
            filled = np.zeros((side, side), bool)
            filled[i : i + a.shape[0], j : j + a.shape[1]] = a
            if np.array_equal(crop_foreground(~filled), b):
                return np.where(filled, *colors)


def _rings(g):
    """Order clipped frames by visible span. Reflect each corner into all four."""
    bg = np.bincount(g.ravel()).argmax()
    rings = []
    for k in np.unique(g[g != bg]):
        mask = crop_foreground(g == k)
        # Count a contiguous arm, even if another corner lies on the same side.
        arm = max(_runs(mask))
        # A clipped layer must still accommodate two arms and a central gap.
        span = max(mask.shape)
        if mask.shape[0] != mask.shape[1]:
            span = max(span, 2 * arm + 1)
        rings.append((span, arm, k))
    if not rings:
        return None
    n = len(rings) * 2 + (-1 if min(rings)[0] == 1 else 1)
    result = np.full((n, n), bg)
    for i, (_, arm, color) in enumerate(sorted(rings, reverse=True)):
        square = result[i : n - i, i : n - i]
        for view in (square, square.T):
            view[[0, -1], :arm] = color
            view[[0, -1], -arm:] = color
    return result


def _frame(g):
    colors = np.unique(g[g != 0])
    if len(colors) != 2:
        return None
    for k in colors:
        frame = crop_foreground(np.where(g == k, g, 0))
        h, w = np.array(frame.shape) - 2
        if min(h, w) < 1 or not (frame[[0, -1]].all() and frame[:, [0, -1]].all()):
            continue
        shape = crop_foreground(np.where(g != k, g, 0))
        a, b = shape.shape
        if h % a == 0 and w % b == 0:
            frame[1:-1, 1:-1] = shape.repeat(h // a, 0).repeat(w // b, 1)
            return frame


def _stencil(g, noisy):
    """Downsample a block mask and apply another color or a compact palette."""
    if noisy:
        colors = np.unique(g[g != 0])
        if len(colors) != 2:
            return None
        for ink, main in (colors, colors[::-1]):
            mask = crop_foreground(g == main)
            # Recover the common unit size from the lengths of every run.
            unit = np.gcd.reduce(_runs(mask))
            if unit > 1:
                return np.where(mask[::unit, ::unit], ink, 0)
    else:
        for cells in _components(g, False):
            if len({g[p] for p in cells}) == 1:
                continue
            r, c = zip(*cells)
            palette = g[min(r) : max(r) + 1, min(c) : max(c) + 1]
            rest = g.copy()
            rest[r, c] = 0
            mask = crop_foreground(rest)
            if mask is None:
                return None
            h, w = mask.shape
            a, b = palette.shape
            if h % a == 0 and w % b == 0:
                return np.where(mask[:: h // a, :: w // b], palette, 0)


def _bar(g, color, length):
    if min(g.shape) < 2:
        return None
    block = np.lib.stride_tricks.sliding_window_view(g == color, (2, 2))
    return np.where(np.arange(length)[None, :] < block.all(axis=(2, 3)).sum(), color, 0)


def _connected(g, color):
    """Are all patches of the target color connected by a foreground path?"""
    parts = sum(any(g[p] == color for p in cells) for cells in _components(g, False))
    path = g[(g != 0) & (g != color)]
    return np.array([[path.max(initial=0) if parts == 1 else 0]])


def _largest(g):
    return max(map(len, _components(g, False)), default=0)


def _area_class(g, labels):
    largest = _largest(g)
    if largest in labels:
        return np.array([[labels[largest]]])


def _brackets(g, color):
    rows, cols = np.nonzero(g == color)
    if rows.size and rows.min() > 0 and rows.max() < len(g) - 1:
        return g[rows.min() - 1 : rows.max() + 2, cols.min() : cols.max() + 1]


def _rules(demos):
    common = set.intersection(*(set(x.flat) for x, _ in demos)) - {0}
    ink = set.union(*(set(y.flat) for _, y in demos)) - {0}
    x, y = demos[0]
    if all(target.shape == (1, 1) for _, target in demos):
        for color in sorted(common):
            yield f"connected_{color}", partial(_connected, color=color)
        labels = {_largest(g): int(t.item()) for g, t in demos}
        # Require at least one repeated area instead of assigning one
        # unconstrained label to every individual demonstration.
        if len(labels) < len(demos):
            params = "_".join(f"{k}to{v}" for k, v in sorted(labels.items()))
            yield "area_class_" + params, partial(_area_class, labels=labels)
        return
    yield "bands", _summarize
    yield "exception", partial(_summarize, mode="exception")
    yield "stripes", _stripes
    yield "asymmetric", _asymmetric
    yield "duplicate", _duplicate
    yield "mirror", _mirror
    yield "vertices", _vertices
    yield "project", _project_to_border
    yield "rings", _rings
    yield "pack", _pack
    yield "frame", _frame
    yield "stencil", partial(_stencil, noisy=False)
    yield "noise", partial(_stencil, noisy=True)
    if min(x.shape) > 4:
        yield "palette", _palette
        yield "corners", partial(_palette, corners=True)
    if x.shape == tuple(2 * a for a in y.shape):
        for order in permutations(range(4)):
            params = "".join(map(str, order))
            yield "overlay_" + params, partial(_overlay, order=order)
    if min(x.shape) > 1 and len(y) == 1 and len(ink) == 1:
        color = next(iter(ink))
        yield f"bar_{color}_{y.size}", partial(_bar, color=color, length=y.size)
    if len(ink) == 1:
        k = next(iter(ink))
        for color in np.unique(x):
            yield (
                f"pairs_{color}_{k}",
                partial(_panels, divider=color, mode="count", ink=k),
            )
    for color in sorted(common):
        yield f"brackets_{color}", partial(_brackets, color=color)
        yield f"marked_{color}", partial(_marked, marker=color, fill=False)
        yield f"fill_{color}", partial(_marked, marker=color, fill=True)
        if y.shape == (3, 3):
            yield f"anchor_{color}", partial(_anchored, marker=color)
        if len(x) == len(y):
            yield f"chain_{color}", partial(_chain, marker=color)


def candidates(demos):
    if not demos or not all(x.size > y.size for x, y in demos):
        return {}
    return {
        "reduce_" + name: rule
        for name, rule in _rules(demos)
        if all(np.array_equal(rule(x), y) for x, y in demos)
    }
