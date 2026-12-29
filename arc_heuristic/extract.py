"""Small-grid synthesis from panels, repeated objects and missing regions."""

from collections import Counter
from functools import partial

import numpy as np

from .objects import _components


def _bounds(mask):
    r, c = np.nonzero(mask)
    if r.size:
        return np.s_[r.min() : r.max() + 1, c.min() : c.max() + 1]


def _mode(g):
    return np.bincount(g.ravel()).argmax()


def _boxes(g, bg=0):
    for cells in _components(g != bg, True):
        r, c = zip(*cells)
        yield g[min(r) : max(r) + 1, min(c) : max(c) + 1]


def _crop(g):
    bg = _mode(g)
    box = _bounds(g != bg)
    if box:
        return np.where(g[box] == bg, 0, g[box])


def _most(g, color):
    return max(_boxes(g), key=lambda b: np.count_nonzero(b == color), default=None)


def _colors(g, skip):
    counts = Counter(g[g != 0])
    if len(counts) > skip:
        return np.array([k for k, _ in counts.most_common()[skip:]])[:, None]


def _bars(g):
    """Draw a column for each maximally frequent foreground color, left to right."""
    counts = Counter(g[g != 0])
    if counts:
        n = max(counts.values())
        if n > 30:
            return
        colors = [k for k in g.T.ravel() if counts[k] == n]
        return np.tile(list(dict.fromkeys(colors)), (n, 1))


def _stripes(g):
    for k in np.unique(g[g != 0]):
        patch = g[_bounds(g == k)]
        if len(patch) < 2 or patch.shape[0] != patch.shape[1] or not np.all(patch == k):
            continue
        for x in (g, g.T):
            lines = [np.unique(r[(r != 0) & (r != k)]) for r in x]
            bands = [r[0] for r in lines if len(r) == 1]
            if len(bands) == len(patch) and all(len(r) <= 1 for r in lines):
                out = np.tile(bands, (len(bands), 1))
                return out.T if x is g else out


def _quadrants(g, odd):
    h, w = g.shape
    if h % 2 and w % 2 and min(h, w) >= 3:
        panels = [
            q
            for r in (g[: h // 2], g[h // 2 + 1 :])
            for q in (r[:, : w // 2], r[:, w // 2 + 1 :])
        ]
        if odd:
            counts = Counter(q.tobytes() for q in panels)
            return next((q for q in panels if counts[q.tobytes()] == 1), None)
        return np.choose(np.argmax(np.stack(panels) != 0, axis=0), panels)


def _corners(g, n):
    if 1 < n <= min(g.shape):
        views = [q for r in (g[:n], g[-n:]) for q in (r[:, :n], r[:, -n:])]
        return np.maximum.reduce(views)


def _fold(g):
    mid = g.shape[1] // 2
    if mid and g.shape[1] % 2:
        a, b = g[:, :mid], g[:, :mid:-1]
        return np.where(a != 0, a, b)


def _sample(g):
    rows = np.flatnonzero(np.all(g == g[:, :1], axis=1))
    cols = np.flatnonzero(np.all(g == g[:1], axis=0))
    if len(rows) and len(cols):
        return g[:: rows[0] + 1, :: cols[0] + 1][:, ::-1]


def _center_colors(g):
    bg = _mode(g)
    masks = {k: g[_bounds(g == k)] == k for k in np.unique(g) if k != bg}
    if not masks:
        return
    H, W = np.max([m.shape for m in masks.values()], axis=0)
    out = np.full((H, W), bg)
    for k, m in masks.items():
        h, w = m.shape
        i, j = (H - h) // 2, (W - w) // 2
        out[i : i + h, j : j + w][m] = k
    return out


def _diagonal(g):
    n = len(list(_components(g, False)))
    if 1 <= n <= 30:
        return np.eye(n, dtype=int) * _mode(g[g != 0])


def _encode(g, n, color, mode):
    """Write points or a count into a square in snake or checkerboard order."""
    if mode == "points":
        vals = g.T[g.T != 0]
    elif mode == "empty_rows":
        b = _bounds(g)
        if not b:
            return
        vals = [color] * np.count_nonzero(np.any(g[b] == 0, axis=1))
    else:
        vals = [color] * len(list(_components(g, False)))
    if len(vals) <= n * n:
        out = np.zeros((n, n), dtype=int)
        order = np.arange(n * n).reshape(n, n)
        if mode == "checker":
            order = order[np.indices(order.shape).sum(axis=0) % 2 == 0]
        else:
            order[1::2] = order[1::2, ::-1]
        if len(vals) <= order.size:
            out.flat[order.ravel()[: len(vals)]] = vals
            return out


def _ring(g):
    if min(g.shape) >= 3:
        blocks = np.lib.stride_tricks.sliding_window_view(g, (3, 3)).reshape(-1, 9)
        for b in blocks:
            if b[0] and b[4] != b[0] and np.count_nonzero(b == b[0]) == 8:
                return b[4:5].reshape(1, 1)


def _holes(g):
    scores = {}
    for k in np.unique(g[g != 0]):
        mask = g == k
        b = g[_bounds(mask)]
        if (b[0] == k).all() and (b[-1] == k).all() and (b[:, (0, -1)] == k).all():
            count = np.count_nonzero(b != k)
            if count:
                scores[k] = count
    if scores:
        return np.array([[max(scores, key=scores.get)]])


def _frame(g):
    choices = []
    for cells in _components(g, True):
        r, c = zip(*cells)
        b = g[min(r) : max(r) + 1, min(c) : max(c) + 1]
        k = g[cells[0]]
        if min(b.shape) >= 3 and (b[[0, -1]] == k).all() and (b[:, (0, -1)] == k).all():
            dots = b[(b != k) & (b != 0)]
            if dots.size:
                choices.append((dots.size, np.where(b == k, _mode(dots), b)))
    if choices:
        return max(choices, key=lambda p: p[0])[1]


def _fractal(g):
    box = _bounds(g)
    if box:
        b = g[box]
        n = int(np.sqrt(len(b)))
        if b.shape == (n * n, n * n):
            seed = b[::n, ::n]
            return np.kron(seed != 0, seed)


def _pack(g, bg):
    """Position tiles according to the centroid of their markings."""
    blocks = list(_boxes(g))
    if bg:
        # Adjacent filled tiles can share an edge. Peel squares in scan order.
        if not blocks:
            return
        side = min(min(b.shape) for b in blocks)
        blocks = []
        mask = g != 0
        for r, c in zip(*np.nonzero(g)):
            if mask[r, c]:
                b = g[r : r + side, c : c + side]
                if (
                    b.shape != (side, side)
                    or not mask[r : r + side, c : c + side].all()
                ):
                    return
                mask[r : r + side, c : c + side] = False
                blocks.append(b)
    n = int(np.sqrt(len(blocks)))
    if n < 2 or len(blocks) != n * n or len({b.shape for b in blocks}) != 1:
        return
    h, w = blocks[0].shape
    if n * max(h, w) > 30:
        return
    result = np.full((n * h, n * w), bg)
    for b in blocks:
        r, c = np.nonzero(b != bg)
        if r.size:
            i = round(r.mean() * (n - 1) / max(1, h - 1))
            j = round(c.mean() * (n - 1) / max(1, w - 1))
            result[i * h : (i + 1) * h, j * w : (j + 1) * w] = b
    return result


def _mirror(g):
    """Return a rectangular occlusion reconstructed from both symmetry axes."""
    for k in np.unique(g):
        box = _bounds(g == k)
        if not np.all(g[box] == k):
            continue
        out = g.copy()
        for view in (g[::-1], g[:, ::-1], g[::-1, ::-1]):
            mask = (out == k) & (view != k)
            out[mask] = view[mask]
        if (
            not (out == k).any()
            and np.array_equal(out, out[::-1])
            and np.array_equal(out, out[:, ::-1])
        ):
            return out[box]


def _period(g):
    box = _bounds(g == 0)
    if not box or not (g[box] == 0).all():
        return
    for x in (g, g.T):
        for p in range(1, len(x)):
            out = x.copy()
            for i in range(p):
                out[i::p] = x[i::p].max(axis=0)
            if (out != 0).all() and np.array_equal(out[x != 0], x[x != 0]):
                return (out if x is g else out.T)[box]


def _symbol(g, table):
    colors = np.unique(g[g != 0])
    if len(colors) == 1 and colors[0] in table:
        n, row, col, value = table[colors[0]]
        out = np.zeros((n, n), dtype=int)
        out[row], out[:, col] = value, value
        return out


def _panel_keys(g):
    h, w = g.shape
    if (w + 1) % (h + 1) or h < 2:
        return []
    keys = []
    for c in range(0, w, h + 1):
        b = g[:, c : c + h]
        hole = _bounds(b == 0)
        if hole:
            r, s = hole
            keys.append((r.start, s.start, r.stop, s.stop))
        else:
            keys.append(())
    return keys


def _decode(g, table):
    keys = _panel_keys(g)
    if keys and all(k in table for k in keys):
        return np.repeat([[table[k]] for k in keys], len(keys), axis=1)


def _fit_codes(demos):
    """Fit color-to-cross coordinates or panel-hole-to-stripe colors."""
    symbols, panels = {}, {}
    for x, y in demos:
        n = len(y)
        if y.shape != (n, n):
            return
        colors = np.unique(x[x != 0])
        if len(colors) == 1:
            i, j = (np.count_nonzero(y, axis=a).argmax() for a in (1, 0))
            symbols[colors[0]] = (n, i, j, y[i, j])
        for k, v in zip(_panel_keys(x), y[:, 0]):
            panels[k] = v
    if symbols:
        yield "symbol_cross", partial(_symbol, table=symbols)
    if panels:
        yield "panel_holes", partial(_decode, table=panels)


def _anchors(g):
    """Fit the outside motif into the rectangle indicated by four corner dots."""
    for k in np.unique(g[g != 0]):
        loc = _bounds(g == k)
        frame = g[loc]
        h, w = frame.shape
        if (
            min(h, w) < 3
            or np.sum(g == k) != 4
            or not np.all(frame[:: h - 1, :: w - 1] == k)
        ):
            continue
        outside = g.copy()
        outside[loc] = 0
        box = _bounds(outside)
        if not box:
            continue
        stamp = outside[box]
        if not frame[1:-1, 1:-1].any() and stamp.shape == (h - 2, w - 2):
            out = frame.copy()
            first = stamp[:, 0]
            out[1:-1, 1:-1] = stamp if frame[1, 0] in first else stamp[:, ::-1]
            return out
        existing = (frame != k) & (frame != 0)
        if not existing.any():
            continue
        for size in range(2, min(h // len(stamp), w // stamp.shape[1]) + 1):
            motif = stamp.repeat(size, 0).repeat(size, 1)
            for i in range(h - len(motif) + 1):
                for j in range(w - motif.shape[1] + 1):
                    out = np.zeros_like(frame)
                    out[i : i + len(motif), j : j + motif.shape[1]] = motif
                    if (
                        np.array_equal(out[existing], frame[existing])
                        and not out[frame == k].any()
                    ):
                        out[frame == k] = k
                        return out


def _side_colors(g):
    for k in np.unique(g[g != 0]):
        shape = g[_bounds(g == k)]
        frame = _bounds((g != 0) & (g != k))
        if not frame:
            continue
        out = g[frame].copy()
        if not np.array_equal(np.add(shape.shape, 2), out.shape):
            continue
        out[1:-1, 1:-1] = shape
        # A pixel inherits the nearest edge color. Leave ties unchanged.
        h, w = out.shape
        for i, j in np.argwhere(out == k):
            distances = [i, h - 1 - i, j, w - 1 - j]
            sides = [out[0, j], out[-1, j], out[i, 0], out[i, -1]]
            if distances.count(min(distances)) == 1:
                out[i, j] = sides[np.argmin(distances)]
        return out


def _crosshairs(g):
    """Recover the largest solid-bordered patch in clutter and extend its dots."""
    k = _mode(g)
    groups = list(_components(g == k, True))
    if not groups:
        return
    r, c = zip(*max(groups, key=len))
    b = g[min(r) : max(r) + 1, min(c) : max(c) + 1]
    b = b[np.ix_((b == k).sum(1) * 2 > b.shape[1], (b == k).sum(0) * 2 > len(b))]
    if min(b.shape) < 3 or len(np.unique(b)) != 2:
        return
    rows, cols = np.nonzero(b != k)
    out = b.copy()
    out[rows] = out[:, cols] = b[rows[0], cols[0]]
    return out


def _inlay(g):
    """Match the cutouts in a board to rotated tile stencils."""
    boxes = list(_boxes(g))
    if len(boxes) < 2:
        return
    board = max(boxes, key=lambda b: b.size)
    out = board.copy()
    k = _mode(board)
    if not k or not np.any(board == 0):
        return
    for tile in boxes:
        if (
            tile is board
            or min(tile.shape) < 2
            or not tile.all()
            or not (tile == k).any()
        ):
            continue
        for turns in range(4):
            patch = np.rot90(tile, turns)
            h, w = patch.shape
            if h > len(out) or w > out.shape[1]:
                continue
            windows = np.lib.stride_tricks.sliding_window_view(out, (h, w))
            match = ((windows == 0) == (patch == k)).all(axis=(-1, -2))
            if match.any():
                i, j = np.argwhere(match)[0]
                out[i : i + h, j : j + w] = patch
                break
    if out.all():
        return out


def _zoom(g):
    """Find which motif is repeated at a larger scale, clipped at grid edges."""
    bg = _mode(g)
    pieces = [(k, g[_bounds(g == k)]) for k in np.unique(g) if k != bg]
    if not 2 <= len(pieces) <= 5:
        return
    large, sample = max(pieces, key=lambda pair: pair[1].size)
    h, w = sample.shape
    for k, b in pieces:
        if k == large or min(b.shape) < 2:
            continue
        for scale in range(2, 5):
            template = (b == k).repeat(scale, 0).repeat(scale, 1)
            if len(template) < h or template.shape[1] < w:
                continue
            windows = np.lib.stride_tricks.sliding_window_view(template, sample.shape)
            if np.any((windows == (sample == large)).all(axis=(-1, -2))):
                return b


def _stamps(g):
    """Transfer templates across the central split by matching their marker colors."""
    for axis in (0, 1):
        if g.shape[axis] % 2:
            continue
        panels = np.split(g, 2, axis=axis)
        for source, target in (panels, panels[::-1]):
            bg, paper = _mode(source), _mode(target)
            markers = np.unique(target[target != paper])
            if not markers.size or not np.isin(markers, source).all() or bg == paper:
                continue
            out = target.copy()
            remaining = target.copy()
            tiles = sorted(_boxes(source, bg), key=lambda b: -np.isin(b, markers).sum())
            for tile in tiles:
                h, w = tile.shape
                if not np.isin(tile, markers).any() or (tile == bg).any():
                    continue
                windows = np.lib.stride_tricks.sliding_window_view(remaining, (h, w))
                pattern = np.where(np.isin(tile, markers), tile, paper)
                for i, j in np.argwhere((windows == pattern).all(axis=(-1, -2))):
                    out[i : i + h, j : j + w] = tile
                    remaining[i : i + h, j : j + w] = paper
            if not np.array_equal(out, target):
                return out


def _programs(demos):
    yield "mirror", _mirror
    yield "period", _period
    yield "ring", _ring
    yield "holes", _holes
    yield "frame", _frame
    yield "crop", _crop
    yield "bars", _bars
    yield "stripes", _stripes
    yield "diagonal", _diagonal
    yield "colors", partial(_colors, skip=0)
    yield "minor_colors", partial(_colors, skip=1)
    yield "fold", _fold
    yield "sample", _sample
    yield "odd", partial(_quadrants, odd=True)
    yield "overlay", partial(_quadrants, odd=False)
    yield "center", _center_colors
    yield "fractal", _fractal
    for k in np.unique(demos[0][1]):
        if k:
            yield f"most_{k}", partial(_most, color=k)
        yield f"pack_{k}", partial(_pack, bg=k)
    n = len(demos[0][1])
    if all(y.shape == (n, n) for x, y in demos):
        yield f"corners_{n}", partial(_corners, n=n)
        yield f"points_{n}", partial(_encode, n=n, color=None, mode="points")
        colors = np.unique(demos[0][1])
        if len(colors) == 2 and not colors[0]:
            for mode in ("empty_rows", "checker"):
                yield (
                    f"{mode}_{n}_{colors[1]}",
                    partial(_encode, n=n, mode=mode, color=colors[1]),
                )
    yield from _fit_codes(demos)
    yield "anchor", _anchors
    yield "side_colors", _side_colors
    yield "crosshairs", _crosshairs
    yield "inlay", _inlay
    yield "zoom", _zoom
    yield "stamps", _stamps


def candidates(demos):
    """Retain each rule only if its entire prediction matches every demonstration."""
    if not demos or any(
        y.shape[0] > x.shape[0] or y.shape[1] > x.shape[1] for x, y in demos
    ):
        return {}
    return {
        f"extract_{name}": rule
        for name, rule in _programs(demos)
        if all(np.array_equal(rule(x), y) for x, y in demos)
    }
