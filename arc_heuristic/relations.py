"""Complete patterns by transferring a relation between parts of a grid."""

from functools import partial

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .objects import _components, crop_foreground
from .reduce import _bands


def _bbox(mask):
    r, c = np.nonzero(mask)
    return r.min(), c.min(), r.max(), c.max()


def _rect(g, a, b, c, d, color):
    g[[a, c], b : d + 1] = color
    g[a : c + 1, [b, d]] = color


def _motifs(g):
    """Complete isolated centers or matching partial stencils."""
    out = g.copy()
    if min(g.shape) < 3:
        return None
    windows = sliding_window_view(g, (3, 3))
    counts = np.count_nonzero(windows, axis=(2, 3))
    for i, j in np.argwhere((counts >= 3) & (g[1:-1, 1:-1] != 0)):
        part = windows[i, j].copy()
        center = part[1, 1]
        part[1, 1] = 0
        if np.any(part == center):
            continue
        if len(np.unique(part[part != 0])) != 1:
            continue
        matches = (windows == part).all(axis=(2, 3))
        isolated = (counts == 1) & (g[1:-1, 1:-1] == center)
        part[1, 1] = center
        for r, c in np.argwhere(matches | isolated):
            out[r : r + 3, c : c + 3] = part
    return out


def _symmetric(g):
    if g.shape[0] != g.shape[1] or not g.diagonal().any():
        return None
    out = np.where(g, g, g.T)
    np.fill_diagonal(out, np.bincount(g.diagonal()[g.diagonal() != 0]).argmax())
    out[out == 0] = np.bincount(g[g != 0]).argmax()
    return out


def _intervals(g, ink):
    regions = sorted(_components(g == 0, False), key=lambda p: min(j for _, j in p))
    out = g.copy()
    for cells in regions[::3]:
        out[tuple(zip(*cells))] = ink
    return out


def _arrow(g):
    h, w = g.shape
    if h % 2 or w % 3:
        return None
    top, arrow = np.vsplit(g, 2)
    n = w // 3
    left = np.flatnonzero(arrow[0])
    if len(left) != 1:
        return None
    start = 0 if left[0] == n else 2 * n
    out = g.copy()
    out[: h // 2, start : start + n] = top[:, n : 2 * n][:, ::-1]
    return out


def _tally(g, ink):
    out = np.zeros_like(g)
    n = np.count_nonzero(g)
    out[0, :n] = ink
    if n > g.shape[1] and len(g) > 1:
        out[1, g.shape[1] // 2] = ink
    return out


def _diagonal_rays(g):
    if min(g.shape) < 2:
        return None
    blocks = np.argwhere(sliding_window_view(g, (2, 2)).all(axis=(2, 3)))
    if len(blocks) != 1:
        return None
    r, c = blocks[0]
    out = g.copy()
    for dr in (-1, 1):
        for dc in (-1, 1):
            i, j = r + (dr > 0) + dr, c + (dc > 0) + dc
            if 0 <= i < len(g) and 0 <= j < g.shape[1] and g[i, j]:
                ink = g[i, j]
                while 0 <= i < len(g) and 0 <= j < g.shape[1]:
                    out[i, j] = ink
                    i, j = i + dr, j + dc
    return out


def _stamps(g, ink):
    """Find rotated copies of a rectangular stencil by matching its interior marks."""
    if not (g == ink).any():
        return None
    r, c, b, d = _bbox(g == ink)
    tile = g[r : b + 1, c : d + 1]
    if not tile.all() or np.all(tile == ink):
        return None
    out = g.copy()
    for k in range(4):
        pattern = np.rot90(tile, k)
        h, w = pattern.shape
        i, j = np.argwhere(pattern != ink)[0]
        for a, z in np.argwhere(g == pattern[i, j]) - (i, j):
            # A copy can reach past the canvas provided every mark is visible.
            r0, c0 = max(0, a), max(0, z)
            r1, c1 = min(len(g), a + h), min(g.shape[1], z + w)
            part = pattern[r0 - a : r1 - a, c0 - z : c1 - z]
            if np.count_nonzero(part != ink) != np.count_nonzero(pattern != ink):
                continue
            if np.array_equal(g[r0:r1, c0:c1], np.where(part == ink, 0, part)):
                out[r0:r1, c0:c1] = part
    return out


def _denoise(g, noise):
    # An overwritten rectangle cell belongs to at least one occupied 2x2 patch.
    fg = np.unique(g[(g != noise) & (g != 0)])
    if len(fg) != 1:
        return None
    occupied = np.pad(g != 0, 1)
    patches = sliding_window_view(occupied, (2, 2)).all(axis=(2, 3))
    inside = sliding_window_view(patches, (2, 2)).any(axis=(2, 3))
    return np.where(g == noise, np.where(inside, fg[0], 0), g)


def _frames(g, even, odd=None):
    out = g.copy()
    for cells in _components(g, True):
        r, c = zip(*cells)
        part = out[min(r) : max(r) + 1, min(c) : max(c) + 1]
        if min(part.shape) < 3 or not (part[[0, -1]].all() and part[:, [0, -1]].all()):
            continue
        if odd is None:
            out[r, c] = even
        else:
            part[1:-1, 1:-1] = odd if len(part) % 2 else even
    return out


def _row_keys(g):
    complete = g[g.all(axis=1)]
    if len(complete) != 1:
        return None
    out = g.copy()
    key = complete[0]
    for line in out:
        if line.any():
            for k in np.unique(key):
                values = line[(key == k) & (line != 0)]
                if not values.size:
                    return None
                line[key == k] = values[0]
    return out


def _single(g, ink, mode):
    # Striped fill behind a shifted seed, or a continuous zigzag from one edge.
    if np.count_nonzero(g) != 1:
        return None
    r, c = np.argwhere(g)[0]
    out = np.zeros_like(g)
    if mode == "trail" and r + 1 < len(g):
        out[: r + 1, c % 2 :: 2] = ink
        out[r + 1, c] = g[r, c]
    elif mode == "snake":
        out[:, c::2] = g[r, c]
        out[0, c + 1 :: 4] = ink
        out[-1, c + 3 :: 4] = ink
    else:
        return None
    return out


def _stripe_gaps(g):
    for base in (g, g.T):
        colors = [np.unique(row[row != 0]) for row in base]
        if all(len(k) == 1 for k in colors):
            values = np.concatenate(colors)
            out = base.copy()
            for key in np.unique(values):
                mask = values == key
                out[np.ix_(mask, (base[mask] == 0).any(axis=0))] = 0
            return out if base is g else out.T


def _clone(g, marker):
    coords = np.argwhere(g == marker)
    if len(coords) != 1:
        return None
    obj = crop_foreground(np.where(g == marker, 0, g))
    if obj is None:
        return None
    r, c = coords[0] - np.array(obj.shape) // 2
    h, w = obj.shape
    if r >= 0 and c >= 0 and r + h <= len(g) and c + w <= g.shape[1]:
        out = g.copy()
        out[r : r + h, c : c + w] = obj
        return out


def _matching_holes(g):
    out = g.copy()
    for ink in np.unique(g[g != 0]):
        r, c, b, d = _bbox(g == ink)
        frame = g[r : b + 1, c : d + 1]
        if min(frame.shape) < 3 or frame[1:-1, 1:-1].any():
            continue
        if not ((frame[[0, -1]] == ink).all() and (frame[:, [0, -1]] == ink).all()):
            continue
        for shape in (frame.shape, frame.T.shape):
            h, w = shape
            if h > len(g) or w > g.shape[1]:
                continue
            windows = sliding_window_view(g, shape)
            for i, j in np.argwhere(~windows[:, :, 1:-1, 1:-1].any(axis=(2, 3))):
                _rect(out, i, j, i + h - 1, j + w - 1, ink)
    return out


def _to_divider(g, toward):
    rows = np.flatnonzero(g.all(axis=1))
    if len(rows) != 1:
        return None
    line = rows[0]
    out = g.copy()
    for part in (out[:line], out[line + 1 :][::-1]):
        for i, j in np.argwhere(part):
            if part[i, j] == toward:
                part[i:, j] = toward
            else:
                part[: i + 1, j] = part[i, j]
    return out


def _rotate(g):
    h, w = g.shape
    if w != 3 * h + 2:
        return None
    out = g.copy()
    for i in (1, 2):
        start = i * (h + 1)
        out[:, start : start + h] = np.rot90(g[:, :h], -i)
    return out


def _repeat(g):
    rows = np.flatnonzero(g.any(axis=1))
    if rows.size:
        return g[rows[(np.arange(len(g)) - rows[0]) % len(rows)]]


def _fractal(g):
    h, w = g.shape
    side = int(np.sqrt(h))
    if h != w or side**2 != h:
        return None
    motif = crop_foreground(g)
    if motif is not None and motif.shape == (side, side):
        return np.kron(motif != 0, motif)


def _extend(g, ink):
    regions = _bands(~g.any(axis=1))
    if len(regions) < 2:
        return None
    pattern = g[regions[0]] != 0
    out = g.copy()

    # The first run of identical columns may be stretched in each copy.
    def run(a):
        changes = np.flatnonzero((a != a[:, :1]).any(axis=0))
        return changes[0] if len(changes) else a.shape[1]

    start = run(pattern)
    for region in regions[1:]:
        prefix = g[region]
        end = np.flatnonzero(prefix.any(axis=0))[-1] + 1
        if region.start + len(pattern) > len(g):
            return None
        offset = start - run(prefix)
        target = out[region.start : region.start + len(pattern)]
        for j in range(end, g.shape[1]):
            target[:, j] = pattern[:, min(j + offset, g.shape[1] - 1)] * ink
    return out


def _surround(g, marker):
    if not (g == marker).any():
        return None
    a, b, c, d = _bbox(g == marker)
    colors = np.unique(g[(g != marker) & (g != 0)])
    if len(colors) == 1 and min(c - a, d - b) > 2:
        out = g.copy()
        _rect(out, a + 1, b + 1, c - 1, d - 1, colors[0])
        return out


def _opposite(g, move):
    if not g.any():
        return None
    a, b, c, d = _bbox(g)
    out = g.copy()
    if move and min(c - a, d - b) < 3:
        return None
    for i, j in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
        view = out[::i, ::j]
        top, left, bottom, right = _bbox(g[::i, ::j])
        if move:
            if not top or not left:
                return None
            view[top - 1, left - 1] = view[bottom - 1, right - 1]
            view[bottom - 1, right - 1] = 0
        else:
            view[max(top - 2, 0) : top, max(left - 2, 0) : left] = view[bottom, right]
    return out


def _regions(g):
    rows, cols = _bands(g.all(axis=1)), _bands(g.all(axis=0))
    if min(len(rows), len(cols)) < 3:
        return None
    out = g.copy()
    for k, (i, j) in enumerate(((0, 0), (len(rows) // 2, len(cols) // 2), (-1, -1)), 1):
        out[rows[i], cols[j]] = k
    return out


def _rows(g, ink=None):
    if (np.count_nonzero(g, axis=1) > 1).any():
        return None
    out = g.copy()
    for i, j in np.argwhere(g):
        out[i, j:] = g[i, j]
        if ink is None:
            out[i:, -1] = g[i, j]
        else:
            out[i, j + 1 :: 2] = ink
    return out


def _move(g):
    colors = np.unique(g[g != 0])
    if len(colors) != 2:
        return None
    for fixed, moving in (colors, colors[::-1]):
        if not crop_foreground(g == fixed).all():
            continue
        out = np.where(g == fixed, fixed, 0)
        for base, view in (
            (g, out),
            (g[::-1], out[::-1]),
            (g.T, out.T),
            (g.T[::-1], out.T[::-1]),
        ):
            target = np.nonzero(base == fixed)[0].max() + 1
            mask = base == moving
            if np.nonzero(mask)[0].min() != target:
                continue
            full = np.flatnonzero(mask.sum(axis=1) == mask.any(axis=0).sum())
            if full.size:
                view[target : target + len(full), mask.any(axis=0)] = moving
                return out


def _dotted_frames(g):
    if g.shape[0] != g.shape[1]:
        return None
    out = g.copy()
    for part in (g, g.T, g[::-1], g.T[::-1]):
        for view in (part, part[:, ::-1]):
            out = np.where(view, view, out)
    for i, line in enumerate(out):
        cols = np.flatnonzero(line)
        if len(cols) >= 4 and cols[0] == min(i, len(g) - 1 - i):
            line[cols[1] : cols[-1] : 2] = line[cols[1]]
    return np.where(out, out, out.T)


def _flood(g, ink):
    out = g.copy()
    for cells in _components((g == ink) | (g == 0), False):
        if any(g[p] == ink for p in cells):
            out[tuple(zip(*cells))] = ink
    return out


def _rules(demos):
    yield "symmetric", _symmetric
    yield "arrow", _arrow
    yield "diagonal", _diagonal_rays
    yield "row_keys", _row_keys
    yield "gaps", _stripe_gaps
    yield "holes", _matching_holes
    yield "rotate", _rotate
    yield "repeat", _repeat
    yield "fractal", _fractal
    yield "corners", partial(_opposite, move=False)
    yield "outside", partial(_opposite, move=True)
    yield "regions", _regions
    yield "rows", _rows
    yield "move", _move
    yield "dots", _dotted_frames
    common = set.intersection(*(set(x.flat) for x, _ in demos)) - {0}
    changed = set.union(*(set(y[x != y]) for x, y in demos))
    erased = set.intersection(*(set(x[x != y]) for x, y in demos)) - {0}
    for color in sorted(common):
        yield f"toward_{color}", partial(_to_divider, toward=color)
        yield f"surround_{color}", partial(_surround, marker=color)
    for color in sorted(erased):
        yield f"clone_{color}", partial(_clone, marker=color)
    if len(changed - {0}) == 1:
        k = next(iter(changed - {0}))
        yield f"tally_{k}", partial(_tally, ink=k)
    for k in sorted(changed - {0} - common):
        yield f"rows_{k}", partial(_rows, ink=k)
    if len(changed) == 1:
        k = next(iter(changed))
        for name, fn in (
            ("interval", _intervals),
            ("stamps", _stamps),
            ("extend", _extend),
            ("flood", _flood),
        ):
            yield f"{name}_{k}", partial(fn, ink=k)
        yield f"frames_{k}", partial(_frames, even=k)
    if len(changed - {0}) == 2:
        a, b = sorted(changed - {0})
        for i, j in ((a, b), (b, a)):
            yield f"parity_{i}_{j}", partial(_frames, even=i, odd=j)
    if all(np.count_nonzero(x) == 1 for x, _ in demos):
        for k in sorted(changed - {0}):
            for mode in ("snake", "trail"):
                yield f"{mode}_{k}", partial(_single, ink=k, mode=mode)
    if all(len(np.unique(x)) == 3 for x, _ in demos):
        yield "noise", _noise
    if all(not x[x != y].any() and set(y.flat) <= set(x.flat) for x, y in demos):
        yield "motifs", _motifs


def _noise(g):
    counts = np.bincount(g.ravel())
    if len(counts) > 1:
        colors = np.flatnonzero(counts[1:]) + 1
        return _denoise(g, colors[counts[colors].argmin()])


def candidates(demos):
    if not demos or any(x.shape != y.shape for x, y in demos):
        return {}
    return {
        "relations_" + name: rule
        for name, rule in _rules(demos)
        if all(np.array_equal(rule(x), y) for x, y in demos)
    }
