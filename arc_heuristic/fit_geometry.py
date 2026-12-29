"""Infer a single geometric operation from exact demonstration matches."""

from functools import partial

import numpy as np

from .geometry import _tile


def _scale(grid, rows, cols):
    h, w = grid.shape
    if max(h * rows, w * cols) > 30:
        return None
    return grid.repeat(rows, axis=0).repeat(cols, axis=1)


def _sample(grid, rows, cols, i, j):
    h, w = grid.shape
    if h % rows or w % cols:
        return None
    return grid[i::rows, j::cols]


def _crop(grid, margins):
    top, bottom, left, right = margins
    h, w = grid.shape
    if h <= top + bottom or w <= left + right:
        return None
    return grid[top : h - bottom, left : w - right]


def _aligned(grid, h, w, row_anchor, col_anchor):
    if grid.shape[0] < h or grid.shape[1] < w:
        return None
    # Anchors 0, 1, 2 mean start, center (round down), end.
    i = (grid.shape[0] - h) * row_anchor // 2
    j = (grid.shape[1] - w) * col_anchor // 2
    return grid[i : i + h, j : j + w]


def _shift(grid, dy, dx):
    """Translate nonzero cells, clipping at the grid boundary."""
    h, w = grid.shape
    i, j = np.nonzero(grid)
    keep = (i + dy >= 0) & (i + dy < h) & (j + dx >= 0) & (j + dx < w)
    out = np.zeros_like(grid)
    out[i[keep] + dy, j[keep] + dx] = grid[i[keep], j[keep]]
    return out


def _crops(demos):
    x, y = demos[0]
    h, w = y.shape
    dh, dw = x.shape[0] - h, x.shape[1] - w
    if all(a.shape == (b.shape[0] + dh, b.shape[1] + dw) for a, b in demos):
        # Find common offsets without generating a rule for each possible window.
        offsets = np.ones((dh + 1, dw + 1), dtype=bool)
        for a, b in demos:
            windows = np.lib.stride_tricks.sliding_window_view(a, b.shape)
            offsets &= (windows == b).all(axis=(-2, -1))
        if offsets.any():
            i, j = map(int, np.argwhere(offsets)[0])
            margins = i, dh - i, j, dw - j
            if margins != (1, 1, 1, 1):  # Already covered by strip_border.
                name = "geo_crop_" + "_".join(map(str, margins))
                yield name, partial(_crop, margins=margins)
        return
    if all(b.shape == (h, w) for _, b in demos):
        for i, vertical in enumerate(("top", "middle", "bottom")):
            for j, horizontal in enumerate(("left", "center", "right")):
                rule = partial(_aligned, h=h, w=w, row_anchor=i, col_anchor=j)
                if all(np.array_equal(rule(a), b) for a, b in demos):
                    yield f"geo_crop_{h}x{w}_{vertical}_{horizontal}", rule
                    return


def candidates(demos):
    """Return fitted rules in deterministic order, excluding V1 duplicates."""
    if not demos:
        return {}
    x, y = demos[0]
    h, w = x.shape
    oh, ow = y.shape
    rules = {}
    if all(a.shape == b.shape for a, b in demos):
        for a, b in demos:
            if a.any() and b.any():
                dy, dx = map(int, np.argwhere(b).min(0) - np.argwhere(a).min(0))
                if dy or dx:
                    rules[f"geo_shift_{dy}_{dx}"] = partial(_shift, dy=dy, dx=dx)
                break
    elif (oh > h or ow > w) and oh % h == ow % w == 0:
        rows, cols = oh // h, ow // w
        if (rows, cols) not in ((2, 2), (3, 3)):
            rules[f"geo_scale_{rows}x{cols}"] = partial(_scale, rows=rows, cols=cols)
            if (rows, cols) not in ((1, 2), (2, 1)):
                rules[f"geo_tile_{rows}x{cols}"] = _tile(rows, cols)
    elif all(a.shape[0] >= b.shape[0] and a.shape[1] >= b.shape[1] for a, b in demos):
        rows, cols = h // oh, w // ow
        if all(a.shape == (b.shape[0] * rows, b.shape[1] * cols) for a, b in demos):
            phases = np.ones((rows, cols), dtype=bool)
            for a, b in demos:
                blocks = a.reshape(b.shape[0], rows, b.shape[1], cols)
                phases &= (blocks == b[:, None, :, None]).all(axis=(0, 2))
            if phases.any():
                i, j = map(int, np.argwhere(phases)[0])
                rules[f"geo_sample_{rows}x{cols}_{i}_{j}"] = partial(
                    _sample, rows=rows, cols=cols, i=i, j=j
                )
        rules.update(_crops(demos))
    return {
        name: rule
        for name, rule in rules.items()
        if all(np.array_equal(rule(a), b) for a, b in demos)
    }
