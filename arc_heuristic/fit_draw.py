"""Fit one drawing operation that alters only cells of a single background color."""

from functools import partial

import numpy as np

from .objects import _components


def _holes(empty):
    """An enclosed region has no edge-connected path to the border."""
    h, w = empty.shape
    result = np.zeros_like(empty)
    for cells in _components(empty, False):
        if all(0 < r < h - 1 and 0 < c < w - 1 for r, c in cells):
            result[tuple(zip(*cells))] = True
    return result


def _masks(markers):
    """Candidate stencils, each computed directly from the original markers."""
    padded = np.pad(markers, 1)
    cross = (
        padded[1:-1, :-2] | padded[1:-1, 2:] | padded[:-2, 1:-1] | padded[2:, 1:-1]
    )
    corners = padded[:-2, :-2] | padded[2:, :-2] | padded[:-2, 2:] | padded[2:, 2:]
    yield "neighbors4", cross
    yield "corners", corners
    yield "neighbors8", cross | corners

    # Group cells by line. A segment covers the span between its outermost markers.
    r, c = np.indices(markers.shape)

    def project(line, position):
        low = np.full(line.max() + 1, max(markers.shape))
        high = np.full_like(low, -1)
        np.minimum.at(low, line[markers], position[markers])
        np.maximum.at(high, line[markers], position[markers])
        lines = high[line] >= 0
        spans = (low[line] <= position) & (position <= high[line])
        return lines, spans

    rows, cols = project(r, c), project(c, r)
    diagonal = project(r - c + markers.shape[1] - 1, r)
    antidiagonal = project(r + c, r)
    for name, (lines, spans) in (
        ("rows", rows),
        ("cols", cols),
        ("cross", (rows[0] | cols[0], rows[1] | cols[1])),
        ("diagonal", diagonal),
        ("antidiagonal", antidiagonal),
        ("x", (diagonal[0] | antidiagonal[0], diagonal[1] | antidiagonal[1])),
    ):
        yield "line_" + name, lines
        yield "join_" + name, spans


def _draw(grid, *, bg, ink, marker, mode):
    empty = grid == bg
    if mode == "holes":
        mask = _holes(empty)
    else:
        markers = ~empty if marker is None else grid == marker
        mask = next(mask for name, mask in _masks(markers) if name == mode)
    return np.where(empty & mask, ink, grid)


def candidates(demos):
    """Infer background, ink, marker and geometry. Keep exact fits only."""
    changes = set()
    for grid, target in demos:
        if grid.shape != target.shape:
            return {}
        diff = grid != target
        changes.update(zip(grid[diff].tolist(), target[diff].tolist()))
    if len(changes) != 1:
        return {}
    bg, ink = changes.pop()

    # A specific marker must be present whenever the operation changes a cell.
    changed = [(g, y) for g, y in demos if not np.array_equal(g, y)]
    common = set.intersection(*(set(g.ravel().tolist()) for g, _ in changed)) - {bg}
    grid, target = changed[0]
    empty = grid == bg
    required = grid != target
    fits = {}

    def consider(mode, marker, mask):
        if not np.array_equal(mask & empty, required):
            return
        rule = partial(_draw, bg=bg, ink=ink, marker=marker, mode=mode)
        if all(np.array_equal(rule(g), y) for g, y in demos):
            source = "any" if marker is None else str(marker)
            fits[f"draw_{mode}_bg{bg}_ink{ink}_from{source}"] = rule

    consider("holes", None, _holes(empty))
    for marker in [None, *sorted(common)]:
        for mode, mask in _masks(~empty if marker is None else grid == marker):
            consider(mode, marker, mask)
    return fits
