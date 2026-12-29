"""Fixed object rules. Zero is background and ties favor the first cell in row order."""

import numpy as np


def crop_foreground(grid):
    rows, cols = np.nonzero(grid)
    if not rows.size:
        return None
    return grid[rows.min() : rows.max() + 1, cols.min() : cols.max() + 1]


def remove_isolated(grid):
    """Erase pixels with no same-color neighbor sharing an edge."""
    keep = np.zeros(grid.shape, dtype=bool)
    horizontal = grid[:, 1:] == grid[:, :-1]
    vertical = grid[1:] == grid[:-1]
    keep[:, 1:] |= horizontal
    keep[:, :-1] |= horizontal
    keep[1:] |= vertical
    keep[:-1] |= vertical
    return np.where(keep, grid, 0)


def _colors(grid):
    groups = {}
    for row, col in zip(*np.nonzero(grid)):
        groups.setdefault(grid[row, col], []).append((row, col))
    return groups.values()


def _components(grid, monochrome):
    """Flood fill edge-connected pixels, optionally stopping at color changes."""
    height, width = grid.shape
    remaining = grid.tolist()
    for row in range(height):
        for col in range(width):
            color = remaining[row][col]
            if not color:
                continue
            remaining[row][col] = 0
            cells = [(row, col)]
            # Appending to the list extends the traversal until the region is exhausted.
            for r, c in cells:
                for i, j in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                    if 0 <= i < height and 0 <= j < width:
                        value = remaining[i][j]
                        if value and (not monochrome or value == color):
                            cells.append((i, j))
                            remaining[i][j] = 0
            yield cells


def _extract(grid, groups, select):
    """Return only the selected pixels on their smallest enclosing canvas."""
    cells = select(groups, key=len, default=None)
    if not cells:
        return None
    rows, cols = np.asarray(cells).T
    result = np.zeros((np.ptp(rows) + 1, np.ptp(cols) + 1), dtype=grid.dtype)
    result[rows - rows.min(), cols - cols.min()] = grid[rows, cols]
    return result


RULES = {
    "crop_foreground": crop_foreground,
    "remove_isolated": remove_isolated,
    "extract_largest_color": lambda g: _extract(g, _colors(g), max),
    "extract_smallest_color": lambda g: _extract(g, _colors(g), min),
    "extract_largest_component": lambda g: _extract(g, _components(g, True), max),
    "extract_smallest_component": lambda g: _extract(g, _components(g, True), min),
    "extract_largest_object": lambda g: _extract(g, _components(g, False), max),
    "extract_smallest_object": lambda g: _extract(g, _components(g, False), min),
}
