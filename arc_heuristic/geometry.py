"""Fixed, color-independent ARC grid transformations, in tie-break order."""

import numpy as np


def _strip_border(grid):
    if min(grid.shape) < 3:
        return None
    return grid[1:-1, 1:-1]


def _scale(factor):
    def upscale(grid):
        if max(grid.shape) * factor > 30:
            return None
        return grid.repeat(factor, axis=0).repeat(factor, axis=1)

    return upscale


def _tile(rows, cols):
    def tile(grid):
        height, width = grid.shape
        if max(height * rows, width * cols) > 30:
            return None
        return np.tile(grid, (rows, cols))

    return tile


def _mirror(vertical=0, horizontal=0):
    """Extend by reflection, with -1 before the grid and +1 after it."""

    def mirror(grid):
        height, width = grid.shape
        if (vertical and height > 15) or (horizontal and width > 15):
            return None
        rows = (height if vertical < 0 else 0, height if vertical > 0 else 0)
        cols = (width if horizontal < 0 else 0, width if horizontal > 0 else 0)
        return np.pad(grid, (rows, cols), mode="symmetric")

    return mirror


RULES = {
    "identity": lambda grid: grid,
    "flip_left_right": np.fliplr,
    "flip_up_down": np.flipud,
    "transpose": np.transpose,
    "reflect_anti_diagonal": lambda grid: grid[::-1, ::-1].T,
    "rotate_90_ccw": np.rot90,
    "rotate_180": lambda grid: np.rot90(grid, 2),
    "rotate_90_cw": lambda grid: np.rot90(grid, -1),
    "strip_border": _strip_border,
    "scale_2": _scale(2),
    "scale_3": _scale(3),
    "tile_1x2": _tile(1, 2),
    "tile_2x1": _tile(2, 1),
    "tile_2x2": _tile(2, 2),
    "tile_3x3": _tile(3, 3),
    "mirror_right": _mirror(horizontal=1),
    "mirror_left": _mirror(horizontal=-1),
    "mirror_down": _mirror(vertical=1),
    "mirror_up": _mirror(vertical=-1),
    "mirror_down_right": _mirror(1, 1),
    "mirror_down_left": _mirror(1, -1),
    "mirror_up_right": _mirror(-1, 1),
    "mirror_up_left": _mirror(-1, -1),
}
