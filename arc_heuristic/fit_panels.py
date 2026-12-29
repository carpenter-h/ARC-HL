"""Infer a pointwise operation across aligned, equal-sized panels."""

from functools import partial

import numpy as np


def _panels(grid, axis, gap, count):
    length, rem = divmod(grid.shape[axis] - gap * (count - 1), count)
    if rem or length <= 0:
        return None
    return [grid.take(range(i, i + length), axis=axis)
            for i in range(0, grid.shape[axis], length + gap)]


def _occupancy(panels):
    # Bit i means panel i contains a nonzero pixel here.
    return sum((p != 0).astype(int) << i for i, p in enumerate(panels))


def _combine(grid, axis, gap, count, mode):
    panels = _panels(grid, axis, gap, count)
    if panels is None:
        return None
    if isinstance(mode, np.ndarray):
        return mode[_occupancy(panels)]
    if mode == "last":
        panels.reverse()
    return np.select([p != 0 for p in panels], panels, 0)


def _truth_table(examples, count):
    table = np.zeros(2**count, dtype=int)
    bits = np.concatenate([_occupancy(p).ravel() for p, _ in examples])
    outputs = np.concatenate([y.ravel() for _, y in examples])
    for key in np.unique(bits):
        colors = outputs[bits == key]
        if not np.all(colors == colors[0]):
            return None
        table[key] = colors[0]
    return table


def candidates(demos):
    rules = {}
    for axis in (0, 1):
        for count in (2, 3):
            x, y = demos[0]
            gap, rem = divmod(x.shape[axis] - count * y.shape[axis], count - 1)
            if rem or gap not in (0, 1):
                continue
            examples = [(_panels(x, axis, gap, count), y) for x, y in demos]
            if any(p is None or p[0].shape != y.shape for p, y in examples):
                continue
            prefix = f"panel_axis{axis}_{count}_gap{gap}"
            for mode in ("first", "last"):
                rule = partial(_combine, axis=axis, gap=gap, count=count, mode=mode)
                if all(np.array_equal(rule(x), y) for x, y in demos):
                    rules[f"{prefix}_{mode}"] = rule
            table = _truth_table(examples, count)
            if table is not None:
                params = "".join(map(str, table))
                rules[f"{prefix}_lut{params}"] = partial(
                    _combine, axis=axis, gap=gap, count=count, mode=table
                )
    return rules
