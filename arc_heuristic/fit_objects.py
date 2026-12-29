"""Fit an object selector and its extraction mode using demonstration pairs."""

from collections import Counter
from functools import partial

import numpy as np

from .objects import _colors, _components


def _regions(grid, grouping):
    groups = _colors(grid) if grouping == "color" else _components(grid, grouping == "mono")
    for cells in groups:
        rows, cols = np.asarray(cells).T
        top, left = rows.min(), cols.min()
        box = grid[top : rows.max() + 1, left : cols.max() + 1]
        isolated = np.zeros_like(box)
        isolated[rows - top, cols - left] = grid[rows, cols]
        yield isolated, box


def _selections(regions, grouping):
    """Emit only unambiguous selections. Shape ignores color but keeps orientation."""
    if not regions:
        return
    sizes = [np.count_nonzero(obj) for obj, _ in regions]
    largest, smallest = max(sizes), min(sizes)
    shapes = [(obj.shape, (obj != 0).tobytes()) for obj, _ in regions]
    frequencies = Counter(shapes)
    properties = {
        "largest": [s == largest for s in sizes],
        "smallest": [s == smallest for s in sizes],
        "unique_shape": [frequencies[s] == 1 for s in shapes],
        "symmetric": [
            np.array_equal(obj, obj[::-1]) or np.array_equal(obj, obj[:, ::-1])
            for obj, _ in regions
        ],
    }
    properties["asymmetric"] = [not value for value in properties["symmetric"]]
    for name, matches in properties.items():
        if len(regions) > 1 and matches.count(True) == 1:
            yield name, regions[matches.index(True)]
    if len(regions) == 1:
        yield "only", regions[0]
    size_counts = Counter(sizes)
    for size, region in zip(sizes, regions):
        if len(regions) > 1 and size_counts[size] == 1:
            yield f"size{size}", region
        if grouping == "color":
            obj, _ = region
            yield f"value{obj[obj != 0][0]}", region


def _outputs(grid, grouping):
    regions = list(_regions(grid, grouping))
    for name, (obj, box) in _selections(regions, grouping):
        # V1 already extracts isolated regions by largest/smallest pixel count.
        if name not in ("largest", "smallest"):
            yield f"{name}_isolated", obj
        yield f"{name}_box", box
        if min(box.shape) >= 3:
            yield f"{name}_interior", box[1:-1, 1:-1]
        if grouping != "mixed" and not name.startswith("value"):
            yield f"{name}_pixel", obj[obj != 0][:1].reshape(1, 1)


def _predict(grid, grouping, key):
    return dict(_outputs(grid, grouping)).get(key)


def candidates(demos):
    """Intersect exact selectors across all examples before seeing any test input."""
    if not demos or any(
        y.shape[0] > x.shape[0] or y.shape[1] > x.shape[1]
        or not np.isin(y[y != 0], x).all()
        for x, y in demos
    ):
        return {}
    rules = {}
    for grouping in ("color", "mono", "mixed"):
        keys = None
        for x, y in demos:
            keys = [
                key
                for key, prediction in _outputs(x, grouping)
                if (keys is None or key in keys) and np.array_equal(prediction, y)
            ]
            if not keys:
                break
        for key in keys:
            rules[f"obj_{grouping}_{key}"] = partial(_predict, grouping=grouping, key=key)
    return rules
