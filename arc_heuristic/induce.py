"""Synthesize a shallow tree of per-cell tests and color expressions."""

from functools import lru_cache, partial

import numpy as np

from .objects import _components


def _ray(grid):
    """Color of the nearest nonzero cell strictly above each position."""
    padded = np.pad(grid, ((1, 0), (0, 0)))
    index = np.where(padded, np.arange(len(padded))[:, None], 0)
    return np.take_along_axis(padded, np.maximum.accumulate(index[:-1], axis=0), axis=0)


def _diagonal(grid):
    """Nearest nonzero color along the ray to the upper left."""
    result = np.zeros_like(grid)
    for r in range(1, len(grid)):
        previous = grid[r - 1, :-1]
        result[r, 1:] = np.where(previous, previous, result[r - 1, :-1])
    return result


def _features(grid):
    """Color expressions and extra input-only predicates. No absolute coordinates."""
    h, w = grid.shape
    colors = {"self": grid}
    padded = np.pad(grid, 1)
    offsets = {
        "n": (0, 1),
        "w": (1, 0),
        "s": (2, 1),
        "e": (1, 2),
        "nw": (0, 0),
        "sw": (2, 0),
        "se": (2, 2),
        "ne": (0, 2),
    }
    for key, (dr, dc) in offsets.items():
        colors[key] = padded[dr : dr + h, dc : dc + w]
    colors.update(
        above=_ray(grid),
        below=_ray(grid[::-1])[::-1],
        left=_ray(grid.T).T,
        right=_ray(grid[:, ::-1].T).T[:, ::-1],
        ray_nw=_diagonal(grid),
        ray_sw=_diagonal(grid[::-1])[::-1],
        ray_ne=_diagonal(grid[:, ::-1])[:, ::-1],
        ray_se=_diagonal(grid[::-1, ::-1])[::-1, ::-1],
        flip_h=grid[:, ::-1],
        flip_v=grid[::-1],
        turn=grid[::-1, ::-1],
    )
    counts = np.bincount(grid.ravel(), minlength=10)
    fg = np.flatnonzero(counts[1:]) + 1
    for name, extreme in (("common", np.max), ("rare", np.min)):
        winners = fg[counts[fg] == extreme(counts[fg])] if fg.size else fg
        colors[name] = np.full_like(grid, winners[0] if winners.size == 1 else 0)

    around = np.stack([colors[key] for key in offsets])
    tests = {
        "edges": np.count_nonzero(around[:4], axis=0),
        "corners": np.count_nonzero(around[4:], axis=0),
        "around": np.count_nonzero(around, axis=0),
        "like": (around[:4] == grid).sum(axis=0),
        "bend": ((colors["n"] | colors["s"]) != 0) & ((colors["w"] | colors["e"]) != 0),
        "row": np.broadcast_to(np.count_nonzero(grid, axis=1)[:, None], grid.shape),
        "col": np.broadcast_to(np.count_nonzero(grid, axis=0), grid.shape),
        "frequency": counts[grid],
        "between_h": (colors["left"] == colors["right"]) & (colors["left"] != 0),
        "between_v": (colors["above"] == colors["below"]) & (colors["above"] != 0),
        "area": np.zeros(grid.shape, int),
        "border": np.zeros(grid.shape, bool),
        "square": np.zeros(grid.shape, bool),
        "solid": np.zeros(grid.shape, bool),
        "symmetric": np.zeros(grid.shape, bool),
        "largest": np.zeros(grid.shape, bool),
        "smallest": np.zeros(grid.shape, bool),
    }
    # Offset by one to include connected background regions in the same pass.
    for cells in _components(grid + 1, True):
        r, c = zip(*cells)
        height, width = max(r) - min(r) + 1, max(c) - min(c) + 1
        tests["area"][r, c] = len(cells)
        tests["border"][r, c] = (
            min(r) == 0 or max(r) == h - 1 or min(c) == 0 or max(c) == w - 1
        )
        tests["square"][r, c] = height == width
        tests["solid"][r, c] = height * width == len(cells)
        cells = set(cells)
        axis = min(c) + max(c)
        tests["symmetric"][r, c] = all((i, axis - j) in cells for i, j in cells)
    if fg.size:
        area = tests["area"]
        sizes = area[grid != 0]
        tests["largest"] = (grid != 0) & (area == sizes.max())
        tests["smallest"] = (grid != 0) & (area == sizes.min())
    return colors, tests


def _bits(mask):
    return int.from_bytes(np.packbits(mask, bitorder="little"), "little")


def _fit(colors, tests, target):
    # Each set of training pixels fits in one Python integer. The search works
    # with intersections and population counts instead of repeatedly slicing arrays.
    full = (1 << target.size) - 1
    actions = {"self": colors["self"]}
    actions.update({str(k): k for k in np.unique(target)})
    actions.update(colors)
    hits = {}
    for name, value in actions.items():
        mask = _bits(target == value)
        if mask:
            hits.setdefault(mask, name)

    splits = {}
    for key, values in {**colors, **tests}.items():
        for value in np.unique(values):
            # Bound numeric thresholds even when objects contain hundreds of cells.
            if value > 9:
                continue
            op = "le" if key in ("area", "frequency", "row", "col") else "eq"
            mask = _bits(values <= value if op == "le" else values == value)
            if mask and mask != full and full ^ mask not in splits:
                splits.setdefault(mask, (key, op, int(value)))

    @lru_cache(maxsize=128)
    def solve(group, depth):
        for hit, name in hits.items():
            if group & hit == group:
                return 0, name
        if not depth:
            return None
        # Rank tests by the best pair of leaf actions they permit.
        ranked = {}
        for mask, condition in splits.items():
            yes = mask & group
            no = group ^ yes
            if not yes or not no or yes in ranked or no in ranked:
                continue
            score = max((yes & hit).bit_count() for hit in hits)
            score += max((no & hit).bit_count() for hit in hits)
            if score == group.bit_count():
                return 1, (condition, solve(yes, 0)[1], solve(no, 0)[1])
            ranked[yes] = score, condition
        if depth == 1:
            return None
        best = None
        for yes in sorted(ranked, key=lambda k: -ranked[k][0])[:3]:
            left = solve(yes, depth - 1)
            if left is not None:
                right = solve(group ^ yes, depth - 1)
                if right is not None:
                    size = 1 + left[0] + right[0]
                    if best is None or size < best[0]:
                        best = size, (ranked[yes][1], left[1], right[1])
                    if size == 2:
                        break
        return best

    result = solve(full, 4)
    solve.cache_clear()
    return None if result is None else result[1]


def _name(tree):
    if isinstance(tree, str):
        return tree
    (key, op, value), yes, no = tree
    return f"{key}_{op}{value}({_name(yes)}:{_name(no)})"


def _predict(grid, tree):
    colors, tests = _features(grid)
    features = {**colors, **tests}

    def visit(node):
        if isinstance(node, str):
            return int(node) if node.isdigit() else colors[node]
        (key, op, value), yes, no = node
        mask = features[key] <= value if op == "le" else features[key] == value
        return np.where(mask, visit(yes), visit(no))

    return np.broadcast_to(visit(tree), grid.shape).copy()


def candidates(demos):
    if not demos or any(x.shape != y.shape for x, y in demos):
        return {}
    groups = [_features(x) for x, _ in demos]
    colors, tests = (
        {
            k: np.concatenate([part[i][k].ravel() for part in groups])
            for k in groups[0][i]
        }
        for i in (0, 1)
    )
    tree = _fit(colors, tests, np.concatenate([y.ravel() for _, y in demos]))
    if tree is None:
        return {}
    return {"induce_" + _name(tree): partial(_predict, tree=tree)}
