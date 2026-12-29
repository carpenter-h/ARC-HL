"""Synthesize object programs: group cells, choose a paint region and infer its color."""

from collections import Counter
from functools import partial

import numpy as np

from .objects import _colors, _components


def _groups(grid, grouping):
    if grouping == "color":
        return list(_colors(grid))
    if grouping == "empty":
        return list(_components(grid == 0, True))
    if grouping == "mono":
        return list(_components(grid, True))
    if grouping == "minority":
        background = np.bincount(grid.ravel()).argmax()
        return list(_components(np.where(grid == background, 0, grid + 1), True))
    # Diagonal connectivity also joins objects touching at a single corner.
    remaining = set(zip(*np.nonzero(grid)))
    groups = []
    for root in sorted(remaining):
        if root not in remaining:
            continue
        cells = [root]
        remaining.remove(root)
        for r, c in cells:
            for i in range(r - 1, r + 2):
                for j in range(c - 1, c + 2):
                    if (i, j) in remaining and grid[i, j] == grid[root]:
                        remaining.remove((i, j))
                        cells.append((i, j))
        groups.append(cells)
    return groups


def _describe(grid, cells):
    rows, cols = np.asarray(cells).T
    r, c, rr, cc = rows.min(), cols.min(), rows.max(), cols.max()
    mask = np.zeros((rr - r + 1, cc - c + 1), dtype=bool)
    mask[rows - r, cols - c] = True
    shape = (mask.shape, mask.tobytes())
    h, w = mask.shape
    holes = 0
    if min(h, w) >= 3 and not mask.all():
        for gap in _components(~mask, True):
            if all(0 < i < h - 1 and 0 < j < w - 1 for i, j in gap):
                holes += 1
    occupied = set(cells)
    tips, adjacent = [], set()
    for a, b in cells:
        neighbors = []
        for i, j in ((a - 1, b), (a + 1, b), (a, b - 1), (a, b + 1)):
            if (i, j) in occupied:
                neighbors.append((a - i, b - j))
            elif 0 <= i < len(grid) and 0 <= j < grid.shape[1] and grid[i, j]:
                adjacent.add(int(grid[i, j]))
        if len(neighbors) == 1:
            tips.append(neighbors[0])
    edge = r == 0 or c == 0 or rr + 1 == len(grid) or cc + 1 == grid.shape[1]
    features = {
        "all": 1,
        "singleton": int(len(cells) == 1),
        "edge": int(edge),
        "holes": holes,
        "solid": int(mask.all()),
        "enclosed_square": int(not edge and h == w and mask.all()),
        "symmetric": int(
            np.array_equal(mask, mask[::-1]) or np.array_equal(mask, mask[:, ::-1])
        ),
        "parity": w % 2,
        "tips": sum(i * j for i, j in zip(*tips)) if len(tips) == 2 else 2,
        "touch": 10 * int(grid[cells[0]]) + next(iter(adjacent))
        if len(adjacent) == 1
        else -1,
        "color": int(grid[cells[0]]),
    }
    return (r, c, rr, cc), shape, features


def _regions(grid, grouping, action):
    groups = _groups(grid, grouping)
    info = [_describe(grid, cells) for cells in groups]
    sizes = sorted(set(map(len, groups)), reverse=True)
    shapes = Counter(shape for _, shape, _ in info)
    counts = Counter(map(len, groups))
    for cells, (bounds, shape, props) in zip(groups, info):
        r, c, rr, cc = bounds
        n = len(cells)
        props.update(
            unique=int(shapes[shape] == 1),
            frequency=counts[n],
            extreme=int(n == sizes[0]) - int(n == sizes[-1]),
            rank=sizes.index(n) + 1,
            height=rr - r + 1,
            width=cc - c + 1,
            area=n,
        )
        if action == "pixels":
            coords = tuple(zip(*cells))
        else:
            if action == "halo":
                r, c = max(0, r - 1), max(0, c - 1)
                rr, cc = min(len(grid) - 1, rr + 1), min(grid.shape[1] - 1, cc + 1)
            elif action == "floor":
                r = rr = len(grid) - 1
                c = cc = (c + cc) // 2
            rows, cols = np.nonzero(grid[r : rr + 1, c : cc + 1] == 0)
            if not len(rows):
                continue
            coords = (rows + r, cols + c)
        yield coords, props


def _predict(grid, grouping, action, feature, mapping):
    result = grid.copy()
    for coords, props in _regions(grid, grouping, action):
        color = mapping.get(props[feature])
        if color is not None:
            result[coords] = props["color"] if color == "self" else color
    return result


def _fit(demos, grouping, action):
    # Each painted region must be uniform in the output. Untouched regions may
    # retain their input colors, even if other regions change.
    samples = []
    for x, y in demos:
        uncovered = x != y
        for coords, props in _regions(x, grouping, action):
            values = y[coords]
            if not np.all(values == values[0]):
                return
            samples.append((props, int(values[0]), np.any(x[coords] != values)))
            uncovered[coords] = False
        if uncovered.any():
            return
    if not samples:
        return
    for feature in samples[0][0]:
        keys = {p[feature] for p, _, changed in samples if changed}
        if not keys or len(keys) > 6:
            continue
        mapping = {}
        for key in sorted(keys):
            matches = [(p["color"], v) for p, v, _ in samples if p[feature] == key]
            if all(src == dst for src, dst in matches):
                mapping[key] = "self"
            elif len({dst for _, dst in matches}) == 1:
                mapping[key] = matches[0][1]
            else:
                break
        else:
            params = "_".join(f"{k}to{v}" for k, v in mapping.items())
            rule = partial(
                _predict,
                grouping=grouping,
                action=action,
                feature=feature,
                mapping=mapping,
            )
            yield len(mapping), f"synthobj_{grouping}_{action}_{feature}_{params}", rule


def _transfer(grid, source, erase):
    """Use another object's color, with all source values read before painting."""
    groups = list(_components(grid, True))
    if not groups:
        return grid.copy()
    result = grid.copy()
    if source == "reverse":
        ordered = sorted(groups, key=len)
        for target, donor in zip(ordered, reversed(ordered)):
            result[tuple(zip(*target))] = grid[donor[0]]
        return result

    info = [_describe(grid, cells) for cells in groups]
    boxes = [box for box, _, _ in info]
    if source in ("framed", "frame"):
        # A closed frame marks a template color. An open corner can itself
        # supply the paint color for copies of the template.
        frames = {
            i: j
            for i, (r, c, rr, cc) in enumerate(boxes)
            for j, (a, b, d, e) in enumerate(boxes)
            if i != j
            and a <= r
            and b <= c
            and d >= rr
            and e >= cc
            and (source == "frame" or info[j][2]["holes"])
        }
        donors = set(frames)
    else:
        size = 1 if source == "marker" else max(map(len, groups))
        donors = {i for i, group in enumerate(groups) if len(group) == size}
    for i, cells in enumerate(groups):
        coords = tuple(zip(*cells))
        if i in donors:
            if erase:
                result[coords] = 0
            continue
        r, c, rr, cc = boxes[i]
        distances = {}
        for j in sorted(donors):
            if source in ("framed", "frame") and info[j][1] != info[i][1]:
                continue
            a, b, d, e = boxes[j]
            distances[j] = max(a - rr, r - d, 0) + max(b - cc, c - e, 0)
        if distances:
            donor = min(distances, key=distances.get)
            if source == "frame":
                donor = frames[donor]
            result[coords] = grid[groups[donor][0]]
    return result


def candidates(demos):
    """Keep the shortest exact feature table for each segmentation and action."""
    if not demos or any(x.shape != y.shape for x, y in demos):
        return {}
    foreground = any(np.any((x != 0) & (x != y)) for x, y in demos)
    background = any(np.any((x == 0) & (x != y)) for x, y in demos)
    if not (foreground or background):
        return {}
    programs = []
    if not background:
        programs.extend((g, "pixels") for g in ("mono", "diagonal", "color"))
    if not foreground:
        programs.append(("empty", "pixels"))
        for action in ("gaps", "halo", "floor"):
            programs.extend((g, action) for g in ("mono", "color", "diagonal"))
    if all(np.bincount(x.ravel()).argmax() != 0 for x, _ in demos):
        programs.append(("minority", "pixels"))
    rules = {}
    if not background and all(np.isin(y[y != 0], x).all() for x, y in demos):
        for source in ("marker", "largest", "framed", "frame", "reverse"):
            for erase in (False, True) if source != "reverse" else (False,):
                rule = partial(_transfer, source=source, erase=erase)
                if all(np.array_equal(rule(x), y) for x, y in demos):
                    mode = "erase" if erase else "keep"
                    rules[f"synthobj_transfer_{source}_{mode}"] = rule
                    break
    best = []
    for grouping, action in programs:
        options = sorted(_fit(demos, grouping, action), key=lambda p: p[0])
        if options:
            best.append(options[0])
    for _, name, rule in sorted(best, key=lambda p: p[0]):
        rules[name] = rule
    return rules
