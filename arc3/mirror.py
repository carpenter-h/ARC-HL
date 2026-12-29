"""Match yellow targets using movable objects and their reflected copies."""

import numpy as np


def mirror(g):
    from itertools import product

    a = g[:63:3, :63:3]
    y0 = int((a == 10).sum(1).argmax()) if (a == 10).sum(1).max() > 5 else None
    x0 = int((a == 10).sum(0).argmax()) if (a == 10).sum(0).max() > 5 else None
    targets = set(map(tuple, np.argwhere(a == 11).tolist()))
    dots = set(map(tuple, np.argwhere(a == 5).tolist()))
    parts = []
    while dots:
        part = [dots.pop()]
        for y, x in part:
            for i in range(y - 1, y + 2):
                for j in range(x - 1, x + 2):
                    if (i, j) in dots:
                        dots.remove((i, j))
                        part.append((i, j))
        parts.append(part)

    best = 400
    result = None

    def axis(arr, p):
        if p is not None:
            centers = arr[3 * p + 1, 1:63:3]
            if 9 in centers or 0 in centers:
                return range(21)
        return [p]

    for y, x in product(axis(g, y0), axis(g.T, x0)):

        def fold(r, c, y=y, x=x):
            return (
                abs(r - y) if y is not None else r,
                abs(c - x) if x is not None else c,
            )

        # Folding every target across each axis groups equivalent cells. A
        # single object pixel can cover an entire group of reflected targets.
        need = {fold(*p) for p in targets}
        if len(need) > sum(map(len, parts)):
            continue
        axes = []
        for n, p, v in [(0, y0, y), (1, x0, x)]:
            if p is not None:
                axes.append(
                    (
                        [
                            (p, i) if not n else (i, p)
                            for i in range(21)
                            if (a[p, i] if not n else a[i, p]) == 10
                        ],
                        (v - p, 0) if not n else (0, v - p),
                    )
                )
        choices = []
        for part in parts:
            candidates = []
            ys, xs = zip(*part)
            for i in range(-min(ys), 21 - max(ys)):
                for j in range(-min(xs), 21 - max(xs)):
                    mask = {fold(r + i, c + j) for r, c in part} & need
                    if mask and len(mask) + sum(map(len, parts)) - len(part) >= len(
                        need
                    ):
                        candidates.append((mask, part, (i, j)))
            choices.append(candidates)
        for combo in product(*choices):
            if need - set().union(*(t[0] for t in combo)):
                continue
            plan = axes + [(p, shift) for _, p, shift in combo]
            cost = sum(abs(i) + abs(j) for _, (i, j) in plan)
            if cost < best:
                best = cost
                result = plan
    if not result:
        return

    for idx, (group, (i, j)) in enumerate(result):
        tag = 10 if idx < int(y0 is not None) + int(x0 is not None) else 5
        if not i and not j:
            continue
        if not all(
            g[3 * r + 1, 3 * c + 1] == 0 and g[3 * r, 3 * c] == tag for r, c in group
        ):
            r, c = next(((r, c) for r, c in group if g[3 * r, 3 * c] == tag), group[0])
            g = yield (3 * c + 1, 3 * r + 1)
        for act in [2 if i > 0 else 1] * abs(i) + [4 if j > 0 else 3] * abs(j):
            g = yield act
