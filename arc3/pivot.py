"""Place linked markers by controlling the centroid of each handle group."""

import numpy as np


def pivot(g):
    rng = np.random.default_rng(0)
    groups = []
    dy, dx = np.where(np.abs(np.arange(-3, 4)[:, None]) + np.abs(np.arange(-3, 4)) == 4)
    rings = np.lib.stride_tricks.sliding_window_view(g, (7, 7))[:, :, dy, dx]
    for y, x in np.argwhere(g == 6):
        if not 2 <= x < 62 or not 2 <= y < 62:
            continue
        colors = set(g[y - 2 : y + 3, x - 2 : x + 3].ravel()) - {1, 5, 6}
        if g[y, x + 1] <= 6 or not colors or min(colors) < 7:
            continue
        color = g[y + 2, x]
        marks = np.argwhere(g == color)
        ends = np.array(
            [
                p
                for p in marks
                if 1 < p[1] < 63
                and g[p[0], p[1] + 1] in (0, 3)
                and g[p[0], p[1] - 1] in (0, 3)
            ]
        )
        if not len(ends):
            continue
        options = [
            p + 3
            for p in np.argwhere((rings > 5).all(2))
            if set(rings[tuple(p)]) == colors
        ]
        if len(options) != 1:
            continue
        target = options[0]
        groups.append((color, ends, target))
    if 4 in g:
        from itertools import combinations

        # Blank markers must collect the colored sectors before visiting the ring.
        balls = np.argwhere(g == 4)
        patches = np.lib.stride_tricks.sliding_window_view(g, (5, 5))
        supplies = {}
        slots = []
        for y, x in np.argwhere(((patches == 0) | (patches > 5)).sum((2, 3)) == 21):
            center = np.array([y + 2, x + 2])
            tile = patches[y, x]
            if tile.max() > 5:
                supplies[tile.max()] = center
            else:
                ends = next(
                    (
                        np.array(ps)
                        for k in range(2, 6)
                        for ps in combinations(balls, k)
                        if np.array_equal(np.sum(ps, axis=0) // k, center)
                    ),
                    None,
                )
                if ends is None:
                    return
                slots.append(ends)

        options = [
            (p + 3, set(rings[tuple(p)]))
            for p in np.argwhere((rings > 5).all(2))
            if set(rings[tuple(p)]) <= supplies.keys()
        ]

        for ends, (target, cols) in zip(slots, sorted(options, key=lambda r: r[0][1])):
            for p in sorted(
                [supplies[c] for c in cols], key=lambda a: -np.linalg.norm(a - target)
            ) + [target]:
                groups.append((4, ends, p))
    for col, ends, target in sorted(groups, key=lambda item: len(item[1])):
        n = len(ends)
        for it in range(10):
            if np.array_equal(ends.sum(0) // n, target):
                break
            # Try displacing a subset of the handles to place their centroid on the ring.
            free = (g == 5) | (g == 1)
            if col == 4:
                free &= (
                    np.lib.stride_tricks.sliding_window_view(np.pad(g, 2), (5, 5)) != 2
                ).all((2, 3))
            valid = free
            valid[:3] = valid[-3:] = False
            valid[:, :3] = valid[:, -3:] = False
            freepoints = np.argwhere(valid)
            for k in range(1, n + 1):
                m = 24000
                idx = rng.random((m, n)).argsort(axis=1)[:, :k]
                total = (
                    target * n
                    - ends.sum(0)
                    + ends[idx].sum(1)
                    + rng.integers(n, size=(m, 2))
                )
                ctr = total // k
                trial = ctr[:, None, :] + rng.integers(-15, 16, (m, k, 2))
                if k == n:
                    candidates = freepoints[(np.abs(freepoints - target) <= 14).all(1)]
                    if not len(candidates):
                        return
                    trial = candidates[rng.integers(len(candidates), size=(m, k))]
                # Solve the last coordinate exactly, then check intermediate centroids.
                trial[:, -1, :] = total - trial[:, :-1, :].sum(1)
                inside = valid[tuple(trial.clip(0, 63).transpose(2, 0, 1))].all(1)
                orig = ends[idx]
                now = (ends.sum(0) + (trial - orig).cumsum(1)) // n
                for off in [
                    (0, 0),
                    (2, 0),
                    (-2, 0),
                    (0, 2),
                    (0, -2),
                    (-1, -2),
                    (1, 2),
                    (2, -1),
                    (-2, 1),
                ]:
                    if col != 4:
                        inside &= (
                            g[tuple((now + off).clip(0, 63).transpose(2, 0, 1))] != 10
                        ).all(1)
                for j in np.where(inside)[0][:500]:
                    if any(max(abs(p - q)) < 4 for p in trial[j] for q in ends):
                        continue
                    if any(
                        max(abs(p - q)) < 4
                        for i, p in enumerate(trial[j])
                        for q in trial[j, :i]
                    ):
                        continue
                    break
                else:
                    continue
                break
            else:
                return
            for i, p in zip(idx[j], trial[j]):
                y, x = ends[i]
                if g[y, x + 1] != 0:
                    g = yield (x, y)
                g = yield tuple(p[::-1])
                if g[tuple(p)] != col:
                    break
                ends[i] = p
