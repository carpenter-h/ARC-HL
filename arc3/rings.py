"""Infer tile permutations by probing the controls."""

import numpy as np

from arc_heuristic.objects import _components


def rings(g):

    def find(k):
        return [
            (int(np.mean(x)), int(np.mean(y)))
            for c in _components(g == k, False)
            if len(c) > 5
            for y, x in [zip(*c)]
            if min(x) > 0
        ]

    red, green = find(8), find(14)
    if not green:
        return
    both = bool(red)
    if not red:
        red = green
    d = 2 if (g == 8).sum() / len(red) > 18 else 1
    points = []
    for y, x in np.argwhere(~np.isin(g, [3, 4, 5, 8, 14])):
        k = g[y, x]
        if (
            3 < y < 64 - 2 * d
            and d <= x < 64 - 2 * d
            and g[y - 1, x] != k
            and g[y, x - 1] != k
            and (g[y : y + 2 * d, x : x + 2 * d] == k).all()
        ):
            points.append((int(y), int(x)))
    goals = {
        i: int(g[y - d, x - d])
        for i, (y, x) in enumerate(points)
        if g[y - d, x - d] != 4
        and g[y - d, x - d]
        == g[y + 2 * d, x + 2 * d]
        == g[y - d, x + 2 * d]
        == g[y + 2 * d, x - d]
    }
    if not goals:
        return

    def observe(g):
        return [int(g[p]) for p in points]

    moves = []
    # Repeated crosses share one horizontal and one vertical cycle.
    if (
        both
        and len(red) >= 4
        and len({x for x, _ in red}) < len(red)
        and len({y for _, y in red}) < len(red)
    ):
        controls = []
        for axis, step in ((0, 1), (1, -1)):
            # Concatenate the aligned arms in reading order, wrapping at the end.
            lines = {b[1 - axis] for b in red} & {b[1 - axis] for b in green}
            run = sorted(
                (i for i, p in enumerate(points) if p[axis] in lines),
                key=lambda i: points[i][::step],
            )
            for sign, keys in ((1, red), (-1, green)):
                key = next(b for b in keys if b[1 - axis] == points[run[0]][axis])
                perm = list(range(len(points)))
                for j, i in enumerate(run):
                    perm[i] = run[(j + step * sign) % len(run)]
                moves.append((perm, key))
    else:
        controls = red
    for button in controls:
        if not both and len(points) >= 24:
            # Radial shift and rotation on each wheel, and one global swap.
            moves.clear()
            dirs = [
                (-1, -1),
                (-1, 0),
                (-1, 1),
                (0, 1),
                (1, 1),
                (1, 0),
                (1, -1),
                (0, -1),
            ]

            def wheel(y, x, dirs=dirs):
                return [[(y + i * d, x + j * d) for i, j in dirs] for d in [3, 6, 9]]

            spare = set(green)
            exchanges = []
            for y in range(9, 55, 1):
                for x in range(9, 55):
                    if (y - 9, x) not in points:
                        continue
                    grid = wheel(y, x)
                    if not all(p in points for row in grid for p in row):
                        continue
                    for i, j in [(0, 12), (12, 0)]:
                        key = min(
                            spare,
                            key=lambda a, y=y, x=x, i=i, j=j: (
                                abs(a[1] - y - i) + abs(a[0] - x - j)
                            ),
                        )
                        spare.remove(key)
                        perm = list(range(len(points)))
                        for t, row in enumerate(grid):
                            for h, p in enumerate(row):
                                perm[points.index(p)] = points.index(
                                    grid[(t - 1) % 3][h] if j else row[(h + 1) % 8]
                                )
                        moves.append((perm, key))
                    for p in grid[-1]:
                        for k in goals:
                            if (
                                max(abs(p[0] - points[k][0]), abs(p[1] - points[k][1]))
                                <= 3
                            ):
                                exchanges.append((k, points.index(p)))
            if moves and len(spare) == 1:
                perm = list(range(len(points)))
                for i, j in exchanges:
                    perm[i], perm[j] = j, i
                moves.append((perm, spare.pop()))
                break
        inverse = (
            min(
                green,
                key=lambda t, button=button: (t[1] != button[1], abs(t[0] - button[0])),
            )
            if len(red) < 4
            else min(
                green,
                key=lambda t, button=button: (t[0] != button[0], abs(t[1] - button[1])),
            )
            if not any(t[1] == button[1] for t in green)
            else min(
                green,
                key=lambda t, button=button: (
                    t[1] != button[1],
                    t[0] < button[0],
                    abs(t[0] - button[0]),
                ),
            )
        )
        # Pair source and destination tiles by their color histories.
        obs = [observe(g)]
        for _ in range(3 if len(red) < 4 else 2):
            g = yield button
            obs.append(observe(g))
        prev = [tuple(k) for k in zip(*obs[:-1])]
        post = [tuple(k) for k in zip(*obs[1:])]
        perm = [None] * len(points)
        for key in set(prev):
            before = [i for i, k in enumerate(prev) if k == key]
            after = [i for i, k in enumerate(post) if k == key]
            if len(before) != len(after):
                return

            def cost(i, j):
                y, x = points[i]
                r, c = points[j]
                return max(abs(y - r), abs(x - c))

            while before:
                _, i, j = min((cost(i, j), i, j) for i in before for j in after)
                perm[j] = i
                before.remove(i)
                after.remove(j)
        moves.append((perm, button))
        if both:
            moves.append(([perm.index(i) for i in range(len(perm))], inverse))
    # Search backward from target indices, ignoring irrelevant tiles.
    initial = tuple(goals)
    queue = [(initial, [])]
    seen = {initial}
    values = observe(g)
    for state, path in queue:
        if all(values[p] == k for p, k in zip(state, goals.values())):
            for a in path:
                g = yield a
            return
        if len(queue) > 200000:
            break
        for perm, a in moves:
            new = tuple(perm[p] for p in state)
            if new not in seen:
                seen.add(new)
                queue.append((new, [a] + path))
