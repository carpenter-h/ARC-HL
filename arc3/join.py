"""Bring reflected players together, using movable stops and pressure plates."""

import numpy as np


def join(g):
    y, x = np.argwhere(g == 10)[0]
    d = next(i for i in range(1, 10) if g[y + i, x] != 10)
    field = g[y % d : 63 : d, x % d : 63 : d].copy()
    for i, j in np.argwhere(g == 8):
        field[(i - y % d) // d, (j - x % d) // d] = 8

    start = tuple(sorted(map(tuple, np.argwhere(field == 10)), key=lambda p: p[1]))
    nodes = set(map(tuple, np.argwhere(np.isin(field, [5, 10, 8]))))

    def click(p):
        return int(p[1] * d + x % d + d // 2), int(p[0] * d + y % d + d // 2)

    obs = {p for p in nodes if field[p] != 8 and g[click(p)[::-1]] == 9}
    dirs = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    walls = {g[2, 0], g[2, -1]}
    buttons = {}
    doors = {}
    for p in np.ndindex(field.shape):
        col = field[p]
        if col not in walls | {5, 8, 10}:
            nodes.add(p)
            (
                doors
                if any(
                    field[r, c] == col
                    for r, c in [(p[0], p[1] + i) for i in [-1, 1]]
                    if 0 <= c < field.shape[1]
                )
                else buttons
            )[p] = col

    # Probe which player receives the unreflected command.
    right = np.asarray((yield 4))
    direct = int(
        np.argwhere(right == 10)[:, 1].min() < np.argwhere(g == 10)[:, 1].min()
    )
    yield 3

    def walk(blocked):
        queue = [(start, "", set())]
        seen = set()
        for state, path, used in queue:
            closed = {
                q
                for q in doors
                if doors[q] not in {buttons.get(z) for z in set(state) | blocked}
            }
            for i, (a, b) in enumerate(dirs, 1):
                new = tuple(
                    q
                    if (q := (y + a, x + (b if k == direct else -b))) in nodes
                    and q not in blocked
                    and q not in closed
                    else (y, x)
                    for k, (y, x) in enumerate(state)
                )
                if new in seen or any(field[q] == 8 for q in new):
                    continue
                cells = used | set(new)
                if len(set(new)) == 1:
                    return path + str(i), cells
                seen.add(new)
                queue.append((new, path + str(i), cells))

    def shift(p):
        moves = [(p, "")]
        checked = set(start) | obs
        for (r, c), route in moves:
            yield (r, c), route
            for j, (dy, dx) in enumerate(dirs, 1):
                q = r + dy, c + dx
                if (
                    q in nodes - checked
                    and q not in buttons
                    and (q not in doors or doors[q] in [buttons.get(z) for z in start])
                    and field[q] != 8
                ):
                    moves.append((q, route + str(j)))
                    checked.add(q)

    def take(p, q, route):

        yield click(p)
        for a in route:
            yield int(a)
        yield click(start[0])
        obs.remove(p)
        obs.add(q)

    if doors and obs:
        # Align on both plates so the stop can enter the upper chambers.
        while not all(q in buttons for q in start):
            start = tuple((r - 1, c) for r, c in start)
            if any(q not in nodes or field[q] == 8 for q in start):
                return
            yield 1
    # A single stop can break symmetry. For several stops, first
    # plan through them and park the ones in the way off the path.
    if len(obs) == 1:
        p = next(iter(obs))
        for q, route in shift(p):
            if walk({q}):
                if route:
                    yield from take(p, q, route)
                break
    if not walk(obs):
        res = walk(set())
        if not res:
            return
        for p in sorted(obs & res[1]):
            for q, route in shift(p):
                if q not in res[1]:
                    yield from take(p, q, route)
                    break
    res = walk(obs)
    if res:
        for a in res[0]:
            yield int(a)
