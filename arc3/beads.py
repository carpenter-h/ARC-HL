"""Search bead configurations on sliding rods and fixed vertical threads."""

import numpy as np


def twin(g, ys, xs, h, R, C, bs, need):
    import heapq

    colors = [6, 15]
    rods = []
    for a in range(2):
        r = int(np.where((h[:, 0] if not a else h[0]) == colors[a])[0][0])
        n = max(
            [0]
            + [
                i
                for i in range(1, (C, R)[a])
                if (g[ys[r], xs[i] + 2] if not a else g[ys[i] + 2, xs[r]]) in (1, 2, 3)
            ]
        )
        rods.append((r, n))
    walls = {(int(i), int(j)) for i, j in np.argwhere(h[:R, :C] == 5) if i * j}
    queue = []
    seen = {}

    def put(rods, b, active, path):
        state = (rods, b, active)
        if seen.get(state, 9999) <= len(path):
            return
        seen[state] = len(path)
        cost = 0
        won = True
        for a, (y, n) in enumerate(rods):
            board = {(j, i) if a else (i, j): v for i, j, v in b}
            req = need.get(colors[a], [])
            held = [board[y, i] for i in range(1, n + 1) if (y, i) in board]
            if held != req:
                won = False
            if h[1, 0] == 5:
                continue
            for u, v in zip(held, req):
                if u != v:
                    break
                cost -= 35
            if held != req[: len(held)]:
                cost += 40
            for (r, c), v in board.items():
                if v not in req or (r == y and c <= n):
                    continue
                cost += 14 * any(
                    i == r and j < c
                    for i, j in ([p[::-1] for p in walls] if a else walls)
                )
                cost += abs(r - y) + abs(c - n - 1) * 0.5
        # Short tracks require transferring beads at the intersection. Reward even temporary holds.
        if h[1, 0] == 5:
            cost = 0
            (y, n), (x, m) = rods
            for i, j, v in b:
                H = y == i and j <= n
                V = x == j and i <= m
                cost += 5 * (abs(y - i) + abs(x - j))
                cost -= 25 * (H + V)
                cost -= 25 * (H if v in need[6] else V)
                cost += 12 * (max(0, abs(i - 4) - 1) + max(0, abs(j - 4) - 1))
        heapq.heappush(queue, (cost + len(path) if not won else -999, state, path))

    put(tuple(rods), bs, 0, [])
    while queue:
        score, (rods, bs, active), path = heapq.heappop(queue)
        if seen[(rods, bs, active)] < len(path):
            continue
        if score == -999:
            for move in path:
                _ = yield move
            return
        if len(seen) > 220000:
            break
        # Transpose for the vertical rod so both use the same push rules.
        for a, (r, n) in enumerate(rods):
            t, m = rods[1 - a]
            H, W = (C, R) if a else (R, C)
            obs = {p[::-1] for p in walls} if a else walls
            board = {(j, i) if a else (i, j): v for i, j, v in bs}
            switch = [] if active == a else [(xs[r], ys[0]) if a else (xs[0], ys[r])]
            for act, s in enumerate((-1, 1, -1, 1)):
                b = board.copy()
                if act < 2:
                    if (
                        not 1 <= r + s < H
                        or (h[0, r + s] if a else h[r + s, 0]) == 5
                        or any((r + s, c) in obs for c in range(1, n + 1))
                    ):
                        continue
                    for c in range(1, n + 1):
                        i = r + s
                        while (i, c) in b:
                            i += s
                        if (i, c) in obs or not 1 <= i < H:
                            break
                        for j in range(i - s, r - s, -s):
                            if (j, c) in b:
                                b[j + s, c] = b.pop((j, c))
                    else:
                        i = None
                    if i is not None:
                        continue
                    arm = (r + s, n)
                else:
                    if not 0 <= n + s < W or (r, n + s) in obs:
                        continue
                    k = n
                    if s == 1:
                        while (r, k + 1) in b:
                            k += 1
                    for c in range(k, 0, -1) if s == 1 else range(1, k + 1):
                        if (
                            (r, c) in b
                            and not (r <= m and t in (c, c + s))
                            and 1 <= c + s < W
                            and (r, c + s) not in obs
                            and (r, c + s) not in b
                        ):
                            b[r, c + s] = b.pop((r, c))
                    arm = (r, n + s)
                new = tuple(
                    sorted((j, i, v) if a else (i, j, v) for (i, j), v in b.items())
                )
                put(
                    (rods[0], arm) if a else (arm, rods[1]),
                    new,
                    a,
                    path + switch + [(3, 4, 1, 2)[act] if a else act + 1],
                )


def beads(g):
    import heapq

    y0, x0 = map(int, np.argwhere(g[:54] == 6).min(0) + 3)
    ys = list(range(y0 % 6, 52, 6))
    xs = list(range(x0, 62, 6))
    h = g[np.ix_(ys, xs)]
    R, C = np.where(h == 4)
    R, C = int(R.max() + 1), int(C.max() + 1)
    order = {}
    for x in range(1, C):
        if h[0, x] > 6:
            order[int(h[0, x])] = [
                (i, x) for i in range(1, R) if g[ys[i] + 2, xs[x]] in (2, 3)
            ]
    pins = {p for thread in order.values() for p in thread}
    # Parse the target sequences from the legend below the board.
    need = {}
    for x in range(1, 63):
        if (
            g[58, x] > 6
            and g[57, x] == 5
            and g[58, x - 1] == 5
            or g[56, x] in (6, 15)
            and g[56, x - 1] == 4
        ):
            z = x + 9 if g[56, x] in (6, 15) else x + 7
            goal = need[int(g[56, x]) if g[56, x] in (6, 15) else int(g[58, x])] = []
            while z < 64 and g[57, z] > 6:
                goal.append(int(g[57, z]))
                z += 6
    y = y0 // 6
    n = max([0] + [i for i in range(1, C) if g[y0, xs[i] + 2] in (1, 2)])
    grid = h[:R, :C]
    blocks = tuple(
        (int(r), int(c), int(grid[r, c]))
        for r, c in np.argwhere(grid > 6)
        if r > 0 and c
    )
    walls = set(zip(*np.where(grid == 5)))
    if 15 in need:
        yield from twin(g, ys, xs, h, R, C, blocks, need)
        return
    queue = []

    def put(r, n, b, path):
        board = {(i, j): v for i, j, v in b}
        cost = 0
        won = True
        for col, req in need.items():
            seq = [(r, i) for i in range(1, n + 1)] if col == 6 else order[col]
            beads = [board[p] for p in seq if p in board]
            if beads != req:
                won = False
            for a, d in zip(beads, req):
                if a != d:
                    break
                cost -= 23
            if col == 6:
                if len(beads) > len(req) or beads != req[: len(beads)]:
                    cost += 100
                elif beads != req:
                    cost += min(
                        (
                            abs(i - r) * 2 + abs(j - n - 1)
                            for i, j, v in b
                            if v == req[len(beads)]
                        ),
                        default=0,
                    )
            else:
                for v in req:
                    t, u = seq[-1]
                    cost += min(
                        (abs(j - u) * 3 + max(i - t, 0) for i, j, c in b if c == v),
                        default=0,
                    )
        heapq.heappush(queue, (cost + len(path) if not won else -999, r, n, b, path))

    put(y, n, blocks, [])
    seen = set()
    while queue:
        score, y, n, bs, path = heapq.heappop(queue)
        if (y, n, bs) in seen:
            continue
        seen.add((y, n, bs))
        if len(seen) > 80000:
            break
        if score == -999:
            for move in path:
                _ = yield move
            return
        # Carry beads sideways, pushing the chain ahead until it meets a wall.
        for a, s in [(1, -1), (2, 1)]:
            if 1 <= y + s < R and all((y + s, c) not in walls for c in range(n + 1)):
                b = list(bs)
                for i, (r, c, v) in enumerate(bs):
                    if r == y and c <= n:
                        b[i] = (r + s, c, v)
                    if r == y + s and c <= n:
                        t = r + s
                        while any((p, q) == (t, c) for p, q, _ in bs):
                            t += s
                        if (t, c) in walls or not 1 <= t < R:
                            break
                        for j, (p, q, u) in enumerate(bs):
                            if q == c and (p - r) * s >= 0 and (p - t) * s < 0:
                                b[j] = (p + s, q, u)
                else:
                    put(y + s, n, tuple(b), path + [a])
        # Extend or retract through beads held in place by the vertical threads.
        for a, s in [(3, -1), (4, 1)]:
            if not 0 <= n + s < C or (y, n + s) in walls:
                continue
            b = list(bs)
            side = n + int(s == 1)
            for j in sorted(
                [i for i, (r, c, v) in enumerate(bs) if r == y],
                key=lambda i: -s * bs[i][1],
            ):
                r, c, v = bs[j]
                if (
                    (r, c + s) in pins
                    or (r, c) in pins
                    or not 1 <= c + s < C
                    or (r, c + s) in walls
                    or any(p == r and q == c + s for p, q, _ in b)
                ):
                    continue
                if c <= side or (
                    s == 1
                    and all(
                        any(r == p and q == u for p, q, _ in bs) for u in range(side, c)
                    )
                ):
                    b[j] = (r, c + s, v)
            put(y, n + s, tuple(b), path + [a])
