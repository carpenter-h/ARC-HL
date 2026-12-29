"""Weighted search over telescoping arms, linked obstacles and rotating joints."""

import numpy as np


def arms(g):
    from functools import lru_cache
    from heapq import heappop, heappush

    buttons = {}
    turns = {}
    b = g.copy()
    for r, c in np.argwhere(g == 2):
        if g[r - 1, c] != 2 and g[r, c - 1] != 2:
            width = next(i for i in range(1, 14) if c + i >= 64 or g[r, c + i] != 2)
            height = next(i for i in range(1, 14) if r + i >= 64 or g[r + i, c] != 2)
            if width == height:
                k = width // 2
                turns[int(g[r + k, c + k])] = (int(c + k), int(r + k))
                b[r : r + height, c : c + width] = 2
                continue
            if width == 11:
                buttons[int(g[r + 1, c + 1])] = [
                    (int(c + 2), int(r + 2)),
                    (int(c + 8), int(r + 2)),
                ]
                b[r : r + 5, c : c + 11] = 2
                continue
            vert = height > width
            buttons[int(g[r + 2, c + 2])] = [
                (int(c + 3), int(r + 3)),
                (int(c + 3 + 6 * (not vert)), int(r + 3 + 6 * vert)),
            ]
            b[r : r + 7 + 6 * vert, c : c + 7 + 6 * (not vert)] = 2

    # Only the spoke facing the opening can extend out of the hub.
    hub = {}
    for y, x in np.argwhere(b == 11):
        if 4 <= y < 60 and 4 <= x < 60:
            spokes = [
                int(b[y + i, x + j]) for i, j in [(3, 0), (0, 3), (-3, 0), (0, -3)]
            ]
            if set(spokes) <= buttons.keys() and len(set(spokes)) == 4:
                hub[11] = spokes

    # A three-pixel lattice with a padded row stride for occupancy bit masks.
    board = {}
    for r in range(21):
        for c in range(21):
            y, x = 3 * r, 3 * c
            a = b[y : y + 3, x : x + 3]
            board[r * 32 + c] = a
    goals = set()
    wall = 0
    parts = {}
    rigid = set()
    for pos, a in board.items():
        if (a == 13).sum() >= 4:
            goals.add(pos)
        if 15 in a:
            wall |= 1 << pos
        if 1 in a:
            rigid.add(pos)
        if 3 not in a:
            continue
        for d, line in zip((32, -32, 1, -1), (a[0], a[-1], a[:, 0], a[:, -1])):
            if (line == 3).all():
                color = int(a[1, 0])
                if color not in buttons | turns:
                    color = next(
                        (int(v) for v in a.ravel() if v in buttons | turns), None
                    )
                if color is None:
                    continue
                length = 1
                while (
                    pos + length * d in board
                    and color in board[pos + length * d]
                    and 3 not in board[pos + length * d]
                ):
                    length += 1
                parts[pos] = color, d, length, board[pos + (length - 1) * d][1, 1] == 13

    roots = set(parts) - {p + d * size for p, (c, d, size, _) in parts.items()}
    chains = []
    for p in sorted(roots):
        root = p
        chain = []
        while p in parts:
            if len(chain) >= len(parts):
                return
            c, d, size, tip = parts[p]
            chain.append((c, d, size))
            p += size * d
        extra = {p} if p in rigid else set()
        for i in range(21):
            extra.update(
                {x + a for x in extra for a in (-1, 1, 32, -32) if x + a in rigid}
            )
        chains.append((root, chain, tip, [x - p for x in extra]))

    if not chains or not goals:
        return
    colors = list(buttons) + list(turns)
    left = {1: -32, -32: -1, -1: 32, 32: 1}
    indices = [
        [
            (
                colors.index(c) if c in buttons else -1,
                colors.index(c, len(buttons)) if c in turns else -1,
                size,
            )
            for c, d, size in chain
        ]
        for _, chain, _, _ in chains
    ]

    @lru_cache(None)
    def render(i, lens):
        p, chain, tip, extra = chains[i]
        occ = 0
        rot = 0
        for (_, d, _), (n, turn) in zip(chain, lens):
            rot = (rot + turn) % 4
            for _ in range(rot):
                d = left[d]
            if n < 1:
                return 0, None
            for _ in range(n):
                if p not in board and not tip and turns and len(chain) == 1:
                    p += d
                    continue
                if p not in board or (1 << p) & (occ | wall):
                    return 0, None
                occ |= 1 << p
                p += d
        for off in extra:
            if p + off not in board or (1 << (p + off)) & (occ | wall):
                return 0, None
            occ |= 1 << (p + off)
        return occ, p - d if tip else None

    dist = {z: 0 for z in goals}
    flood = list(goals)
    for p in flood:
        for v in (p + 1, p - 1, p + 32, p - 32):
            if v in board and v not in dist and not wall & (1 << v):
                dist[v] = dist[p] + 1
                flood.append(v)
    guide = None
    if turns:
        # Enumerate feasible terminal poses for the longest chain, then prefer
        # changing the lengths of its links toward those values.
        root, links, tip, _ = max(chains, key=lambda cc: len(cc[1]))
        poses = []

        def extend(j, p, rot, occ, acc):
            color, d, n = links[j]
            for turn in range(4 if color in turns else 1):
                dr = d
                for _ in range((rot + turn) % 4):
                    dr = left[dr]
                blocked = occ
                for length in range(1, 22 if color in buttons else n + 1):
                    z = p + (length - 1) * dr
                    if z not in board or (1 << z) & blocked:
                        break

                    blocked |= 1 << z
                    if color not in buttons and length != n:
                        continue
                    pose = acc + [(color, length - n, turn)]
                    if j + 1 < len(links):
                        extend(j + 1, z + dr, rot + turn, blocked, pose)
                    elif z in goals:
                        poses.append(pose)

        if tip:
            extend(0, root, 0, wall, [])

        if poses:
            pose = min(
                poses, key=lambda pose: sum(abs(dl) + turn for _, dl, turn in pose)
            )

            guide = {colors.index(c): dl for c, dl, t in pose if c in buttons}
            guide.update(
                {colors.index(c, len(buttons)): t for c, dl, t in pose if c in turns}
            )

    def evaluate(state):
        for axle, spokes in hub.items():
            for j, c in enumerate(spokes):
                if (
                    state[colors.index(c)] > 1
                    and (state[colors.index(axle)] + j) % 4 != 0
                ):
                    return None
        occupied = 0
        tips = []
        for i, (_, chain, _, _) in enumerate(chains):
            occ, tip = render(
                i,
                tuple(
                    (size + (state[k] if k >= 0 else 0), 0 if t == -1 else state[t])
                    for k, t, size in indices[i]
                ),
            )
            if not occ or occupied & occ:
                return None
            occupied |= occ
            if tip is not None:
                tips.append(tip)
        if guide and any(t not in goals for t in tips):
            return 1 + sum(
                abs(state[k] - v) if k < len(buttons) else (v - state[k]) % 4
                for k, v in guide.items()
            )
        return sum(dist.get(t, 100) for t in tips)

    start = (0,) * len(colors)
    costs = {start: 0}
    q = [(0, 0, start, [])]
    while q:
        _, k, state, path = heappop(q)
        if costs[state] != k:
            continue
        if len(costs) > 200000:
            return
        for i, c in enumerate(colors):
            turn = i >= len(buttons)
            for j in [1] if turn else [1, 0]:
                delta = 1
                # A rotating child skips the direction that would fold onto its parent.
                if turn:
                    for _, chain, _, _ in chains:
                        for idx, (color, d, size) in enumerate(chain):
                            if idx and c == color:
                                for _ in range((state[i] + 1) % 4):
                                    d = left[d]
                                if d == -chain[idx - 1][1]:
                                    delta = 2
                to = (
                    state[:i]
                    + ((state[i] + delta) % 4 if turn else state[i] + 2 * j - 1,)
                    + state[i + 1 :]
                )
                if costs.get(to, 999) <= k + 1:
                    continue
                h = evaluate(to)
                if h is None:
                    continue
                new = path + [turns[c] if turn else buttons[c][j]]
                if not h:
                    for a in new:
                        yield a
                    return
                costs[to] = k + 1
                heappush(q, (k + 1 + (4 if guide else 2) * h, k + 1, to, new))
