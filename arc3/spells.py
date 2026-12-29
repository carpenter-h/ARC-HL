"""Search over position, facing, size, unlocked doors and teleport destinations."""

import numpy as np


def spells(g):
    from functools import lru_cache
    from heapq import heappop, heappush

    icons = {}
    for y, x in [(50, 11), (0, 0), (11, 0), (22, 0)]:
        if g[y, x] != 3:
            continue
        patch = g[y + 1 : y + 9 : 3, x + 1 : x + 9 : 3]
        for ink in (6, 11, 15):
            if ink in patch:
                icons[ink] = [
                    (int(25 + 5 * c), int(50 + 5 * r))
                    for r, c in np.argwhere(patch == ink)
                ]
    b = g[:47, :61].copy()
    b[:32, :10] = np.where(b[:32, :10] == 3, 5, b[:32, :10])
    pad = []
    for r, c in np.argwhere((b == 11) | (b == 9) | (b == 10)):
        r, c = int(r), int(c)
        p = b[r : r + 4, c : c + 4]
        if p.shape != (4, 4):
            continue
        if (p == 10).all():
            target = r, c
        if (p == 9).sum() == 8 and (p == 10).sum() == 8:
            start = r, c
            face = next(
                i
                for i, v in enumerate([p[0], p[-1], p[:, 0], p[:, -1]], 1)
                if (v == 9).all()
            )
        if c > 10 and (p[::3, ::3] == 11).all():
            pad.append((r, c))
    switches = {}
    for r, c in np.argwhere(b == 6):
        if r >= 46 or c >= 60:
            continue
        v = b[r + 1, c + 1]
        if v in [12, 13] and (b[r : r + 4, c : c + 4] == 6).sum() == 12:
            switches[int(v)] = int(r), int(c)

    dirs = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    @lru_cache(None)
    def free(y, x, n, doors):
        if y < 0 or x < 0 or y + n > 47 or x + n > 61:
            return False
        patch = b[y : y + n, x : x + n]
        return not (
            5 in patch
            or 4 in patch
            or (
                6 in patch
                and any(
                    abs(y - r) < 4 and abs(x - c) < 4 and v in doors
                    for v, (r, c) in switches.items()
                )
            )
            or any(v in patch for v in doors)
        )

    queue = [(0, 0, start, 4, face, tuple(switches), 0, [])]
    seen = set()
    uid = 0
    while queue:
        cost, _, (y, x), n, d, doors, t, path = heappop(queue)
        if y in range(target[0], target[0] + 5 - n) and x in range(
            target[1], target[1] + 5 - n
        ):
            for j, i in enumerate(path):
                obs = yield i
                if not j and np.array_equal(g, obs):
                    yield i
            return
        key = y, x, n, d, doors, t
        if key in seen:
            continue
        seen.add(key)

        # Price spells by the number of clicks in their displayed pattern.
        def add(
            seq, r=y, c=x, size=n, face=d, locked=doors, idx=t, cost=cost, path=path
        ):
            nonlocal uid
            uid += 1
            heappush(
                queue,
                (cost + len(seq), uid, (r, c), size, face, locked, idx, path + seq),
            )

        for i, (dr, dc) in enumerate(dirs, 1):
            r, c = y + n * dr, x + n * dc
            if free(r, c, n, doors):
                add([i], r, c, face=i)
            else:
                add([i], face=i)
        if 15 in icons:
            r = y
            c = x
            if free(r, c, 6 - n, doors):
                add(icons[15], r, c, size=6 - n)
        if 11 in icons:
            dest = [(r, c) for r, c in pad if (n == 2) == (b[r + 1, c + 1] == 15)]
            if dest:
                dest.sort(reverse=True)
                r, c = dest[t % len(dest)]
                add(icons[11], r + (n == 2), c + (n == 2), idx=(t + 1) % len(dest))
        if 6 in icons and (n == 2 or 15 not in icons or 4 not in b):
            dr, dc = dirs[d - 1]
            for v in doors:
                r, c = switches[v]
                if dr * (r - y) + dc * (c - x) > 0 and (
                    abs(c + 2 - x - n // 2) <= 2 - n // 2
                    if dr
                    else abs(r + 2 - y - n // 2) <= 2 - n // 2
                ):
                    if 5 in (
                        b[
                            min(r + 2, y + n // 2) : max(r + 2, y + n // 2) + 1,
                            x + n // 2,
                        ]
                        if dr
                        else b[
                            y + n // 2,
                            min(c + 2, x + n // 2) : max(c + 2, x + n // 2) + 1,
                        ]
                    ):
                        continue
                    if any(
                        z
                        in b[
                            min(r + 2, y + n // 2) : max(r + 2, y + n // 2) + 1,
                            min(c + 2, x + n // 2) : max(c + 2, x + n // 2) + 1,
                        ]
                        for z in doors
                        if z != v
                    ):
                        continue
                    add(icons[6], locked=tuple(a for a in doors if a != v))
