"""Steer a balloon by changing gravity, opening gates and growing supports."""

import numpy as np


def reef(g):
    # Grow purple supports up through the breaks in each ledge.
    while True:
        down = np.argwhere(g == 9)[:, 0].mean() < 33
        z = 29 if down else 39
        h = g[z % 6 : 61 : 6, 3:61:6]
        y, x = map(int, np.argwhere(h == 9)[0])

        def across(dx, x=x, y=y, z=z, h=h):
            return ((x + dx) * 6 + 3, z) if h[y, x + dx] == 15 else 4 if dx > 0 else 3

        ahead = (6 * x + 3, z + (6 if down else -6))
        if 7 in h:
            move = 4
        elif x == 0:
            if down or h[y - 1, x] == 15:
                move = ahead
            else:
                move = (int(np.flatnonzero(h[0] == 8)[0]) * 6 + 3, 3)
        elif down or x == 7 and h[y, x + 1] == 5:
            if down and x == 7:
                move = ahead if h[y, x + 1] == 5 else across(1)
            else:
                red = np.flatnonzero(h[:, 0] == 8)
                move = (3, 6 * int(red[len(red) // 2 if not down else 0]) + z % 6)
        elif h[0, 0] == 5:
            if h[y, 1] == 5 and h[y - 1, 1] == 14 and x == 2:
                move = (9, z - 6)
            elif h[y, x - 1] == 5 or h[y - 2, 1] == 14:
                move = ahead
            else:
                move = across(-1)
        elif h[y - 1, x] == 14:
            # Extend the next seed toward the opening above the green platform.
            j = int(np.flatnonzero(h[0] == 15)[0])
            move = 4 if h[1, x + 1] == 15 else (j * 6 + 3, 3)
        elif h[y - 1, x] == 12:
            move = ahead if h[3, x] == 14 else across(-1)
        elif h[y - 1, x] == 5 and x < 5:
            seed = np.argwhere(h == 15)
            move = (
                (6 * int(seed[0, 1]) + 3, 6 * int(seed[0, 0]) + 3)
                if len(seed) == 1
                else 4
            )
        elif h[0, 4] == 14 and x == 5:
            move = (27, 3)
        elif (
            x == 5
            and h[y + 1, 5] != 5
            and (h[y - 1, 4] == 15 or h[y, 4] == 15)
            and h[y + 1, 4] != 5
        ):
            move = across(-1)
        elif (
            x == 4
            and h[y + 1, 5] == 5
            and h[y, 5] != 5
            or x == 8
            or x in (5, 6)
            and h[y + 1, 5] == 5
        ):
            move = across(1)
        else:
            move = ahead
        g = np.asarray((yield move))


def shaft(g):
    # With many switches, search both gravity directions and all possible orange stops.
    returning = False
    while True:
        down = np.argwhere(g == 9)[:, 0].mean() < 33
        rows = list(range(5 if down else 3, 63, 6))
        h = g[rows, 3:61:6].copy()
        y, x = map(int, np.argwhere(h == 9)[0])
        h[y, x] = 10
        solid = g[rows, 2:60:6] == 12
        if x == 9:
            returning = True
        switches = [(3, r) for r in rows if g[r, 3] == 8]
        if not switches:
            return
        red = switches[len(switches) // 2]
        q = [(y, x, 1 if down else -1, [])]
        seen = set()
        best = (-100, [])
        for y, x, d, path in q:
            if (y, x, d) in seen:
                continue
            seen.add((y, x, d))
            score = (
                100
                if h[y, x] == 7
                else y
                if returning
                else 50
                if x == 9 and d == 1
                else -y
            )
            if score > best[0]:
                best = score, path
            for dx in (1, -1, 0):
                j = x + dx
                if j == 9 and (d < 0 or 15 not in h[:, 9]) and not returning:
                    continue
                if not 0 <= j < 10 or h[y, j] not in (7, 10, 12):
                    continue
                s = d if dx else -d
                act = [4 if dx > 0 else 3 if dx else red]
                pre = path + ([(6 * j + 3, rows[y])] if solid[y, j] else [])
                i = y
                while True:
                    k = i + s
                    if h[i, j] == 7 or not 0 <= k < len(rows) or h[k, j] == 5:
                        q.append((i, j, s, pre + act))
                        break
                    if h[k, j] == 12:
                        click = [(j * 6 + 3, rows[k])]
                        q.append((i, j, s, pre + ([] if solid[k, j] else click) + act))
                        if solid[k, j]:
                            pre = pre + click
                    elif h[k, j] not in (10, 7):
                        break
                    i = k
        if not best[1]:
            return
        g = np.asarray((yield best[1][0]))


def floatup(g):
    # Camera tracking puts the player on one of two scanlines, depending on gravity.
    if 8 in g[:, 3] and 15 in g and 12 not in g:
        yield from reef(g)
        return
    tower = False
    for j in range(1, 9):
        if g[21, j * 6 + 3] == g[21, j * 6 + 1] == g[9, j * 6 + 9] == 15:
            g = np.asarray((yield (j * 6 + 3, 21)))
    if (g == 8).sum() > 100:
        yield from shaft(g)
        return
    while True:
        down = np.argwhere(g == 9)[:, 0].mean() < 33
        rows = list(range(59, 28, -6) if down else range(3, 40, 6))
        h = g[rows, 3:61:6].copy()
        h[(h == 12) & (g[rows, 2:60:6] == 10)] = 10
        h[(h == 15) & (g[rows, 1:59:6] == 15)] = 5
        start = next((x for x, c in enumerate(h[-1]) if c == 9), None)
        if start is None:
            return
        if g[rows[-2], start * 6 + 1] == 15 and (tower or 7 in g[:62] and not down):
            tower = True
            goal = np.argwhere(g[:62] == 7)
            target = 5 if not down else int(goal[0, 1] // 6) if len(goal) else start
            front = rows[-2]
            side = 6 * start + 9
            if not down and 8 in g:
                move = (33, 3)
            elif (
                start < target
                and (down or 12 not in g[30:55, 51])
                and (
                    down
                    and (side < 6 * target or g[41, side] == 12)
                    or not down
                    and g[39, side] == 15
                    or not down
                    and g[33, side] == 15
                )
            ):
                move = (side, rows[-1]) if g[rows[-1], side] == 15 else 4
            else:
                move = (6 * start + 3, front)
            g = np.asarray((yield move))
            continue
        # Explore sideways moves and removable supports, drifting until the next obstacle.
        queue = [(len(rows) - 1, start, [])]
        seen = set()
        best = (7, [])
        for y, x, path in queue:
            if (y, x) in seen:
                continue
            seen.add((y, x))
            if y < best[0]:
                best = y, path
            if y == 0:
                break
            for a, dx in [(4, 1), (3, -1), (0, 0)]:
                j = x + dx
                if not 0 <= j < h.shape[1]:
                    continue
                moves = path.copy()
                if dx:
                    if h[y, j] in (12, 14):
                        moves.append((6 * j + 3, rows[y]))
                    elif h[y, j] not in (7, 10):
                        continue
                    moves.append(a)
                elif h[y - 1, j] in (12, 14):
                    moves.append((6 * j + 3, rows[y - 1]))
                else:
                    continue
                i = y - int(not dx)
                while i > 0 and h[i - 1, j] in (7, 10):
                    i -= 1
                if h[i, j] == 7:
                    best = (-1, moves)
                    break
                if (i > 0 and h[i - 1, j] == 15) or (
                    i == 0 and g[rows[i], j * 6 + 3] == 12 and down
                ):
                    if not dx:
                        continue
                    t = next(
                        (
                            t
                            for t in range(y - 1, i - 1, -1)
                            if g[rows[t], j * 6 + 3] == 12 and h[t, j] == 10
                        ),
                        None,
                    )
                    if t is None:
                        continue
                    moves.insert(len(path), (6 * j + 3, rows[t]))
                    i = t + 1
                queue.append((i, j, moves))
            if best[0] < 0:
                break
        if 7 in h and np.any((g[rows, 3:61:6] == 15) & (h == 5)):
            y, x = np.argwhere((g[rows, 3:61:6] == 15) & (h == 5))[0]
            if h[-2, x] == 12:
                best = (
                    0,
                    [3 if x < start else 4 if x > start else (6 * start + 3, rows[-2])],
                )
        if 8 in g:
            flip = tuple(map(int, (np.argwhere(g == 8)[0] + [2, 1])[::-1]))
        if not best[1] and (g == 8).sum() >= 42:
            # Survey both sides of the player to find a passage around the ledge.
            ys = list(range(5 if down else 3, 63, 6))
            line = ys.index(rows[-1])
            for y, x, path in queue:
                if y != len(rows) - 1:
                    continue
                for j in range(h.shape[1]):
                    dr = -1 if down else 1
                    r = line
                    while 0 <= r + dr < len(ys) and g[ys[r + dr], 6 * x + 3] == 10:
                        r += dr
                    if (
                        r == line
                        or (not 0 <= r + dr < len(ys))
                        or g[ys[r + dr], 6 * x + 3] == 15
                    ):
                        continue
                    if (
                        all(
                            g[ys[r], 6 * k + 3] == 10
                            for k in range(min(j, x), max(j, x) + 1)
                        )
                        and g[rows[1], 6 * j + 3] in (10, 14)
                        and g[rows[-2], 6 * j + 3] == 10
                    ) and abs(r - line) < best[0]:
                        best = abs(r - line), path + [flip]
        if not down and 8 in g and np.argwhere(g == 8)[:, 0].min() > 34:
            for y, x, path in queue:
                if y == 6 and g[45, x * 6 + 3] == 10 and 14 in g[51:, x * 6 + 3]:
                    best = 0, path + [flip]
                    break
        if not best[1] and 8 in g:
            for y, x, path in queue:
                if all(
                    g[r, 6 * x + 3] == 10
                    for r in range(
                        rows[-1] + (-6 if down else 6),
                        0 if down else 60,
                        -6 if down else 6,
                    )
                ):
                    best = 0, path + [flip]
                    break
        if 7 in g and 8 in g:
            gy, gx = np.argwhere(g == 7).mean(0)
            for y, x, path in queue:
                if (
                    y == len(rows) - 1
                    and abs(x * 6 + 3 - gx) < 3
                    and (gy - rows[-1]) * (1 if down else -1) < 0
                    and all(
                        g[r, x * 6 + 3] in (7, 10)
                        for r in range(
                            rows[-1] + (-6 if down else 6), int(gy), -6 if down else 6
                        )
                    )
                ):
                    best = 0, path + [flip]
                    break
        if not best[1]:
            if 8 not in g:
                return
            best = 0, [flip]
        if isinstance(best[1][0], tuple) and g[best[1][0][1], best[1][0][0]] == 8:
            for r in range(
                rows[-1] + (-6 if down else 6), 0 if down else 63, -6 if down else 6
            ):
                if g[r, 6 * start + 3] == 12 and g[r, 6 * start + 2] == 10:
                    best = 0, [(6 * start + 3, r)]
                    break
                if g[r, 6 * start + 3] != 10:
                    break
        g = np.asarray((yield best[1][0]))
