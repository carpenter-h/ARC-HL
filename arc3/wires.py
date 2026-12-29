"""Plan translations and deformations of wires to cover colored sockets."""

import numpy as np


def wires(g):
    # Cycle through selections to identify the pivot of each movable piece.
    board = g.copy()
    centers = []
    while True:
        cursor = np.argwhere(g == 0)
        if len(cursor) != 1:
            return
        p = tuple(map(int, cursor[0]))
        if p in centers:
            break
        centers.append(p)
        board = np.where(g == 0, board, g)
        g = yield 5
    ring = board == 4
    mask = np.pad(
        ring[:-2, 1:-1] & ring[2:, 1:-1] & ring[1:-1, :-2] & ring[1:-1, 2:], 1
    )
    targets = [
        (int(y), int(x), int(board[y, x]))
        for y, x in np.argwhere(mask)
        if board[y, x] > 5
    ]
    # Combine independent shortest paths by the set of targets each path covers.
    search = bend if 1 in board[:60] else rigid

    plans = {0: []}
    for options in search(board, mask, targets, centers):
        new = {}
        for old, path in plans.items():
            for bits, moves in options.items():
                m = old | bits
                if m not in new or len(new[m]) > len(path) + len(moves) + 1:
                    new[m] = path + moves + [5]
        plans = new
    for action in plans.get((1 << len(targets)) - 1, [])[:-1]:  # noqa: UP028 - caller sends frames
        yield action


def rigid(board, mask, targets, centers):
    """Fit lines, crosses or diamonds around pivots and trace reachable colors."""

    for y, x in centers:

        def sample(a, b):
            if 0 <= a < 63 and 0 <= b < 64 and not mask[a, b]:
                return board[a, b]
            return -1

        def shapes():
            for t in range(1, 22):
                yield [(0, t), (0, -t)]
                yield [(t, 0), (-t, 0)]
                yield [(i * t, j * t) for i in [-1, 1] for j in [-1, 1]]

        offsets = {(0, 0)}
        color = next(
            (
                sample(y + i, x + j)
                for i, j in [(0, 0), (1, 0), (0, 1), (1, 1)]
                if sample(y + i, x + j) > 5
            ),
            -2,
        )
        for ray in shapes():
            for i, j in ray:
                if (
                    sample(y + i, x + j) == color
                    and (i - np.sign(i), j - np.sign(j)) in offsets
                ):
                    offsets.add((i, j))
        if len(offsets) < 4:
            for t in range(2, 22):
                diamond = {
                    (i, j * (t - abs(i))) for i in range(-t, t + 1) for j in [-1, 1]
                }
                if (
                    sum(sample(y + i, x + j) == color for i, j in diamond)
                    > len(diamond) * 0.7
                    and color > 5
                ):
                    offsets = diamond
                    break
            else:
                for t in range(2, 22):
                    diamond = {
                        (i, j * (t - abs(i))) for i in range(-t, t + 1) for j in [-1, 1]
                    }
                    ink = [
                        sample(y + i, x + j)
                        for i, j in diamond
                        if sample(y + i, x + j) > 5
                    ]
                    if len(ink) > len(diamond) * 0.7:
                        color = max(ink, key=ink.count)
                        offsets = diamond
                        break
        offsets |= {(-a, -b) for a, b in offsets}
        options = {}
        pads = {}
        for r, c in np.argwhere((board[:-1, :-1] == 2) & (board[1:, 1:] > 5)):
            if board[r + 1, c] == board[r, c + 1] == 2:
                for a in range(int(r) + 1, int(r) + 5):
                    for b in range(int(c) + 1, int(c) + 5):
                        pads[a, b] = int(board[r + 1, c + 1])
        paint = {}
        for (r, c), k in pads.items():
            for i, j in offsets:
                key = r - i, c - j
                paint[key] = k if paint.get(key, k) == k else -1
        queue = [(y, x, color, [])]
        seen = set()
        for a, b, k, moves in queue:
            bits = sum(
                1 << n
                for n, (u, v, h) in enumerate(targets)
                if h == k and (u - a, v - b) in offsets
            )
            if bits not in options:
                options[bits] = moves
            for action, (u, v) in enumerate(
                ((a - 3, b), (a + 3, b), (a, b - 3), (a, b + 3)), 1
            ):
                ink = paint.get((u, v), k)
                if ink > 0 and 0 <= u < 63 and 0 <= v < 64 and (u, v, ink) not in seen:
                    seen.add((u, v, ink))
                    queue.append((u, v, ink, moves + [action]))

        yield options


def bend(board, mask, targets, centers):
    """Track the corners of a rectangle or the two independent arm centers of a cross."""
    wall = np.argwhere(board[:60] == 1)
    top, left = map(int, wall.min(0))
    bottom, right = map(int, wall.max(0))
    walls = [
        (int(i), int(j), int(i + 4), int(j + 4))
        for i, j in np.argwhere(
            (board[:-1, :-1] == 1)
            & (board[1:, :-1] == 1)
            & (board[:-1, 1:] == 1)
            & (board[1:, 1:] == 1)
        )
        if i < 60
        and board[i - 1, j] != 1
        and board[i, j - 1] != 1
        and (board[i, j : j + 5] == 1).all()
    ]

    pads = []
    for i in range(1, 58):
        if board[i, 0] == 2 and board[i + 1, 0] > 5:
            pads.append((i, -3, i + 4, 1, int(board[i + 1, 0])))
    for r, c in np.argwhere((board[:-1, :-1] == 2) & (board[1:, 1:] > 5)):
        if board[r + 1, c] == board[r, c + 1] == 2:
            w = 1
            while r + w < 64 and board[r + w, c + 1] > 5:
                w += 1
            pads.append(tuple(map(int, (r, c, r + w, c + w, board[r + 1, c + 1]))))

    def placements(y, x):
        color = int(board[y, x + 1])
        rect = color == 5
        if rect:
            radius = next(
                t
                for t in range(1, 22)
                if 0 <= x - t
                and x + t < 64
                and board[y, x + t] > 5
                and board[y, x + t] == board[y, x - t]
            )
            color = int(board[y, x + radius])
            start = (y - radius, x - radius, y + radius, x + radius, color)
        else:
            h = max([t for t in range(1, 22) if y >= t and board[y - t, x] == color])
            w = max([t for t in range(1, 22) if x >= t and board[y, x - t] == color])
            start = (y, x, y, x, color)

        def collide(a, b, c, d):
            return (
                any(a <= z and c >= u and b <= t and d >= v for u, v, z, t in walls)
                if len(walls) > 1
                else a <= bottom and c >= top and b <= right and d >= left
            )

        def covers(a, b, c, d, u, v):
            if rect:
                return (u in (a, c) and b <= v <= d) or (v in (b, d) and a <= u <= c)
            return (u == a and abs(v - b) <= w) or (v == d and abs(u - c) <= h)

        # Avoid ambiguous contacts on open boards. Dense barriers require crossing several pads at once.
        def dye(p, q, r, s):
            if min(p, r) - 22 > maxpad:
                return
            picked = None
            for i, j, k, right_edge, ink in pads:
                if rect:
                    if (
                        (i <= p <= k or i <= r <= k)
                        and s >= j
                        and q <= right_edge
                        or (j <= q <= right_edge or j <= s <= right_edge)
                        and p <= k
                        and r >= i
                    ):
                        picked = (
                            ink if picked is None else (-1 if len(walls) == 1 else ink)
                        )
                elif (
                    i <= p <= k
                    and q + w >= j
                    and q - w <= right_edge
                    or j <= s <= right_edge
                    and r + h >= i
                    and r - h <= k
                ):
                    picked = ink if picked is None else (-1 if len(walls) == 1 else ink)
            return picked

        maxpad = max((k for i, j, k, right_edge, ink in pads), default=-100)
        queue = [(start, [])]
        seen = {start}
        options = {}
        cache = {}
        for (a, b, c, d, k), path in queue:
            bits = sum(
                1 << n
                for n, (u, v, t) in enumerate(targets)
                if k == t and covers(a, b, c, d, u, v)
            )
            if bits not in options:
                options[bits] = path
            for move, (i, j) in enumerate(((-3, 0), (3, 0), (0, -3), (0, 3)), 1):
                p, q, r, s = a + i, b + j, c + i, d + j
                if rect:
                    # A blocked rectangle buckles, preserving perimeter.
                    if collide(p, q, r, s):
                        if i:
                            p, q, r, s = (
                                a + max(i, 0),
                                b - (3 if (d - b) % 2 == 0 else 0),
                                c + min(i, 0),
                                d + (0 if (d - b) % 2 == 0 else 3),
                            )
                        else:
                            p, q, r, s = (
                                a - (3 if (c - a) % 2 == 0 else 0),
                                b + max(j, 0),
                                c + (0 if (c - a) % 2 == 0 else 3),
                                d + min(j, 0),
                            )
                    if (
                        min(r - p, s - q) < 3
                        or collide(p, q, r, s)
                        or min(p + r, q + s) < 0
                        or max(p + r, q + s) > 126
                    ):
                        continue
                else:
                    if collide(p, q - w, p, q + w):
                        p, q = a, b
                    if collide(r - h, s, r + h, s):
                        r, s = c, d
                    if (
                        abs(p - r) > h
                        or abs(q - s) > w
                        or min(p, q, r, s) < 0
                        or max(p, q, r, s) > 62
                    ):
                        continue
                geom = p, q, r, s
                if geom not in cache:
                    cache[geom] = dye(p, q, r, s)
                state = (p, q, r, s, cache[geom] or k)
                if state[-1] > 0 and state not in seen:
                    seen.add(state)
                    queue.append((state, path + [move]))
        return options

    for y, x in centers:
        yield placements(y, x)
