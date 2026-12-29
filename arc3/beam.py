from itertools import permutations

import numpy as np

from arc_heuristic.objects import _components


def beam(g):
    z = 4 if (g == 6).sum() % 16 == 0 else 3
    off = 2 if z == 3 else 0
    h = g[off : 64 - off : z, off : 64 - off : z]
    W = h.shape[1]
    sy, sx = np.nonzero(h == 6)
    up = sy[0] > 7
    starts = set(map(int, sx))
    targets = {
        int(x)
        for y, x in np.argwhere(h == 12)
        if 0 < x < W - 1
        and h[y, x - 1] == h[y, x + 1] == 11
        and h[y + (-1 if up else 1), x] == 11
    }
    side = sorted(
        (int(y), int(x))
        for y, x in np.argwhere(h == 12)
        if 0 < y < len(h) - 1 and h[y - 1, x] == h[y + 1, x] == 11
    )
    mask = np.isin(h, [8, 9, 15, 4])
    bars = []
    corners = []
    for cells in _components(mask, False):
        if len(cells) < 2:
            continue
        y = min(r for r, c in cells)
        x = min(c for r, c in cells)
        w = max(c for r, c in cells) - x + 1
        if w == 1:
            vertical = (y, x)
        elif any(r != y for r, c in cells):
            corners.append((y, x))
        else:
            bars.append((y, x, w, tuple(c - x for r, c in cells if h[r, c] == 4)))
    bars.sort(reverse=up)

    best = 999
    goal = {}
    if len(corners) > 1:
        # Align the hole with the straight exit. Split the left branch a second time.
        y, x, w, (slot,) = bars[0]
        center = next(iter(targets))
        left = center - slot - 1
        right = left + w + 1
        low, high = sorted(r for r, c in side if c < center)
        other = next(r for r, c in side if c > center)
        goal = {(y, x): (int(sy[0]) + 2, center - slot), vertical: (low + 1, left - 2)}
        for p, q in corners:
            goal[p, q] = (
                (other, right - 1) if h[p, q] == 9 else ((low + high) // 2, left)
            )
    else:
        # Propagate the set of beam columns row by row. An impact sends
        # beams around both edges and through each open slot.
        def solve(i, beams, cost, plan, last=None):
            nonlocal best, goal
            key = (
                i,
                tuple(sorted(beams)),
                last if i < len(rows) and last and abs(rows[i] - last[0]) < 2 else None,
            )
            if cost >= best or cache.get(key, 999) <= cost:
                return
            cache[key] = cost
            if i == len(order):
                if beams == targets:
                    best = cost
                    goal = plan
                return
            y, x, w, holes = order[i]
            r = rows[i]
            for a in sorted(
                range(int(h[4, 0] == 1), W + 1 - w), key=lambda a: abs(a - x)
            ):
                if (
                    last
                    and abs(last[0] - r) <= 1
                    and min(a + w, last[2]) >= max(a, last[1])
                ):
                    continue
                b = beams - set(range(a, a + w))
                if b != beams:
                    b |= ({a - 1, a + w} | {a + j for j in holes}) & set(range(W))
                solve(
                    i + 1,
                    b,
                    cost
                    + abs(x - a)
                    + abs(y - r)
                    + (h[y, x] != 9 and (x != a or y != r)),
                    {**plan, (y, x): (r, a)},
                    (r, a, a + w),
                )

        if side:
            r = side[0][0] - 1
            rows = [r - 2 * i - 2 for i in range(len(bars))]
            for c in sorted(starts):
                for order in permutations(bars):
                    cache = {}
                    solve(0, starts - {c}, 0, {corners[0]: (r, c)})
        else:
            order = bars
            rows = [b[0] for b in bars]
            if len(set(rows)) != len(rows):
                for j in range(len(rows) - 2, -1, -1):
                    rows[j] = min(rows[j], rows[j + 1] - 2)
            cache = {}
            solve(0, starts, 0, {})

    # Move the chosen pieces through clear space, starting with the blue one.
    blocked = set(map(tuple, np.argwhere(h != 12)))
    pieces = {}
    for cells in _components(mask, False):
        p = min(r for r, c in cells), min(c for r, c in cells)
        if p in goal and goal[p] != p:
            pieces[p] = cells
    selected = True
    while pieces:
        for p in sorted(pieces, key=lambda p: 9 not in [h[t] for t in pieces[p]]):
            y, x = p
            cells = pieces[p]
            other = blocked - set(cells)
            queue = [(y, x, [])]
            seen = {p}
            for r, c, moves in queue:
                if (r, c) == goal[p]:
                    break
                for k, (dy, dx) in enumerate([(-1, 0), (1, 0), (0, -1), (0, 1)], 1):
                    a, b = r + dy, c + dx
                    if (a, b) not in seen and all(
                        0 <= a + i - y < len(h)
                        and 0 <= b + j - x < W
                        and (a + i - y, b + j - x) not in other
                        for i, j in cells
                    ):
                        queue.append((a, b, moves + [k]))
                        seen.add((a, b))
            else:
                continue
            if not selected or h[cells[0]] != 9:
                yield (off + z * cells[0][1] + 1, off + z * cells[0][0] + 1)
            selected = False
            for move in moves:  # noqa: UP028 - accepts frames via send()
                yield move
            blocked = other | {(r + i - y, c + j - x) for i, j in cells}
            del pieces[p]
            break
        else:
            return
    yield 5
