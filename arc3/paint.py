"""Peel uniform stamps off a target in reverse painting order."""

import numpy as np


def paint(g):
    from heapq import heappop, heappush

    target = g[3:13, 3:13]

    colors = {int(g[4, i]): (i, 4) for i in range(20, 63) if g[4, i] not in (3, 4)}
    masks = {}
    y, x = np.indices(target.shape)
    for i in range(4):
        for j, m in enumerate([y < 5, x >= y, (y < 3) & (x >= 3) & (x <= 6)]):
            if j == 2 and g[21, 32] == 5:
                continue
            masks[2 * i + (j == 1), j == 2] = np.rot90(m, -i)

    def mask(m):
        return int.from_bytes(np.packbits(m), "big")

    areas = {int(c): mask(target == c) for c in np.unique(target)}
    queue = [(0, 0, -1, -1, [])]
    seen = set()
    while queue:
        cost, used, d, c, steps = heappop(queue)
        key = used, d, c
        if key in seen:
            continue
        seen.add(key)
        if all(not (a & ~used) for col, a in areas.items() if col):
            cur = 0
            color = 15
            for dest, ink, small in steps[::-1]:
                if color != ink:
                    yield colors[ink]
                color = ink
                while dest != cur:
                    cw = (dest - cur) % 8 <= 4
                    yield int(("42233114" if cw else "33114422")[cur])
                    cur = (cur + (1 if cw else -1)) % 8
                yield [(32, 21), (50, 39), (32, 56), (14, 39)][cur // 2] if small else 5
            return
        for (r, small), m in masks.items():
            # A stamp can cover any already explained pixels, but all of
            # its still visible pixels must match a single palette entry.
            bits = mask(m) & ~used
            if not bits:
                continue
            for ink, a in areas.items():
                if bits & ~a:
                    continue
                dist = abs(r - d)
                price = 1 + (min(dist, 8 - dist) + (ink != c) if d >= 0 else 0)
                heappush(
                    queue,
                    (cost + price, bits | used, r, ink, steps + [(r, ink, small)]),
                )
