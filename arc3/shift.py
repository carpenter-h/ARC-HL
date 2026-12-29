"""Search a sliding maze with glyph transforms, fuel pickups and moving switches."""

from collections import deque

import numpy as np


def avatar(g):
    return tuple(np.argwhere((g == 12) & (np.roll(g, -2, 0) == 9))[0] + [2, 2])


def switch(cell):
    return "c" if 8 in cell else "s" if cell[0, 0] == 0 else "r"


def launch(g, r, c, cells):
    # White strips propel the avatar to the last free tile opposite the strip.
    for i, j in [(-1, 0), (1, 0), (0, 1), (0, -1)]:
        if g[r + 3 * i, c + 3 * j] == 1:
            while (r - 5 * i, c - 5 * j) in cells:
                r -= 5 * i
                c -= 5 * j
            break
    return r, c


def scout(g):
    base = g.copy()
    world = np.full_like(g, 5)
    visits = {}
    found = False
    start = avatar(g)
    for step in range(120):
        pos = avatar(g)
        r, c = pos
        visits[pos] = visits.get(pos, 0) + 1
        if pos == start and step and (g[61] == 11).sum() == 42 and found:
            break
        fresh = g.copy()
        fresh[r - 2 : r + 3, c - 2 : c + 3] = 3
        # Preserve the original contents of a cell after consuming a refill.
        valid = (fresh != 5) & ((world == 5) | (world == 3) | (world == 4))
        world[valid] = fresh[valid]
        cells = set()
        prize = False
        kinds = set()
        for y in range(7, 58, 5):
            for x in range(11, 60, 5):
                if x == 11 and y >= 52:
                    continue
                tile = world[y - 1 : y + 2, x - 1 : x + 2]
                if 4 in tile or (tile == 5).all():
                    continue
                if 5 in tile and tile.max() > 5:
                    prize = True
                    continue
                if 0 in tile:
                    kinds.add(switch(tile))
                if world[y, x] != 5:
                    cells.add((y, x))
        found = prize and len(kinds) == 3

        # Plan to a vantage point with the most unexplored area per step.
        q = [(pos, "")]
        reached = {pos}
        best = -1
        act = 1
        for (y, x), path in q:
            if path:
                unknown = sum(
                    world[i, j] == 5
                    for i in range(max(7, y - 15), min(58, y + 16), 5)
                    for j in range(max(11, x - 15), min(60, x + 16), 5)
                    if (i - y) ** 2 + (j - x) ** 2 <= 300
                )
                score = (unknown + 1) / (len(path) + 1) / (1 + visits.get((y, x), 0))
                if g[y - 1, x - 1] == 11 and (g[61] == 11).sum() <= 16:
                    score += 20 / len(path)
                if score > best:
                    best = score
                    act = int(path[0])
            for a, (dy, dx) in enumerate([(5, 0), (0, 5), (0, -5), (-5, 0)]):
                u, v = y + dy, x + dx
                if (u, v) not in cells:
                    continue
                u, v = launch(world, u, v, cells)
                if (u, v) in reached:
                    continue
                reached.add((u, v))
                q.append(((u, v), path + "2431"[a]))
        g = yield act
    world[52:, :12] = base[52:, :12]
    world[base != 5] = base[base != 5]

    return world


def route(g, fog=False):
    y, x = avatar(g)
    start = g[55:61:2, 3:9:2]
    fuelmax = 42 if (start.max() == 14) else 21
    # The shape switch cycles through these observed 3x3 silhouettes.
    cycle = [
        "010110011",
        "111001101",
        "110011101",
        "010010111",
        "101101111",
        "011101010",
    ]
    masks = [np.array(list(s)).reshape(3, 3) == "1" for s in cycle]
    glyphs = {
        np.rot90(m, -j).tobytes(): (i, j) for i, m in enumerate(masks) for j in range(4)
    }
    shape, angle = glyphs[(start != 5).tobytes()]
    q = deque([(y, x, angle, shape, int(start.max()), fuelmax, frozenset(), "")])
    seen = {}
    tiles = {}
    for r in range(y % 5, 60, 5):
        for c in range(x % 5, 62, 5):
            if min(r, c) < 2 or (r >= 52 and c < 12):
                continue
            cell = g[r - 1 : r + 2, c - 1 : c + 2]
            if 4 in cell or (cell == 5).all():
                continue
            tiles[r, c] = cell
    cells = {p for p, cell in tiles.items() if 5 not in cell}
    pads = {p: dest for p in tiles if (dest := launch(g, *p, cells)) != p}
    goals = {}
    items = {}
    period = 1
    for p, cell in tiles.items():
        if 5 in cell and cell.max() > 5 and 3 not in cell:
            goals[p] = (*glyphs[(cell != 5).tobytes()], int(cell.max()))
        if 11 in cell:
            items[p] = "f"
        if 0 in cell:
            items[p] = switch(cell)
    moving = {}
    for (r, c), kind in list(items.items()):
        if fog and kind == "r":
            moving[kind] = 7, c
            period = 10
            del items[r, c]
        elif (
            kind == "r"
            and (len(pads) > 5 or len(goals) > 1)
            or kind in "sc"
            and len(goals) > 1
        ):
            moving[kind] = r, c
            del items[r, c]
            period = 8 if len(goals) > 1 else 4
    edges = {}
    for r, c in tiles:
        edges[r, c] = [
            (str(a), pads.get((r + i, c + j), (r + i, c + j)))
            for a, (i, j) in enumerate([(-5, 0), (5, 0), (0, -5), (0, 5)], 1)
            if (r + i, c + j) in tiles
        ]

    # Moving switches bounce along corridors or orbit a central block.
    phases = []
    for t in range(period):
        phase = items.copy()
        for u, v in tiles:
            kind = None
            for what, (r0, c0) in moving.items():
                if fog:
                    if v == c0 and u == r0 + 5 * min(t + 1, 9 - t):
                        kind = what
                elif what == "c":
                    if (u - r0, v - c0) == [
                        (0, 0),
                        (0, -5),
                        (-5, -5),
                        (-10, -5),
                        (-10, 0),
                        (-10, 5),
                        (-5, 5),
                        (0, 5),
                    ][t]:
                        kind = what
                elif u == r0 and v == c0 + min(t, period - t) * (
                    -5 if period == 8 and what == "r" else 5
                ):
                    kind = what
            if kind:
                phase[u, v] = kind
        phases.append(phase)
    # Keep the most fuel seen at each position, glyph, switch phase and set of consumed tiles.
    while q:
        r, c, k, h, col, f, used, path = q.popleft()
        t = (len(path) + 1) % period
        for a, (u, v) in edges[r, c]:
            kind = phases[t].get((u, v))
            angle = k
            z = h
            color = col
            if kind == "c":
                color = {12: 9, 9: 14, 14: 8, 8: 12}[col]
            if kind == "s":
                z = (h + 1) % 6
            if kind == "r":
                angle = (angle + 1) % 4
            if (u, v) in goals:
                if goals[u, v] != (z, angle, color) and (u, v) not in used:
                    continue
                if len(goals) == 1 or all(p in used or p == (u, v) for p in goals):
                    return path + a
            fuel = f - 1
            refill = used
            if (u, v) in goals:
                refill = used | {(u, v)}
            if kind == "f" and (u, v) not in used:
                fuel = fuelmax
                refill = used | {(u, v)}
            key = (u, v, angle, z, color, refill, t)
            if seen.get(key, 0) < fuel:
                seen[key] = fuel
                q.append((u, v, angle, z, color, fuel, refill, path + a))


def shift(g):
    fog = (g == 5).sum() > 2000
    if fog:
        g = yield from scout(g)
    for a in route(g, fog) or "":
        yield int(a)
