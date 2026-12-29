"""Infer tank topology, surface heights and the shortest sequence of transfers."""

import numpy as np


def fluid(frame):
    # Rotate so all transfer switches are at the bottom of their chambers.
    rot = max(range(4), key=lambda i: np.where(np.rot90(frame, i) == 9)[0].mean())
    g = np.rot90(frame, rot).copy()
    g[g == 7] = 3
    y = np.where(g == 9)[0]
    bottom = int(max(y)) + 1
    d = next(i for i in range(1, 6) if not (g[bottom - 1 - i] == 9).any())

    def click(y, x):
        for _ in range(rot):
            y, x = x, 63 - y
        return int(x), int(y)

    # walls run down to the base
    walls = [
        int(i)
        for i in np.where(g[bottom - 1] == 5)[0]
        if i == 0 or g[bottom - 1, i - 1] != 5
    ]
    edges = [0] + [i + d for i in walls]
    n = len(edges)
    controls = []
    caps = []
    gates = []
    desired = {}
    actors = {}
    for i, r in enumerate(walls):
        top = int(np.where(g[:, r] == 5)[0].min())
        caps.append((bottom - top) // d)
        for j in (-1, d):
            if g[bottom - 1, r + j] == 9:
                dest = i + int(j > 0)
                controls.append((dest, 2 * i + 1 - dest, click(bottom - 1, r + j)))
        for k in np.unique(g[top:bottom, r]):
            if k == 5:
                continue
            y = int(np.where(g[:, r] == k)[0].max())
            if k == 1:
                gates.append((i, i + 1, bottom - y - 1, click(y - 1, r)))
            else:
                desired[int(k)] = (i, i + 1, bottom - y - 1)
    starts = []
    bases = [0] * n
    caps = [min(caps[max(0, i - 1) : i + 1]) for i in range(n)]
    split = []
    for i, (left, right) in enumerate(zip(edges, walls + [64])):
        p = g[:bottom, left:right]
        barriers = np.where((p == 5).sum(axis=1) > d)[0]
        low = int(barriers.max()) + 1 if barriers.size else 0
        if low:
            caps[i] = (bottom - low) // d
            split.append((i, low - d))
        levels = np.where(p[low:] == 0)[0]
        starts.append((bottom - low - int(levels.min())) // d if levels.size else 0)
        for k in np.unique(p[low:]):
            if k >= 6 and k != 9:
                actors[int(k)] = i
    gates = [
        entry for entry in gates if entry[2] <= min(caps[entry[0]], caps[entry[1]]) * d
    ]
    # A horizontal divider creates an upper chamber linked to the shared reservoir.
    for i, base in split:
        r = walls[0 if i == 0 else -1]
        adj = 1 if i == 0 else n - 2
        p = g[:base, edges[i] : (walls + [64])[i]]
        node = len(starts)
        levels = np.where(p == 0)[0]
        starts.append((base - int(levels.min())) // d if levels.size else 0)
        bases.append(bottom - base)
        top = int(np.where(g[:, r] == 5)[0].min())
        caps.append((base - top) // d)
        for k in np.unique(p):
            if k >= 6 and k != 9:
                actors[int(k)] = node
        for j in (-1, d):
            dest = node if (j < 0) == (i == 0) else adj
            controls.append((dest, node + adj - dest, click(base - 1, r + j)))
        for k in np.unique(g[top:base, r]):
            if k == 5:
                continue
            y = int(np.where(g[top:base, r] == k)[0].max()) + top
            if k == 1:
                gates.append((node, adj, bottom - y - 1, click(y - 1, r)))
            else:
                desired[int(k)] = (node, adj, bottom - y - 1)
    if split:
        for i in range(n):
            if not bases[i] and i not in dict(split):
                caps[i] = max(
                    caps[i],
                    (bottom - min(np.where(g[:, r] == 5)[0].min() for r in walls)) // d,
                )

    if actors.keys() != desired.keys():
        return
    colors = sorted(actors)
    positions = tuple(actors[k] for k in colors)
    start = tuple(starts), positions
    # One edge is either a one-unit transfer or a gate swap at equal surface height.
    q = [start]
    seen = {start: None}

    def add(state, action):
        if state not in seen:
            seen[state] = (h, pos), action
            q.append(state)

    for h, pos in q:
        if all(
            p in (i, j) and h[p] * d + bases[p] == target
            for k, p in zip(colors, pos)
            for i, j, target in [desired[k]]
        ):
            path = []
            s = (h, pos)
            while seen[s]:
                s, a = seen[s]
                path.append(a)

            return path[::-1]
            return
        if len(q) > 500000:
            break
        for dst, src, button in controls:
            if h[src] > 0 and h[dst] < caps[dst]:
                z = list(h)
                z[dst] += 1
                z[src] -= 1
                add((tuple(z), pos), button)
        for i, j, target, button in gates:
            if h[i] * d + bases[i] == h[j] * d + bases[j] == target:
                new = tuple(i + j - p if p in (i, j) else p for p in pos)
                add((h, new), button)
