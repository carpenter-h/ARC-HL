import itertools

import numpy as np

from arc_heuristic.objects import _components


def bridges(g):
    width = next(
        x
        for x in range(32, 44, 2)
        if np.all(g[12:40:4, x] == 0) or np.all(g[10:40:4, x] == 0)
    )
    remote = 14 in g[:, width + 2 :]

    def read(g):
        h = g[::2, :width:2]
        ground = ~np.isin(h, [0, 3, 4, 5]) & (g[1::2, :width:2] != 4)
        return (
            h,
            tuple(map(int, np.argwhere(h == 14)[0])),
            set(map(tuple, np.argwhere(ground))),
        )

    def buttons(g):
        d = {}
        for c in [8, 9, 6, 15, 11, 2]:
            y, x = np.where(g[:, width + 2 :] == c)
            if c == 9 and len(y) > 50:
                y, x = y[y > 32], x[y > 32]
            if len(y) >= 22 and (not remote or c not in (9, 2, 8)):
                d[c] = int(x.mean()) + width + 2, int(y.mean())
        return d

    h, p, start = read(g)
    goal = tuple(map(int, np.argwhere(h == 11)[0])) if not remote else (-1, -1)
    pads = set(
        map(
            tuple,
            np.argwhere(
                (h == 6) & (g[1::2, :width:2] == 7)
                | (h == 7) & (g[1::2, :width:2] == 6)
            ),
        )
    )
    change = {}
    phase = {}
    visited = set()
    rail = 10 in g[:, width:] and not remote

    def route(origin, target):
        todo = [(origin, [])]
        seen = {origin}
        for (r, c), path in todo:
            if (r, c) == target:
                return path
            for i, (a, b) in enumerate(dirs):
                q = r + 4 * a, c + 4 * b
                if q in track and q not in seen:
                    seen.add(q)
                    todo.append((q, path + [i]))

    dirs = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    if rail or remote:
        # The red grabber moves four pixels at a time on the white rail.
        red = sorted(_components(g[:62, :width] == 8, False), key=len, reverse=True)

        def center(cells):
            return tuple(map(int, (np.min(cells, 0) + np.max(cells, 0) + 1) // 2))

        origin = center(red[0])
        track = {
            (y, x)
            for y in range(2, 61)
            for x in range(2, width - 1)
            if (origin[0] - y) % 4 == (origin[1] - x) % 4 == 0
            and np.isin(g[y - 1 : y + 1, x - 1 : x + 1], [0, 8, 12]).all()
        }
    if rail:
        keys = buttons(g)
        icons = sorted(
            center(t)
            for t in _components(np.isin(g[:, width:], [9, 10]), False)
            if len(t) == 16
        )
        controls = [(icons[i][1] + width, icons[i][0]) for i in (1, 3, 0, 2)]
        source = set(map(tuple, np.argwhere(h == 12)))
        mount = min(
            [p for p in track if g[p] != 12],
            key=lambda p: np.linalg.norm(np.array(p) - np.mean(list(source), 0) * 2),
        )
        turns = [
            mount,
            (max(r for r, c in track), mount[1]),
            (max(r for r, c in track), min(c for r, c in track)),
        ]

        def bridge(t):
            return {
                (r + (t[0] - mount[0]) // 2, c + (t[1] - mount[1]) // 2)
                for r, c in source
            }

        change[0] = [
            bridge(p) ^ bridge(q) for p, q in zip(turns, turns[1:] + turns[:1])
        ]
        phase[0] = 0
        for i in route(origin, mount):
            g = np.asarray((yield controls[i]))
        g = np.asarray((yield keys[8]))
    while True:
        keys = buttons(g)
        # Probe each new control. Record the walkable cells that change on each click.
        for c, a in keys.items():
            if c in change or rail and c == 8:
                continue
            before = read(g)[2]
            modes = [before]
            for _ in range(10 if c in [2, 11] else 1):
                g = np.asarray((yield a))
                modes.append(read(g)[2])
                if modes[-1] == before:
                    break
            if c not in [2, 11] and modes[-1] != before:
                modes.append(before)
                phase[c] = 1
            else:
                phase[c] = 0
            change[c] = [b ^ d for b, d in itertools.pairwise(modes)]
        h, p, start = read(g)
        if remote and 10 in g[46:50, 48:54]:
            goal = min(pads)
        if remote and p == goal:
            # Match the portal's color to the remote control, then to the exit.
            rainbow = (51, 47)
            # The selector cycles from pink through red, yellow and blue.
            cycle = [6, 8, 11, 9]
            for _ in range(cycle.index(9)):
                g = np.asarray((yield rainbow))
            g = np.asarray((yield keys[6]))
            mount = center(red[1])
            active = None
            for source, dest in [(origin, mount), (mount, min(track))]:
                for d in route(source, dest):
                    if active != d:
                        if active is not None:
                            g = np.asarray((yield (active ^ 1) + 1))
                        g = np.asarray((yield d + 1))
                        active = d
                    g = np.asarray((yield [(51, 33), (51, 41), (47, 37), (55, 37)][d]))
                g = np.asarray((yield (51, 18)))
            if active is not None:
                g = np.asarray((yield (active ^ 1) + 1))
            g = np.asarray((yield keys[6]))
            for _ in range((cycle.index(11) - cycle.index(9)) % len(cycle)):
                g = np.asarray((yield rainbow))
            g = np.asarray((yield keys[6]))
            # Path through the newly placed span to the yellow exit.
            h = g[::2, ::2]
            target = tuple(np.argwhere(h == 11)[0])
            todo = [(tuple(np.argwhere(h[:, :20] == 14)[0]), [])]
            seen = set()
            for (r, c), path in todo:
                if (r, c) in seen:
                    continue
                seen.add((r, c))
                if (r, c) == target:
                    for k in path:
                        yield k
                    return
                for k, (dy, dx) in enumerate(dirs, 1):
                    q = r + dy, c + dx
                    if 0 <= q[0] < 32 and 0 <= q[1] < 32 and h[q] in [2, 8, 11, 12]:
                        todo.append((q, path + [k]))
            return
        if p in visited:
            return
        visited.add(p)
        # A search state consists of the player position and all switch phases.
        floors = {tuple(phase.values()): start}
        queue = [(p, start, [], tuple(phase.values()))]
        seen = set()
        best = []
        for (y, x), tiles, path, idx in queue:
            if ((y, x), idx) in seen:
                continue
            seen.add(((y, x), idx))
            if (y, x) == goal:
                best = path
                break
            if (
                not best
                and (y, x) not in visited | pads
                and h[y, x] in [8, 15, 10]
                and 2 in h[max(0, y - 1) : y + 2, max(0, x - 1) : x + 2]
                and h[y, x] not in keys
                and (2 in g[y * 2 : y * 2 + 2, x * 2 : x * 2 + 2] or remote)
            ):
                best = path
            for k, (dy, dx) in enumerate(dirs, 1):
                q = y + dy, x + dx
                if q in tiles:
                    queue.append((q, tiles, path + [k], idx))
            for j, (c, changes) in enumerate(change.items()):
                if goal in pads and c == 6:
                    continue
                diff = changes[idx[j]]
                if (diff or c == 6 and (y, x) in pads) and (y, x) not in diff:
                    new = idx[:j] + ((idx[j] + 1) % len(changes),) + idx[j + 1 :]
                    dest = (
                        next(iter(pads - {(y, x)}))
                        if c == 6 and (y, x) in pads
                        else (y, x)
                    )
                    if new not in floors:
                        floors[new] = tiles ^ diff
                    queue.append((dest, floors[new], path + [(c,)], new))
        if not best:
            return
        for a in best:
            if isinstance(a, tuple):
                c = a[0]
                if c == 0:
                    t = phase[0]
                    seq = [controls[i] for i in route(turns[t], turns[(t + 1) % 3])]
                else:
                    seq = [keys[c]]
                phase[c] = (phase[c] + 1) % len(change[c])
            else:
                seq = [a]
            for k in seq:
                g = np.asarray((yield k))
            if buttons(g) != keys:
                break
