import numpy as np


def cargo(g):
    """Plan rigid two-cell carries. Hand cargo across striped borders to allies."""
    bias, side, skip, pre = 2, 5, False, 0

    def read(g):
        grid = g[:60:4, ::4]
        middle = g[1:60:4, 1::4]
        player = tuple(map(int, np.argwhere(middle == 14)[0]))
        goods = {
            (int(y), int(x)): int(middle[y, x])
            for y, x in np.argwhere(((grid == 4) | (grid == 3)) & (middle == 9))
        }
        held = [(int(y), int(x)) for y, x in np.argwhere((grid == 0) & (middle == 9))]
        obstacles = set(
            map(tuple, np.argwhere((middle == 12) | ((grid == 5) & (middle == 9))))
        )
        return player, goods, held, obstacles

    grid = g[:60:4, ::4]
    targets = {(int(y), int(x)) for y, x in np.argwhere((grid == 9) | (grid == 2))}
    walls = {
        (int(r), int(c)) for r, c in np.argwhere((grid == 2) & (g[:60:4, 1::4] == 1))
    }
    if walls:
        if len({x for y, x in walls}) == 1:
            walls = {(i, next(iter(walls))[1]) for i in range(15)}
        targets = walls
    dirs = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    order = dirs

    def path(p, blocked, dy=0, dx=0):
        queue = [(p, "")]
        seen = {p}
        for (r, c), seq in queue:
            yield (r, c), seq
            for k, (a, b) in [(dirs.index(d) + 1, d) for d in order]:
                q = r + a, c + b
                z = r + a + dy, c + b + dx
                if (
                    q not in solid
                    and z not in solid
                    and q not in walls
                    and q not in seen
                    and q not in blocked
                    and z not in blocked
                    and all(0 <= i < 15 and 0 <= j < 16 for i, j in [q, z])
                ):
                    queue.append((q, seq + str(k)))
                    seen.add(q)

    solid = set(map(tuple, np.argwhere(grid == 5)))
    if solid and not walls:
        bias, side, skip, pre = 2, 5, True, 3

    def intercept():
        # A yellow outline means the rival is in reach and we face it.
        nonlocal order
        if 11 in g:
            return 5
        robots = set(map(tuple, np.argwhere(g[1:60:4, 1::4] == 15)))
        for (y, x), seq in path(player, goods.keys() | obs | robots):
            for k, (dy, dx) in enumerate(dirs, 1):
                if (y + dy, x + dx) in robots:
                    if len(seq) < 2 and not split:
                        order = order[2:] + order[:2]
                    return int(seq[0]) if seq else k
        return 2

    split = 15 in g and walls
    if split:
        side, pre = 0, 0
        targets = walls | {
            tuple(p) for p in np.argwhere(grid == 9) if p[0] > max(r for r, c in walls)
        }
    elif 15 in g:
        targets = {
            (r, c)
            for r, c in targets
            if 9 in g[4 * r : 4 * r + 4, 4 * c : 4 * c + 4] and grid[r, c] != 4
        }
        if 12 in g:
            pre, side = 4, 0
        while True:
            player, goods, _, obs = read(g)
            if 15 in g[1:60:4, 1::4]:
                g = np.asarray((yield intercept()))
                continue
            if obs:
                break
            # In narrow passages we may have to drop and re-grip in transit.
            best = None
            for box in goods.keys() - targets:
                blocked = goods.keys() - {box} | solid
                queue = [(player, box, False, "")]
                seen = set()
                for p, q, carry, seq in queue:
                    if (p, q, carry) in seen or best and len(seq) >= len(best):
                        continue
                    seen.add((p, q, carry))
                    if q in targets:
                        best = seq + "5"
                        break
                    if carry:
                        queue.append((p, q, False, seq + "5"))
                    for k, (a, b) in enumerate(dirs, 1):
                        v = p[0] + a, p[1] + b
                        w = (q[0] + a, q[1] + b) if carry else q
                        if v == w and not carry:
                            queue.append((p, q, True, seq + str(k) + "5"))
                        elif (
                            v not in blocked
                            and w not in blocked
                            and all(0 <= i < 15 and 0 <= j < 16 for i, j in [v, w])
                        ):
                            queue.append((v, w, carry, seq + str(k)))
            if not best:
                return
            for a in best:
                g = np.asarray((yield int(a)))
    # Allocate deliveries by the outstanding demand in each isolated zone.
    regions = []
    if walls and not split:
        for robot in sorted(read(g)[3]):
            space = set(dict(path(robot, solid)))
            ends = {
                p for p in walls if any((p[0] + a, p[1] + b) in space for a, b in dirs)
            }
            demand = sum(grid[p] == 9 or grid[p] == 2 for p in space)
            regions.append((space, ends, demand))

    while True:
        player, goods, held, obs = read(g)
        if split and 15 not in g:
            split = False
            targets = {tuple(p) for p in np.argwhere(grid == 9)}
        if len(regions) > 1:
            count = goods.keys() | set(
                map(tuple, np.argwhere((g[:60:4, ::4] == 5) & (g[1:60:4, 1::4] == 9)))
            )
            targets = set().union(
                *(ends for space, ends, n in regions if len(count & (space | ends)) < n)
            )
        if held:
            (y, x) = held[0]
            dy = y - player[0]
            dx = x - player[1]
            if (y, x) in targets and not solid or (y, x) in targets and walls:
                seq = ""
            else:
                choices = [
                    (len(s) + side * (c + dx) if obs and not walls else len(s), s)
                    for (r, c), s in path(player, goods.keys() | obs, dy, dx)
                    if (r + dy, c + dx) in targets
                ]
                seq = min(choices, default=(0, ""))[1]
            g = np.asarray((yield int(seq[0]) if seq else 5))
            continue
        nav = dict(path(player, goods.keys() | obs))
        best = None
        for y, x in goods:
            if (
                split
                and 15 in g
                and x < min(c for r, c in walls)
                or (y, x) in targets
                or (y, x) in walls
            ):
                continue
            for k, (dy, dx) in enumerate(dirs, 1):
                p = y - dy, x - dx
                if p not in nav:
                    continue
                for (r, c), seq in path(p, (goods.keys() - {(y, x)}) | obs, dy, dx):
                    q = r + dy, c + dx
                    if q not in targets:
                        continue
                    plan = nav[p] + ("" if skip and nav[p].endswith(str(k)) else str(k))
                    cost = (
                        15 * (pre != 0 and pre != k)
                        + len(plan)
                        + len(seq)
                        - bias
                        * min((abs(y - oy) + abs(x - ox) for oy, ox in obs), default=0)
                    )
                    if not best or cost < best[0]:
                        best = cost, plan
                    break
        if not best:
            if split and 15 in g[1:60:4, 1::4]:
                g = np.asarray((yield intercept()))
            else:
                g = np.asarray((yield 3))
            continue

        for a in best[1]:
            g = np.asarray((yield int(a)))
        g = np.asarray((yield 5))
