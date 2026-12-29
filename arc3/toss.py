"""Plan selectable blocks, thrown crates and timed pistons on a three-pixel grid."""

import numpy as np

from arc_heuristic.objects import _components


def toss(g):
    g = g[:63]
    objects = []
    for kind, mask in enumerate((g == 14, g == 11, (g == 12) | (g == 13), g == 4)):
        for part in _components(mask, False):
            y, x = np.min(part, axis=0)
            h, w = np.ptp(part, axis=0) + 1
            if kind == 3:
                y += 1
                x += 1
                h -= 2
                w -= 2
            if min(h, w) < 3:
                continue
            objects.append((kind, int(y), int(x), int(h), int(w)))

    from functools import lru_cache
    from heapq import heappop, heappush
    from itertools import permutations

    sy, sx = objects[0][1] % 3, objects[0][2] % 3

    def point(y, x):
        return ((y - sy) // 3) * 32 + (x - sx) // 3

    def click(p):
        return (p % 32 * 3 + sx + 1, p // 32 * 3 + sy + 1)

    goals = {}
    pieces = []
    for k, y, x, h, w in objects:
        shape = tuple(
            i * 32 + j
            for i in range(h // 3)
            for j in range(w // 3)
            if h < 9 or i == 1 or j == 1
        )
        p = point(y, x)
        if k == 3:
            goals.setdefault(shape, []).append(p)
        else:
            pieces.append((k, p, shape))
    green = [i for i, (k, p, s) in enumerate(pieces) if k == 0]
    yellow = [i for i, (k, p, s) in enumerate(pieces) if k == 1]
    enemy = [i for i, (k, p, s) in enumerate(pieces) if k == 2]
    active = next(
        i
        for i in green
        if 0
        in g[
            objects[i][1] : objects[i][1] + objects[i][3],
            objects[i][2] : objects[i][2] + objects[i][4],
        ]
    )
    # A launch crosses purple gaps but cannot pass through gray walls.
    hard = set()
    safe = set()
    for y in range(sy, 61, 3):
        for x in range(sx, 61, 3):
            patch = g[y : y + 3, x : x + 3]
            if 2 not in patch:
                hard.add(point(y, x))
                if 15 not in patch:
                    safe.add(point(y, x))
    dirs = (-32, 32, -1, 1)
    masks = []
    land = []
    for k, p, s in pieces:
        masks.append(
            {
                z: sum(1 << (z + j) for j in s)
                for z in hard
                if all(z + j in hard for j in s)
            }
        )
        land.append({z for z in masks[-1] if all(z + j in safe for j in s)})
    groups = {}
    for i, (k, p, s) in enumerate(pieces):
        if k != 2:
            groups.setdefault(s, []).append(i)

    def move(pos, i, d):
        p = pos[i] + d
        if p not in land[i]:
            return
        change = list(pos)
        for j, q in enumerate(pos):
            if j == i:
                continue
            if masks[i][p] & masks[j][q]:
                new = launch(pos, j, d)
                if new == q:
                    return
                change[j] = new
                break
        else:
            change[i] = p
        return tuple(change)

    def launch(pos, i, d):
        occ = sum(masks[k][z] for k, z in enumerate(pos) if k != i)
        return throw(i, pos[i], d, occ)

    def throw(i, p, d, occ):
        last = p
        for step in range(1, 22):
            q = p + d * step
            if q not in masks[i] or masks[i][q] & occ:
                break
            if q in land[i]:
                last = q
                if step >= 5:
                    break
        return last

    partial = 12 in g

    # The orange portion of a piston shows how far its cycle has progressed.
    def tick(pos, i, t):
        for j in enemy:
            if (t + int(partial) * 2) % 6:
                continue
            d = (
                (-1 if len(pieces[j][2]) == 1 else 32)
                if partial
                else (-32 if pieces[j][1] // 32 > 10 else 32)
            )
            z = pos[i]
            for k in range(1, 4):
                if masks[i][z] & masks[j].get(pos[j] + d * k, 0):
                    if z + d not in masks[i]:
                        break
                    z += d
            while z not in land[i] and z + d in masks[i]:
                z += d
            if z in land[i] and z != pos[i]:
                pos = pos[:i] + (z,) + pos[i + 1 :]
        return pos

    def distance(p, q):
        return abs((p >> 5) - (q >> 5)) + abs(p % 32 - q % 32)

    # Estimate remaining actions independently for each piece by searching backwards.
    @lru_cache(None)
    def estimate(i, goal):
        reverse = {}
        for p in land[i]:
            for d in dirs:
                if i in green and p + d in land[i]:
                    reverse.setdefault(p + d, []).append(p)
                z = throw(i, p, d, 0)
                if z != p and (
                    i not in green
                    or p + d not in land[i]
                    or any(p + j * d not in land[i] for j in range(1, 6))
                ):
                    reverse.setdefault(z, []).append(p)
        dist = {goal: 0}
        q = [goal]
        for p in q:
            for z in reverse.get(p, []):
                if z not in dist:
                    dist[z] = dist[p] + 1
                    q.append(z)
        return dist

    def find(pos, active, t, ids, cap=100000, only=None, aim=None):
        goals_for = [(ix, goals[s]) for s, ix in groups.items() if ix[0] in ids]

        def heuristic(pos):
            if aim:
                return aim(pos)
            value = 0
            for ix, gg in goals_for:
                value += min(
                    sum(
                        estimate(i, z).get(pos[i], 40) + distance(pos[i], z) * 0.15
                        for i, z in zip(ix, zs)
                    )
                    for zs in permutations(gg)
                )
            return value

        start = (pos, active, t)
        costs = {start: 0}
        q = [(0, 0, start, [])]
        while q:
            _, c, state, path = heappop(q)
            if costs[state] != c:
                continue
            if len(costs) > cap:
                return
            pos, active, t = state
            if heuristic(pos) == 0:
                return path, state
            for i in green if only is None else [only]:
                sw = int(i != active)
                for a, d in enumerate(dirs, 1):
                    new = move(pos, i, d)
                    if new is None:
                        continue
                    time = (t + 1) % 6 if enemy else 0
                    if enemy:
                        for obj in green + yellow:
                            new = tick(new, obj, time)
                        if (
                            sum(masks[o][p].bit_count() for o, p in enumerate(new))
                            != sum(masks[o][p] for o, p in enumerate(new)).bit_count()
                        ):
                            continue
                    node = new, i, time
                    cost = c + sw + 1
                    if costs.get(node, 999) <= cost:
                        continue
                    costs[node] = cost
                    heappush(
                        q,
                        (
                            cost + 3 * heuristic(new),
                            cost,
                            node,
                            path + ([click(pos[i])] if sw else []) + [a],
                        ),
                    )

    pos = tuple(p for k, p, s in pieces)

    t = 0
    plan = []
    if enemy and yellow and len(green) > 1:
        crate = yellow[0]
        ram = min(enemy, key=lambda j: pos[j])
        launchers = []
        for p in land[ram]:
            if not masks[ram][p] & masks[crate][pos[crate]]:
                trial = pos[:ram] + (p,) + pos[ram + 1 :]
                if tick(trial, crate, 0)[crate] > pos[crate]:
                    launchers.append(p)

        if not launchers:
            return

        # When the crate is isolated, move a piston into place first. Search one
        # selectable block at a time until the piston can reach the crate.
        def gap(z):
            return min(distance(z, p) for p in launchers)

        for stage in range(4):
            original = gap(pos[ram])
            if not original:
                break
            solutions = []
            for i in green:
                res = find(
                    pos,
                    active,
                    t,
                    [],
                    cap=5000,
                    only=i,
                    aim=lambda state, i=i, original=original: (
                        0
                        if gap(state[ram]) < original
                        else distance(state[i], state[ram]) + 1
                    ),
                )
                if res:
                    solutions.append(res)
            if not solutions:
                return
            steps, (pos, active, t) = min(solutions, key=lambda sol: len(sol[0]))

            plan += steps

        solutions = []
        for i in green:
            res = find(pos, active, t, yellow, cap=5000, only=i)
            if res:
                solutions.append(res)
        if solutions:
            steps, (pos, active, t) = min(solutions, key=lambda sol: len(sol[0]))

            plan += steps
        for a in plan:
            yield a
    res = find(pos, active, t, green + yellow)
    if res:
        for a in res[0]:
            yield a
