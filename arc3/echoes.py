"""Schedule recordings on pressure plates, then navigate while they replay."""

import numpy as np

from arc_heuristic.objects import _components


def echoes(g):
    from itertools import permutations

    green = None
    nodes = set()
    switches = {}
    gates = {}
    portals = {}
    wires = {
        p: i
        for i, part in enumerate(
            _components(np.where(np.isin(g, [8, 11, 15]), g, 0), True)
        )
        for p in part
    }
    for y in range(4, 62, 6):
        for x in range(4, 62, 6):
            a = g[y - 2 : y + 3, x - 2 : x + 3]
            if 0 in a:
                continue
            p = y, x
            nodes.add(p)
            col = g[p]
            if (a == 14).sum() == 24:
                green = p
            if col == 9:
                end = p
            if (a == 9).sum() == 24:
                start = p
            if col in (8, 11, 15) and (a == col).sum() >= 9:
                if (a == col).sum() > 18:
                    gates[p] = wires[p]
                else:
                    switches[p] = int(col), wires[p]
            if g[y - 3, x - 3] == 15 and g[y + 3, x + 3] == 15 and col == 5:
                portals[p] = wires[y - 3, x - 3]

    # The green partner can trigger a portal in its own connected region.
    region = set()
    if green:
        todo = [green]
        for y, x in todo:
            if (y, x) in nodes - region:
                region.add((y, x))
                todo.extend([(y + 6, x), (y - 6, x), (y, x + 6), (y, x - 6)])
    must = [
        p for p, (v, k) in switches.items() if v != 11 and (v == 8 or p not in region)
    ]

    def path(target, prior):
        queue = [(start, green, frozenset(), "", [])]
        seen = set()
        horizon = max(map(len, prior), default=0)
        for (r, c), other, on, seq, history in queue:
            t = len(seq)
            # Earlier recordings freeze on their final squares. Red gates check
            # current positions, while portal triggers check new arrivals.
            held = {s[min(t, len(s)) - 1] for s in prior} if t else set()
            future = {s[min(t, len(s) - 1)] for s in prior}
            for i, (dr, dc) in enumerate([(-6, 0), (6, 0), (0, -6), (0, 6)], 1):

                def move(pos, dr=dr, dc=dc, on=on, held=held):
                    if not pos:
                        return
                    v = pos[0] + dr, pos[1] + dc
                    if (
                        v not in nodes
                        or v in gates
                        and not (
                            gates[v] in on
                            or any(
                                switches[p][1] == gates[v]
                                for p in held
                                if p in switches
                            )
                        )
                    ):
                        return pos
                    return v

                v = move((r, c))
                extra = move(other)
                if v in portals and any(
                    switches.get(p) == (15, portals[v])
                    for p in (future | {extra}) - (held | {other})
                ):
                    v = next(q for q in portals if q != v and portals[q] == portals[v])
                now = on
                for p in (future | {v, extra}) - (held | {(r, c), other}):
                    if p in switches and switches[p][0] == 11:
                        now = now ^ {switches[p][1]}
                new = seq + str(i)
                if v == target:
                    return new, history + [v]
                key = v, extra, now, min(t + 1, horizon)
                if key not in seen:
                    seen.add(key)
                    queue.append((v, extra, now, new, history + [v]))

    for order in permutations(must):
        prior = []
        actions = []
        for target in (*order, end):
            res = path(target, prior)
            if not res:
                break
            seq, hist = res
            prior.append(hist)
            actions.append(seq)
        else:
            for a in "5".join(actions):
                yield int(a)
            return
