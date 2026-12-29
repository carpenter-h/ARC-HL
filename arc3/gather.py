import numpy as np

from arc_heuristic.objects import _components


def gather(g):
    """Attract equal squares in pairs, then deliver the requested sizes to blue circles."""
    colors = [10, 6, 15, 11, 12, 8]
    Y, X = np.indices(g.shape)

    def read(g, header):
        pieces = []
        for cells in _components(
            np.where(np.isin(g, colors) & ((Y < 10) if header else (Y >= 10)), g, 0),
            True,
        ):
            y, x = min(cells)
            c = g[y, x]
            if header and y < 2:
                continue
            pieces.append((colors.index(c), y, x, int(len(cells) ** 0.5)))
        return pieces

    required = [c for c, y, x, w in sorted(read(g, True), key=lambda p: p[2])]
    while True:
        pieces = read(g, False)
        dests = [
            (np.min(cells, 0) + np.max(cells, 0)) // 2
            for cells in _components(g == 9, False)
            if len(cells) > 5
        ]
        goals = required.copy()
        for i, (c, y, x, w) in enumerate(pieces):
            if c in goals:
                for j, (r, s) in enumerate(dests):
                    if abs(y + w // 2 - r) <= 2 and abs(x + w // 2 - s) <= 2:
                        goals.remove(c)
                        dests.pop(j)
                        pieces[i] = (-1, y, x, w)
                        break
        if not dests:
            return
        if not goals and 7 in g[:10] and 14 not in g[:10]:
            p = np.rint(np.argwhere(g[10:] == 7).mean(0) + [10, 0]).astype(int)
            delta = dests[0] - p
            g = np.asarray(
                (
                    yield tuple(
                        map(
                            int,
                            (
                                p
                                + np.rint(
                                    delta * min(1, 8 / max(1, np.linalg.norm(delta)))
                                )
                            )[::-1],
                        )
                    )
                )
            )
            continue
        if not goals or not pieces:
            return
        # A click pulls every piece with at least one pixel inside its radius.
        masks = []
        danger = (g == 7).sum() >= 16
        for c, y, x, w in pieces:
            masks.append(
                np.maximum(0, np.maximum(y - Y, Y - y - w + 1)) ** 2
                + np.maximum(0, np.maximum(x - X, X - x - w + 1)) ** 2
                <= 64
            )
        count = sum(masks)
        if 13 in g[:6]:
            goals.sort()
            # Merge the hunters by rank once the largest square has been reduced.
            hunters = None
            for color in [7, 14]:
                pts = [
                    (int(y + 2), int(x))
                    for y, x in np.argwhere(g == color)
                    if 10 <= y < 62
                    and 2 <= x <= 61
                    and g[y + 2, x - 2] == g[y + 2, x + 2] == color
                ]
                if len(pts) < 2:
                    continue
                _dist, a, b = min(
                    (np.hypot(r - t, s - u), (r, s), (t, u))
                    for r, s in pts
                    for t, u in pts
                    if (r, s) < (t, u)
                )
                if len(pts) == 2 and max(c for c, *_ in pieces) > max(goals):
                    break
                y, x = a
                r, s = b
                if color == 7:
                    hunters = ((x + s) // 2, (y + r) // 2)
                else:
                    y, x = min(pts, key=lambda a: a[1])
                    r, s = max(pts, key=lambda a: a[1])
                    hunters = (max(s - 10, (x + s) // 2), r)
                break
            if hunters:
                g = np.asarray((yield hunters))
                continue
            if 13 in g[10:]:
                y, x = np.argwhere(g[10:] == 13).mean(0) + [10, 0]
                c, r, s, w = next(p for p in pieces if p[0] >= 0)
                a = (round((s + w // 2 + x) / 2), round((r + w // 2 + y) / 2))
                g = np.asarray((yield a))
                continue
        best = None
        for i, (c, y, x, w) in enumerate(pieces):
            if c < 0 or c > max(goals):
                continue
            y += w // 2
            x += w // 2
            for j in range(i, len(pieces)):
                d, r, s, _v = pieces[j]
                if d != c:
                    continue
                merge = i != j
                if merge and c >= max(goals):
                    continue
                legal = (
                    masks[i]
                    & masks[j]
                    & (count == 1 + merge)
                    & (Y >= 11)
                    & (Y < 62)
                    & (X > 0)
                    & (X < 63)
                )
                if not legal.any():
                    continue
                val = c + int(merge)
                others = [
                    (a + b // 2, k + b // 2)
                    for l, (t, a, k, b) in enumerate(pieces)
                    if l not in [i, j] and t == val
                ]
                dest = val == goals[0] and (len(others) == 0 or val == max(goals))
                if not dest and not others and not merge:
                    continue
                locations = dests if danger and merge or dest or not others else others
                if 14 in g[:10] and 13 not in g[:6] and dest:
                    locations = [locations[0]]
                distance = np.minimum.reduce(
                    [np.hypot(Y - a, X - b) for a, b in locations]
                )
                score = distance + np.where(legal, 0, 1e4)
                a, b = map(int, np.unravel_index(score.argmin(), score.shape))
                value = (
                    (100 if merge else 0)
                    + (40 if dest else 0)
                    - score[a, b]
                    + c * (90 if danger else -3)
                )
                if not merge and distance[y, x] <= distance[a, b]:
                    continue
                if best is None or value > best[0]:
                    best = value, (b, a)
        if not best and max(c for c, *_ in pieces) > max(goals):
            # Wait away from the pieces while a hunter shrinks an oversized square.
            g = np.asarray((yield (2, 12)))
            continue
        if not best:
            return
        g = np.asarray((yield best[1]))
