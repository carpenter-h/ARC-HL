"""Peg solitaire with shared rail controls, permanent posts and scrolling boards."""

import numpy as np


def pegs(g):
    dirs = [(-6, 0), (6, 0), (0, -6), (0, 6)]
    last = 0

    def near(p, k):
        a, b = dirs[k - 1]
        return p[0] + a, p[1] + b

    for turn in range(60):
        coords = (
            np.argwhere(
                (g[1:-2, 1:-2] == 14)
                & (g[1:-2, :-3] == 14)
                & (g[:-3, 1:-2] == 14)
                & (g[:-3, :-3] != 14)
            )
            + 1
        )
        if not len(coords):
            return
        y, x = map(int, coords[0] % 6)
        cells = set()
        pegs = set()
        fixed = set()
        rails = set()
        cars = set()
        mobile = set()
        red = set()
        blue = set()
        for r in range(y, 63, 6):
            for c in range(x, 63, 6):
                p = r, c
                v = g[p]
                if v == 9 and g[r + 1, c + 1] != 9:
                    continue
                if v == 9:
                    blue.add(p)
                if (
                    v in [0, 7, 15, 12, 14, 8, 9]
                    and (g[max(r - 2, 0) : r + 4, max(c - 2, 0) : c + 4] == 11).sum()
                    >= 6
                ):
                    if v not in [12, 14, 8, 9]:
                        mobile.add(p)
                    cars.add(p)
                    rails.add(p)
                elif v in [1, 14, 8, 9]:
                    cells.add(p)
                elif (
                    v in [0, 7, 15]
                    and (g[max(0, r - 1) : r + 3, max(0, c - 1) : c + 3] == 15).sum()
                    >= 6
                ):
                    fixed.add(p)
                elif v == 5 and (g[r : r + 2, c : c + 2] == 5).all():
                    rails.add(p)
                if v in [8, 14]:
                    pegs.add(p)
                if v == 8:
                    red.add(p)
        loaded = pegs & cars

        # Route the front blue platform to the junction beneath a green peg.
        if blue & cars and not loaded and len(cars - blue) >= 3:
            if len(cars & blue) < 5:
                g = np.asarray((yield 1))
                continue
            s = min(pegs)
            start = min(cars & blue)

            todo = [(start, tuple(sorted(cars - blue)), s, [])]
            seen = set()
            for b, ts, p, seq in todo:
                if (b, ts, p) in seen:
                    continue
                seen.add((b, ts, p))
                if p in ts and any(
                    near(p, k) in blue - cars and near(near(p, k), k) in cells
                    for k in range(1, 5)
                ):
                    break
                if p == s and near(p, 2) == b and near(b, 2) in ts:
                    todo.append((b, ts, near(b, 2), seq + [p[::-1], near(b, 2)[::-1]]))
                for k in (1, 2, 3, 4):
                    mv = {}
                    for z in sorted(
                        ts + (b,),
                        key=lambda z: z[0] * dirs[k - 1][0] + z[1] * dirs[k - 1][1],
                        reverse=True,
                    ):
                        v = near(z, k)
                        mv[z] = v if v in rails and v not in mv.values() else z
                    if any(i != j for i, j in mv.items()):
                        todo.append(
                            (
                                mv[b],
                                tuple(sorted(mv[z] for z in ts)),
                                mv.get(p, p),
                                seq + [k],
                            )
                        )
            else:
                return

            for a in seq:
                g = np.asarray((yield a))
            continue
        if (
            loaded
            and len(cars) == 1
            and len({r for r, c in rails}) == 1
            and len(rails) > 3
            and max(c for r, c in rails) >= 57
            and not red
        ):
            # Scan ahead on the horizontal rail, tracking the viewport via its passenger.
            off = 0
            pos = next(iter(loaded))[1]
            green = set()
            bs = set()
            board = set()
            pins = set()

            def observe(frame):
                r, c = map(int, np.argwhere(frame == 12)[0] + 1)
                return r, c

            def record(frame, off, x, y=y, board=board, green=green, bs=bs, pins=pins):
                for i in range(y, 63, 6):
                    for j in range(x % 6, 63, 6):
                        v = frame[i, j]
                        q = i, j + off
                        if v in (14, 1) or v == 9 and frame[i + 1, j + 1] == 9:
                            board.add(q)
                            if v == 14:
                                green.add(q)
                            if v == 9:
                                bs.add(q)
                        elif v in (7, 15, 0) and 15 in frame[i : i + 2, j : j + 2]:
                            pins.add(q)

            r, c = observe(g)
            for z in range(30):
                record(g, off, c)
                prev = g
                g = np.asarray((yield 4))
                if np.array_equal(g[2:], prev[2:]):
                    break
                r, c = observe(g)
                off += 6
                off += pos - c
                pos = c
            posend = c + off
            green = {q for q in green if q[0] != r} | {(r, c + off)}
            board = {q for q in board if q[0] != r or q[1] >= c + off}

            cells = board
            pegs = green
            blue = bs
            fixed = pins
            rails = set()

        # Blue pegs can leapfrog without consuming each other. Search for
        # a green capture or the next handoff between platforms.
        if blue:
            shuttle = bool(loaded and mobile)
            if shuttle:
                p = next(iter(loaded))
                if p[0] == max(r for r, c in mobile) and p[1] < max(
                    c for r, c in cars - mobile if (r, c) != p
                ):
                    g = np.asarray((yield 4))
                    continue
            todo = [(frozenset(pegs - blue), frozenset(blue), [])]
            seen = set()
            best = None
            for green, bs, seq in todo:
                key = green, bs
                if key in seen:
                    continue
                seen.add(key)
                if len(seen) > 100000:
                    break
                for a in sorted(green | bs):
                    for k in range(1, 5):
                        b = near(a, k)
                        c = near(b, k)
                        if (
                            b in bs | green | fixed
                            and c in cells | rails
                            and c not in green | bs
                        ):
                            new = green if a in bs else green - {a, b} | {c}
                            bn = bs - {a} | {c} if a in bs else bs
                            if c in rails or (loaded and len(new) == 1):
                                if a in green and (
                                    not loaded
                                    or len(new) == 1
                                    and (c in cells or c in cars)
                                    or (
                                        shuttle
                                        and a in loaded
                                        and c[1] == a[1]
                                        and (
                                            (
                                                c in cars - mobile
                                                and c[1] > min(z[1] for z in loaded)
                                            )
                                            or (
                                                c[0] > a[0]
                                                and a[1]
                                                == min(j for r, j in cars - mobile)
                                            )
                                            or c in cars - mobile
                                            and a[0] == max(r for r, j in mobile)
                                        )
                                    )
                                ):
                                    best = seq + [a[::-1], c[::-1]]
                                    break
                            else:
                                todo.append((new, bn, seq + [a[::-1], c[::-1]]))
                    if best:
                        break
                if best:
                    break

            if not best:
                if not loaded:
                    return
                p = next(iter(loaded))
                for k in (last, 2, 4, 1, 3):
                    if (
                        k
                        and near(p, k) in rails
                        and (not last or (k - 1) ^ 1 != last - 1)
                    ):
                        last = k
                        g = np.asarray((yield k))
                        break
                else:
                    return
                continue

            if best[-1][::-1] in cells and rails:
                for a in best:
                    yield a
                return
            if not rails:
                for j in range(0, len(best), 2):
                    a, b = best[j : j + 2]
                    for step in range(16):
                        if min(a[0], b[0]) - off < 2:
                            k = 3
                        elif (
                            max(a[0], b[0]) - off > 61
                            or a[1] == r
                            and c + off != posend
                        ):
                            k = 4
                        else:
                            break
                        g = np.asarray((yield k))
                        r, c = observe(g)
                        off += pos - c + (6 if k == 4 else -6)
                        pos = c
                    for x0, y0 in (a, b):
                        g = np.asarray((yield (x0 - off, y0)))
                return
            for a in best[:-2]:
                g = np.asarray((yield a))
            moves = [(p, []) for p in cars - mobile - loaded]
            seen = set()
            for p, seq in moves:
                if p[::-1] == best[-1]:
                    for a in seq + best[-2:]:
                        g = np.asarray((yield a))
                    break
                for k in range(1, 5):
                    q = near(p, k)
                    if q in rails - seen:
                        seen.add(q)
                        moves.append((q, seq + [k]))
            else:
                return
            last = 0
            continue
        # Search a convoy of moving posts in front-to-back order.
        if red and mobile:
            for goal in sorted(pegs - red, reverse=True):
                for start in sorted(pegs - red - {goal}):
                    opts = [
                        p
                        for p in cars - mobile
                        if any(near(p, k) in rails for k in range(1, 5))
                    ]
                    if not opts:
                        return
                    todo = [
                        (
                            start,
                            max(opts, key=lambda p: p[1]),
                            tuple(sorted(mobile)),
                            [],
                        )
                    ]
                    seen = set()
                    for p, t, ms, seq in todo:
                        key = p, t, ms
                        if key in seen:
                            continue
                        seen.add(key)
                        if len(seen) > 160000:
                            break
                        for k in range(1, 5):
                            q = near(p, k)
                            w = near(q, k)
                            if q == goal and (
                                p[0] * 2 - q[0],
                                p[1] * 2 - q[1],
                            ) in cells | {t}:
                                for a in seq + [
                                    q[::-1],
                                    (p[1] * 2 - q[1], p[0] * 2 - q[0]),
                                ]:
                                    yield a
                                return
                            if q == goal and (w in cells or w == t):
                                for a in seq + [p[::-1], w[::-1]]:
                                    yield a
                                return
                            if (q in fixed or q in ms or q in red) and (
                                w in cells - red - {goal} or w == t
                            ):
                                todo.append((w, t, ms, seq + [p[::-1], w[::-1]]))
                            if p != t and not any(
                                near(near(p, j), j) in rails for j in range(1, 5)
                            ):
                                continue
                            mv = {}
                            for z in sorted(
                                ms + (t,),
                                key=lambda z: (
                                    z[0] * dirs[k - 1][0] + z[1] * dirs[k - 1][1]
                                ),
                                reverse=True,
                            ):
                                v = near(z, k)
                                mv[z] = v if v in rails and v not in mv.values() else z
                            if any(i != j for i, j in mv.items()):
                                todo.append(
                                    (
                                        mv[t] if p == t else p,
                                        mv[t],
                                        tuple(sorted(mv[z] for z in ms)),
                                        seq + [k],
                                    )
                                )

            return
        # Different colors survive a jump. Plan for pairs to advance along
        # the rail and replan when a camera shift exposes more of the map.
        if red:
            green = frozenset(pegs - red)
            todo = [(green, frozenset(red), frozenset(cars), [])]
            seen = set()
            best = None
            for greens, reds, ts, seq in todo:
                key = greens, reds, ts
                if key in seen:
                    continue
                if len(seen) > 5000:
                    break
                seen.add(key)
                allp = reds | greens
                if (
                    (
                        len(greens) == 1
                        and len(green) > 1
                        and (not ts or max(c for r, c in rails) < 56 or len(pegs) > 3)
                        and not (allp & ts)
                    )
                    and max(c for r, c in cells) < 57
                    and not (any(r >= 58 for r, c in rails))
                ):
                    best = ((), seq)
                    break
                pair = max(
                    (
                        min(a[1], b[1])
                        for a in greens
                        for b in reds
                        if abs(a[0] - b[0]) + abs(a[1] - b[1]) == 6
                    ),
                    default=-1,
                )
                score = (len(greens), -pair, len(seq))
                if best is None or score < best[0]:
                    best = score, seq
                for a in sorted(allp):
                    for k in range(1, 5):
                        b = near(a, k)
                        c = near(b, k)
                        if b in allp | fixed and c in cells | ts and c not in allp:
                            if a in reds:
                                nr = reds - {a} | {c}
                                ng = greens
                            else:
                                nr = reds
                                ng = greens - {a, b} | {c}
                            todo.append((ng, nr, ts, seq + [a[::-1], c[::-1]]))
                for k in (4, 1, 2, 3):
                    move = {
                        p: (q if (q := near(p, k)) in rails - ts else p) for p in ts
                    }
                    loc = frozenset(move.values())
                    if loc != ts:
                        todo.append(
                            (
                                frozenset(move.get(p, p) for p in greens),
                                frozenset(move.get(p, p) for p in reds),
                                loc,
                                seq + [k],
                            )
                        )

            if not best[1]:
                return
            orig = g == 10
            for a in best[1]:
                g = np.asarray((yield a))
                if np.count_nonzero((g == 10) != orig) > 210:
                    break
            continue
        if mobile and not loaded:
            queue = [(frozenset(pegs), frozenset(cars), frozenset(mobile), [])]
            seen = set()
            for state, ts, ms, seq in queue:
                if len(seen) > 80000:
                    return
                key = state, ts, ms
                if key in seen:
                    continue
                seen.add(key)
                if len(state) == 1 and (state & ts or cars == mobile) and seq:
                    break
                for a in sorted(state):
                    for k in range(1, 5):
                        b = near(a, k)
                        c = near(b, k)
                        if (
                            b in state | fixed | ms
                            and c in cells | ts
                            and c not in state | ms
                        ):
                            queue.append(
                                (state - {a, b} | {c}, ts, ms, seq + [a[::-1], c[::-1]])
                            )
                if state & ts:
                    continue
                for k in range(1, 5):
                    move = {
                        p: (q if (q := near(p, k)) in rails - ts else p) for p in ts
                    }
                    loc = frozenset(move.values())
                    if loc != ts:
                        queue.append(
                            (state, loc, frozenset(move[p] for p in ms), seq + [k])
                        )
            else:
                return

            for a in seq:
                g = np.asarray((yield a))
            last = 0
            continue

        # On a plain board, separate rail alignment from jump search.
        def railpath(p, rails=rails):
            moves = [(p, [])]
            seen = {p}
            for v, seq in moves:
                yield v, seq
                for k in range(1, 5):
                    w = near(v, k)
                    if w in rails - seen:
                        seen.add(w)
                        moves.append((w, seq + [k]))

        reach = {}
        for p in sorted(cars):
            for v, seq in railpath(p):
                if v not in reach or len(seq) < len(reach[v]):
                    reach[v] = seq
        same = {q for p in loaded for q, s in railpath(p)}
        moves = [
            (a, b, c)
            for a in sorted(cells | loaded)
            for k in range(1, 5)
            if (b := near(a, k)) in cells | fixed
            and ((c := near(b, k)) in cells or c in reach)
        ]
        queue = [(frozenset(pegs), [])]
        seen = set()
        best = None
        for state, seq in queue:
            if len(seen) > 50000:
                break
            for a, b, c in moves:
                if (
                    (not seq and c in same)
                    or (
                        loaded
                        and a in loaded
                        and c in reach
                        and not last
                        and b in fixed
                    )
                    or a not in state
                    or b not in state | fixed
                    or c in state
                    or (not seq and loaded and a not in loaded)
                ):
                    continue
                new = state - {a, b} | {c}
                path = seq + [a[::-1], c[::-1]]
                if c in reach or len(new) == 1:
                    route = reach.get(c, [])
                    key = (len(new), len(path) + len(route))
                    if best is None or best[0] > key:
                        best = key, path[:-2] + route + path[-2:]
                elif new not in seen:
                    seen.add(new)
                    queue.append((new, path))
        if best:
            for a in best[1]:
                g = np.asarray((yield a))
            last = 0
        elif loaded:
            p = next(iter(loaded))
            if mobile and len(pegs) == 1:
                paths = [(p, ())]
                done = {p}
                for v, seq in paths:
                    if (v[1] > 57 or v[0] > 57) and seq:
                        k = seq[0]
                        if near(p, k) in mobile:
                            k = next(
                                (
                                    u
                                    for u in (3, 4, 2, 1)
                                    if near(near(p, k), u) in rails - cars
                                    and near(p, u) not in rails
                                ),
                                k,
                            )
                        last = k
                        g = np.asarray((yield k))
                        break
                    for j in (4, 2, 1, 3):
                        w = near(v, j)
                        if w in rails - done:
                            done.add(w)
                            paths.append((w, seq + (j,)))
                else:
                    return
                continue
            for k in (last, 1, 2, 3, 4):
                if k and near(p, k) in rails and (not last or (k - 1) ^ 1 != last - 1):
                    last = k
                    g = np.asarray((yield k))
                    break
            else:
                return
        else:
            return
