"""Decode tables of rotated glyphs and learn the selector cycle from observations."""

import numpy as np


def glyphs(g):
    """Represent every symbol by its canonical orientation across the eight symmetries."""

    def key(y, x):
        m = g[y + 1 : y + 6, x + 1 : x + 6] == 5
        return min(np.rot90(f, i).tobytes() for f in (m, m.T) for i in range(4))

    bands = []
    for y in range(58):
        band = []
        for x in range(58):
            k = g[y, x]
            if (
                k <= 5
                or x
                and g[y, x - 1] == k
                or not (g[y : y + 7, x] == k).all()
                or y
                and g[y - 1, x] == k
            ):
                continue
            end = x
            while end < 64 and g[y, end] == k:
                end += 1
            if (end - x) % 7 == 0:
                band.append((int(k), [key(y, j) for j in range(x, end, 7)]))
        if band:
            bands.append(band)
    return bands


def symbols(g):
    # Determine whether to apply the displayed rules or reconstruct missing rules.
    rows = glyphs(g)
    if len(rows) < 3:
        return
    rules = [(a, b) for row in rows[:-2] for a, b in zip(row[::2], row[1::2])]
    src = rows[-2][0]
    end, dst = rows[-1][0]

    def outputs(color, seq):
        if not seq:
            yield []
        for (k, a), (_, b) in rules:
            if k == color and seq[: len(a)] == a:
                for rest in outputs(color, seq[len(a) :]):
                    yield b + rest

    queue = [src]
    target = None
    for color, seq in queue:
        if color == end and len(seq) == len(dst):
            target = seq
            break
        if len(queue) > 30:
            break
        for result in outputs(color, seq):
            queue.append((next(b[0] for a, b in rules if a[0] == color), result))
    if not target:
        import itertools

        slots = [seq[0] for row in rows[:-2] for _, seq in row]

        def solutions():
            for order in itertools.permutations(range(len(rules))):
                u = v = 0
                result = [None] * len(slots)
                for i in order:
                    for j, (c, pattern) in enumerate(rules[i]):
                        seq = src[1] if j == 0 else dst
                        start = u if j == 0 else v
                        bits = seq[start : start + len(pattern)]
                        if len(set(bits)) != 1:
                            break
                        result[2 * i + j] = bits[0]
                        if j:
                            v += len(pattern)
                        else:
                            u += len(pattern)
                if None not in result and u == len(src[1]) and v == len(dst):
                    yield result

        if (
            len({a[0] for a, b in rules}) > 1
            and len(rows) == 5
            and len(dst) == 6
            and len(src[1]) == 3
        ):
            # Pair opposite doublets with reversed outputs, and a repeated pair with identical outputs.
            a, b = rows[0][1][1]
            d = rows[-3][1][1][0]
            pairs = [(a, b), (b, a), (d, d)]

            def choices():
                for order in itertools.permutations(range(3)):
                    links = {}
                    for (u, v), j in zip(pairs, order):
                        links.update(zip((u, v), dst[2 * j : 2 * j + 2]))
                    if [
                        links[k]
                        for i in sorted(range(3), key=lambda j: order[j])
                        for k in pairs[i]
                    ] != dst:
                        continue
                    for perm in itertools.permutations(links):
                        yield [
                            item
                            for i, (j, k) in enumerate(zip(order, perm))
                            for item in (src[1][j], pairs[i][0], k, links[k])
                        ]

            target = min(choices(), key=lambda z: sum(x != y for x, y in zip(z, slots)))
        elif len(rules) <= 6:
            target = min(
                solutions(),
                key=lambda z: sum(x != y for x, y in zip(z, slots)),
                default=None,
            )
        if not target:
            return
        dst = slots
        edit = True
    else:
        edit = False
    # Learn forward and backward transitions to avoid extra key presses.
    nxt = {1: {}, 2: {}}
    for i, t in enumerate(target):
        if i:
            g = yield 4
        p = dst[i]
        while p != t:

            def dist(a, p=p, t=t):
                x = p
                for j in range(8):
                    if x == t:
                        return j
                    if x not in nxt[a]:
                        return j + 8
                    x = nxt[a][x]
                return 32

            a = min([1, 2], key=dist)
            g = yield a
            x = (
                [seq[0] for row in glyphs(g)[:-2] for _, seq in row]
                if edit
                else glyphs(g)[-1][0][1]
            )[i]
            nxt[a][p] = x
            nxt[3 - a][x] = p
            p = x
