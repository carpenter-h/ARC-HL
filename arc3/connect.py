import numpy as np

from arc_heuristic.objects import _components


def connect(g):
    z = 3
    off = 3
    W = 20
    h = g[off::z, off::z][:W, :W]
    bg = h[0, 0]
    hidden = 4 in h and bg != 4
    # Select silhouettes to uncover their pins. A white tip grows on action 5.
    fixed = set()
    if hidden:
        if 0 in h:
            fixed.update(set(np.unique(h)) - {bg, 0, 4, 8})
        for _ in range(W):
            if 0 not in h:
                break
            g = np.asarray((yield 5))
            h = g[off::z, off::z][:W, :W]
        h = h.copy()
        for cells in _components(h == 4, False):
            r, c = cells[0]
            g = np.asarray((yield (off + z * c, off + z * r)))
            f = g[off::z, off::z][:W, :W]
            if 0 in f:
                fixed.update(set(np.unique(f)) - {bg, 0, 4, 8})
                for t in range(10):
                    g = np.asarray((yield 5))
                    f = g[off::z, off::z][:W, :W]
                    if 0 not in f:
                        break
            selected = (f != bg) & (f != 4)
            for y, x in cells:
                h[y, x] = bg
            h[selected] = f[selected]
    groups = []
    for cells in _components(np.where(h != bg, 1, 0), False):
        y, x = map(min, zip(*cells))
        pin = {(r - y, c - x) for r, c in cells if h[r, c] == 8}
        body = {(r - y, c - x) for r, c in cells if h[r, c] != 8}
        if not body:
            continue
        color = h[min((r + y, c + x) for r, c in body)]
        rotations = []
        for k in range(1 if color in fixed else 4):
            H = max(r for r, c in pin | body) + 1
            rotations.append((body, pin))
            body, pin = [{(c, H - r - 1) for r, c in s} for s in (body, pin)]
        groups.append((color, y, x, rotations))
    groups.sort(key=lambda p: int(p[0]))

    # Attach an unused piece to the first unpaired pin without overlapping bodies.
    def solve(plan, occupied, openpins, remain):
        nonlocal best
        if not openpins:
            if remain:
                return
            # Translate the whole assembly to minimize total Manhattan travel.
            offsets = []
            for d in range(2):
                lo = -min(p[d] for p in occupied)
                hi = W - 1 - max(p[d] for p in occupied)
                if lo > hi:
                    return
                offsets.append(
                    max(
                        lo,
                        min(
                            hi,
                            sorted(groups[j][d + 1] - p[d] for j, p in plan.items())[
                                len(plan) // 2
                            ],
                        ),
                    )
                )
            moves = {}
            for j, (a, b, k) in plan.items():
                _, y, x, _ = groups[j]
                dy = a + offsets[0] - y
                dx = b + offsets[1] - x
                moves[j] = (
                    [5] * k
                    + [1 if dy < 0 else 2] * abs(dy)
                    + [3 if dx < 0 else 4] * abs(dx)
                )
            cost = sum(len(m) + int(j != 0 and bool(m)) for j, m in moves.items())
            if not best or cost < best[0]:
                best = (
                    cost,
                    moves,
                    {
                        j: {
                            (i + a + offsets[0], l + b + offsets[1])
                            for i, l in set.union(*groups[j][3][k])
                        }
                        for j, (a, b, k) in plan.items()
                    },
                )
            return
        r, c = min(openpins)
        for j in remain:
            for k, (body, pin) in enumerate(groups[j][3]):
                for y, x in pin:
                    a, b = r - y, c - x
                    pts = {(i + a, l + b) for i, l in pin}
                    if (pts & occupied) - openpins:
                        continue
                    cells = {(i + a, l + b) for i, l in body}
                    if cells & occupied:
                        continue
                    solve(
                        {**plan, j: (a, b, k)},
                        occupied | pts | cells,
                        openpins ^ pts,
                        remain - {j},
                    )

    best = None
    for k, (body, pin) in enumerate(groups[0][3]):
        solve({0: (0, 0, k)}, body | pin, pin, set(range(1, len(groups))))
    if not best:
        return
    used = set()
    for j, (_, y, x, rot) in enumerate(groups):
        if best[1][j]:
            if j or hidden:
                r, c = min((r, c) for r, c in rot[0][0] if (y + r, x + c) not in used)
                yield (off + z * (x + c), off + z * (y + r))
            for a in best[1][j]:
                g = yield a
            used |= best[2][j]
