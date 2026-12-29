"""Fill a sequence of colored tiles with literals and calls to other rows."""


def expand(g):
    # Hollow tiles are calls, represented as negative colors. The red row runs first.
    target = [
        v for y0 in [1, 8] for i, v in enumerate(g[y0]) if v > 5 and g[y0, i - 1] == 5
    ]
    pool = {
        (x, y): int(g[y, x]) * (-1 if g[y + 1, x + 1] == 4 else 1)
        for y in range(54, 62)
        for x in range(1, 63)
        if g[y, x] > 5 and g[y - 1, x] == g[y, x - 1] == 4
    }
    rows = {}
    for y in range(12, 49):
        for x in range(1, 58):
            v = g[y, x]
            if (
                v > 5
                and (g[y - 4 : y + 6, x] == v).all()
                and g[y - 4, x + 1] == v
                and g[y + 5, x + 1] == v
                and g[y, x + 1] == 4
            ):
                row = []
                for c in range(x + 4, 63, 6):
                    if g[y, c] == 2 or g[y - 1, c] > 5:
                        row.append(
                            (c, y)
                            if g[y, c] == 2
                            else -int(g[y - 1, c])
                            if g[y, c] == 4
                            else int(g[y, c])
                        )
                    else:
                        break
                rows[v] = row

    # Execute only as far as the displayed output, so mutually recursive
    # programs can terminate. Reuse a slot's assignment on subsequent calls.
    def solve(todo, assigned, idx, depth=0):
        if idx == len(target):
            if len(assigned) == len(pool):
                return assigned
            return
        if not todo or depth > 2 * len(target):
            return
        cell, *rest = todo
        if cell in assigned:
            cell = pool[assigned[cell]]
        for pos, val in pool.items() if isinstance(cell, tuple) else [(None, cell)]:
            if pos in assigned.values():
                continue
            new = assigned | {cell: pos} if pos else assigned
            if val < 0 and -val in rows:
                result = solve(rows[-val] + rest, new, idx, depth + 1)
            elif val == target[idx]:
                result = solve(rest, new, idx + 1, depth + 1)
            else:
                continue
            if result:
                return result

    solution = solve(rows.get(8, []), {}, 0)
    if solution:
        for dest, src in solution.items():
            yield src
            yield dest
        yield 5
