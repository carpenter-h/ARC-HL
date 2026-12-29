import numpy as np


def program(g):
    from collections import deque

    # A column of horizontal and vertical strokes encodes one instruction.
    if 2 not in g:
        y, x = np.where(g == 1)
        for r, c in zip(y, x):
            if g[r, c - 1] != 1 and g[r - 1, c] != 1:
                yield int(c), int(r)
        yield 36, 55
        return
    stroke = [33, 35, 39, 41, 45, 47]
    buttons = [
        int(x)
        for x in np.where(g[33] == 1)[0]
        if g[33, x - 1] == 1 and g[33, x + 1] == 1 and x > 31
    ]
    n = len(buttons)
    launch = tuple(map(int, np.argwhere(g[54:] == 9)[-1][::-1]))
    launch = launch[0], launch[1] + 54
    board = g[4:32, 33:61]
    cells = board.reshape(7, 4, 7, 4).transpose(0, 2, 1, 3)
    count = ((cells == 11) | (cells == 15)).sum(axis=(2, 3))
    active = np.argwhere(count > 11)
    y, x = map(int, active.min(0))
    size = int(active[:, 0].max() - y + 1)
    stops = set(map(tuple, np.argwhere((cells == 11).sum(axis=(2, 3)) == 8)))
    walls = set(map(tuple, np.argwhere((cells == 6).any(axis=(2, 3)))))
    lasers = set(np.where((board == 14).any(1))[0] // 4)
    mask = (board == 11) | (board == 15)
    for r, c in [*active, *stops]:
        mask[4 * r : 4 * r + 4, 4 * c : 4 * c + 4] = False
    target = np.argwhere(mask)
    r, c = target.min(0) + 2
    end = r // 4, c // 4
    goal = (end, (np.ptp(target[:, 0]) + 1) // 4, 15 in board)

    codes = {
        "D": [33, 35],
        "L": [33],
        "R": [35],
        "U": [33, 47],
        "S": [33, 41],
        "B": [41],
        "T": [33, 39],
        "P": stroke,
    }
    if not stops:
        codes["L"] = [35, 47]
    # Commands operate on the top-left cell of the movable block.
    queue = deque([((y, x), size, False, "")])
    seen = set()
    while queue:
        (r, c), s, paint, path = queue.popleft()
        if ((r, c), s, paint) == goal:
            break
        # Only checkerboard checkpoints preserve progress between launches.
        if path and len(path) % n == 0 and (r, c) not in stops:
            continue
        for a, (dr, dc) in zip(
            "UDLRBSP.",
            [(-1, 0), (1, 0), (0, -1), (0, 1), (0, 0), (0, 0), (0, 0), (0, 0)],
        ):
            p, q = r + dr, c + dc
            t = s + (a == "B") - (a == "S")
            ink = paint or a == "P"
            if a in "BSP" and (stops or goal[1] == size == 1):
                continue
            if t < 1 or t > 2 or min(p, q) < 0 or max(p, q) + t > 7:
                continue
            if any((i, j) in walls for i in range(p, p + t) for j in range(q, q + t)):
                continue
            if p in lasers and len(path) % n >= 2:
                continue
            state = (p, q, t, ink, (len(path) + 1) % n)
            if state not in seen:
                seen.add(state)
                queue.append(((p, q), t, ink, path + a))
    else:
        return
    # The purple target also requires a quarter turn to align the notch.
    if goal[2]:
        path += "T"
    for offset in range(0, len(path), n):
        for x, a in zip(buttons, path[offset : offset + n].ljust(n)):
            for y in stroke:
                if (g[y, x] == 5) != (y in codes.get(a, [])):
                    g = yield x, y
        g = yield launch
