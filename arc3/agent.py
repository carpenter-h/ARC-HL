"""Observation-only ARC-AGI-3 policies. Actions are numbers or (x, y) clicks."""

import numpy as np

from .arms import arms
from .beads import beads
from .beam import beam
from .bridges import bridges
from .cargo import cargo
from .connect import connect
from .echoes import echoes
from .expand import expand
from .floatup import floatup
from .fluid import fluid
from .gather import gather
from .join import join
from .mirror import mirror
from .paint import paint
from .pegs import pegs
from .pivot import pivot
from .program import program
from .rings import rings
from .shift import shift
from .spells import spells
from .symbols import symbols
from .toss import toss
from .wires import wires


def blocks(g):
    # A miniature stencil at the center of each panel labels its neighbors.
    for y, x in (
        np.argwhere((g[2:-2, 2:-2] > 5) & (g[:-4, 2:-2] <= 3) & (g[4:, 2:-2] <= 3)) + 2
    ):
        if (
            g[y, x] != g[y - 1, x]
            and g[y, x] != g[y, x - 1]
            and np.all(g[y : y + 2, x : x + 2] == g[y, x])
        ):
            for i in (-1, 0, 1):
                for j in (-1, 0, 1):
                    if i or j:
                        r, c = y + 8 * i, x + 8 * j
                        if (
                            0 <= r < 64
                            and 0 <= c < 64
                            and g[r, c] > 5
                            and g[y + 2 * i, x + 2 * j] != 3
                            and ((g[y + 2 * i, x + 2 * j] == 0) != (g[r, c] == g[y, x]))
                        ):
                            return int(c), int(r)


def maze(g):
    """Search over the player, surviving guards, patrol directions and chase trail."""
    player = np.argwhere(g == 9)
    if len(player) != 8 or 14 not in g:
        return
    start = tuple(player.min(0) + 1)
    guards = []
    chase = ()
    # The off-center eye indicates facing. Orange guards patrol, maroon ones pursue.
    for r, c in np.argwhere(g == 15):
        patch = g[r - 1 : r + 2, c - 1 : c + 2]
        cells = np.argwhere((patch == 8) | (patch == 12) | (patch == 13))
        if len(cells) >= 5:
            dy, dx = np.sign(len(cells) - cells.sum(0))
            if 13 in patch:
                chase = ((int(r - dy), int(c - dx)), (int(r + 5 * dy), int(c + 5 * dx)))
                continue
            guards.append((int(r - dy), int(c - dx), int(dy), int(dx), 12 in patch))

    def connected(y, x, dy, dx):
        r, c = y + 3 * dy, x + 3 * dx
        return 0 <= r < 63 and 0 <= c < 64 and g[r, c] == 2

    queue = [(start, [], tuple(guards), chase)]
    seen = set()
    for (y, x), path, alive, trail in queue:
        if len(seen) > 50000:
            break
        for i, (a, b) in enumerate(((-1, 0), (1, 0), (0, -1), (0, 1)), 1):
            if not connected(y, x, a, b):
                continue
            q = y + 6 * a, x + 6 * b
            if not (0 <= q[0] < 63 and 0 <= q[1] < 64):
                continue
            # After activation a pursuer follows our last two steps.
            follow = trail
            if trail:
                if q in trail:
                    continue
                if trail != chase or q == (
                    2 * trail[1][0] - trail[0][0],
                    2 * trail[1][1] - trail[0][1],
                ):
                    follow = trail + (q,) if trail == chase else trail[1:] + (q,)
            rest = []
            for r, c, dy, dx, moves in alive:
                if (r, c) == q:
                    continue
                if (r + 6 * dy, c + 6 * dx) == q and connected(r, c, dy, dx):
                    break
                if moves:
                    r += 6 * dy
                    c += 6 * dx
                    if not connected(r, c, dy, dx):
                        dy, dx = -dy, -dx
                rest.append((r, c, dy, dx, moves))
            else:
                if g[q] == 14:
                    return path + [i]
                state = q, tuple(rest), follow
                if state not in seen and g[q] in (0, 8, 9, 12, 13):
                    queue.append((q, path + [i], tuple(rest), follow))
                    seen.add(state)


def play(frame, actions):
    """Start a fresh generator per level. Send the last visible frame after each action."""
    g = np.asarray(frame)
    keys = set(actions)
    if keys == {1, 2, 3, 4, 6, 7} and (g[-1] == 4).all() and 6 in g:
        yield from beads(g)
        return
    if keys == {3, 4, 6, 7}:
        yield from floatup(g)
        return
    if keys == {1, 2, 3, 4, 6} and (g[-1] == 0).all() and 14 in g:
        yield from bridges(g)
        return
    if keys == set(range(1, 7)) and (g[0, 16:48] == 4).all() and 8 in g:
        yield from connect(g)
        return
    if keys == {6, 7} and 9 in g and (g[-1] == 0).all():
        yield from gather(g)
        return
    if keys == set(range(1, 7)) and (g == 12).sum() > 1800 and 6 in g and 11 in g:
        yield from beam(g)
        return
    if keys == {1, 2, 3, 4, 5} and (g[-1] == 7).all():
        yield from cargo(g)
        return
    if keys == {1, 2, 3, 4, 6} and (g[:, -1] == 14).all():
        yield from spells(g)
        return
    if keys == {1, 2, 3, 4, 6, 7} and (g[0] == 0).all() and 14 in g and 10 in g:
        yield from pegs(g)
        return
    if keys == set(range(1, 7)) and (g[-1] == 4).all() and 15 in g:
        yield from paint(g)
        return
    if keys == set(range(1, 7)) and (g[0] == 5).all() and 10 in g:
        yield from join(g)
        return
    if keys == {1, 2, 3, 4, 5} and (g[-1] == 9).sum() >= 63:
        yield from echoes(g)
        return
    if keys == {1, 2, 3, 4, 6} and (g[-1] == 4).all() and 14 in g:
        yield from toss(g)
        return
    if keys == set(range(1, 8)) and 10 in g and 11 in g:
        yield from mirror(g)
        return
    if keys == {6} and (g[-1] == 3).all() and 13 in g and 2 in g:
        yield from arms(g)
        return
    if keys == {1, 2, 3, 4} and (g[61] == 11).sum() == 42 and 12 in g:
        yield from shift(g)
        return
    if keys == {6} and (g[:, 0] == 0).all() and 3 in g and 1 in g:
        yield from pivot(g)
    elif keys == {5, 6, 7}:
        yield from expand(g)
    elif keys == {6} and (g[1] == 9).sum() > 50 and 9 in g[50:]:
        yield from program(g)
    elif keys == {6} and (g[:, 0] == 14).sum() > 50:
        yield from rings(g)
    elif keys == {6} and (g[0] == 7).all() and 9 in g:
        for action in fluid(g) or []:
            yield action
    elif keys == {6}:
        while (click := blocks(g)) is not None:
            g = np.asarray((yield click))
    elif keys == {1, 2, 3, 4, 5} and np.count_nonzero(g == 0) == 1 and 15 in g[-1]:
        yield from wires(g)
    elif keys == {1, 2, 3, 4}:
        if 3 in g[48] and 1 in g[-1] and 0 in g:
            yield from symbols(g)
            return
        for action in maze(g) or []:
            yield action
