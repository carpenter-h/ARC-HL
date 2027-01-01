"""Pure array operations. Grid colors are symbols, masks are Boolean arrays."""

from collections import Counter, defaultdict
from itertools import product

import numpy as np


def orient(grid, k):
    """The eight isometries of a square, also defined for rectangular grids."""
    return np.rot90(grid.T if k >= 4 else grid, k % 4)


def window(grid, rows, cols):
    outer = np.ndim(rows) == np.ndim(cols) == 1
    return grid[np.ix_(rows, cols) if outer else (rows, cols)]


def crop(grid, mask, margin=0):
    if not (points := np.argwhere(mask)).size:
        return grid[:0, :0]
    y, x = np.maximum(points.min(axis=0) - margin, 0)
    bottom, right = np.maximum(points.max(axis=0) + margin + 1, 0)
    return grid[y:bottom, x:right]


def resample(grid, height, width, dy=1, dx=1):
    """Sample a periodic grid with independent integer magnifications."""
    axes = zip(grid.shape, (height, width), (dy, dx))
    return grid[np.ix_(*(np.arange(n * k) // step % n for n, k, step in axes))]


def join(left, right, axis):
    return np.concatenate((left, right), axis)


def cmp(a, b, relation="eq"):
    return {"eq": np.equal, "ne": np.not_equal, "lt": np.less}[relation](a, b)


def choose(mask, yes, no):
    return np.where(mask, yes, no)


def lookup(grid, table, keys=None):
    return np.asarray(table)[keys.index(grid) if keys else np.asarray(grid, int)]


def rank(grid, index, mask=None, rows=None, cols=None, parts=None, stat=0):
    """Frequency rank in each bin, breaking ties by encounter order."""
    values = grid if mask is None else np.where(mask, grid, -1)

    def symbol(block, fallback=-1):
        colors = Counter(block[block >= 0]).most_common()
        if np.ndim(index):
            return np.asarray(colors)[index, stat]
        return colors[index][stat] if -len(colors) <= index < len(colors) else fallback

    if parts is not None:
        out = grid.copy()
        for p in parts:
            out[p] = symbol(values[p], grid[p])
        return out
    if rows is None:
        return symbol(values) if np.ndim(index) else np.full_like(grid, symbol(values))

    def bins(axis, spec):
        if isinstance(spec, list):
            return [part[axis] for part in spec]
        return np.array_split(np.arange(grid.shape[axis]), spec)

    ys, xs = bins(0, rows), bins(1, cols)
    return np.array([[symbol(values[np.ix_(y, x)]) for x in xs] for y in ys])


def groups(grid, connectivity, within=None):
    """Partition pixels by adjacency and label. Zero means global."""
    if within is not None:
        grid = grid + (grid.max() + 1) * within
    if not connectivity:
        return [np.nonzero(grid == c) for c in dict.fromkeys(grid.flat)]
    steps = product((-1, 0, 1), repeat=2)
    offsets = [(i, j) for i, j in steps if 0 < abs(i) + abs(j) <= connectivity // 4]
    unseen, parts = dict(reversed(list(np.ndenumerate(grid)))), []
    while unseen:
        start, label = unseen.popitem()
        queue = [start]
        for i, j in queue:
            for dy, dx in offsets:
                if unseen.get(pos := (i + dy, j + dx)) == label:
                    del unseen[pos]
                    queue.append(pos)
        parts.append(tuple(np.asarray(queue).T))
    return parts


def measure(parts, grid):
    """Map geometry over a partition, broadcasting each attribute to its pixels."""
    h, w = grid.shape
    out = defaultdict(lambda: np.zeros((h, w), int))
    keys = [frozenset(zip(i - i.min(), j - j.min())) for i, j in parts]
    frequencies, remaining = Counter(keys), Counter(keys)
    for key, (rows, cols) in zip(keys, parts):
        top, left = rows.min(), cols.min()
        height, width = np.ptp(rows) + 1, np.ptp(cols) + 1
        mirrored = {(i, width - 1 - j) for i, j in key}
        out["bilateral"][rows, cols] = key == mirrored
        out["horizontal"][rows, cols] = key == {(height - 1 - i, j) for i, j in key}
        out["diagonal"][rows, cols] = key == {(j, i) for i, j in key}
        out["symmetric"][rows, cols] = key == {(height - 1 - i, j) for i, j in mirrored}
        out["representative"][rows, cols] = remaining.pop(key, 0)
        out["id"][rows, cols] = keys.index(key)
        out["area"][rows, cols] = len(rows)
        out["offset"][rows, cols] = (rows - top) * grid.shape[1] + cols - left
        out["multiplicity"][rows, cols] = frequencies[key]
        out["box"][rows, cols] = height * width
        out["edge"][rows, cols] = 0 in (top, left, h - top - height, w - left - width)
        out["density"][rows, cols] = len(rows) / (height * width) * 1000
        out["occupancy"][rows, cols] = 1000 * len(rows) / max(height, width) ** 2
        out["radius"][rows, cols] = abs(rows - rows.mean()) + abs(cols - cols.mean())
        out["top"][rows, cols] = top
    return dict(out)


def extreme(values, mask, largest):
    """Retain all ties among eligible cells."""
    select = np.max if largest else np.min
    return mask & (values == select(values[mask])) if mask.any() else mask


def shift(grid, dy, dx, fill, relative=None):
    """Displace cells by fixed, support-relative or per-cell offsets."""
    i, j = np.nonzero(grid != fill)
    if isinstance(relative, tuple):
        dy, dx = dy * (relative[0][i, j] - i), dx * (relative[1][i, j] - j)
    elif relative is not None and i.size:
        span = np.ptp(p := np.array([i, j]), axis=1) + 1
        if np.ndim(relative):
            q = np.array(relative.nonzero()) if relative.any() else p
            span = np.clip(0, q.min(1) - p.max(1) - 1, q.max(1) - p.min(1) + 1)
        dy, dx = span * (dy, dx)
    y, x = i + dy, j + dx
    inside = (0 <= y) & (y < grid.shape[0]) & (0 <= x) & (x < grid.shape[1])
    out = np.full_like(grid, fill)
    out[y[inside], x[inside]] = grid[i[inside], j[inside]]
    return out


def sight(grid, dy, dx, background):
    """First non-background value strictly along a ray from each cell."""
    background = np.asarray(background).flat[0].item()
    labels, (h, w) = grid.tolist(), grid.shape
    rows, cols = (range(n)[:: -1 if d > 0 else 1] for n, d in zip(grid.shape, (dy, dx)))
    out = [[background] * w for _ in range(h)]
    for i, j in product(rows, cols):
        y, x = i + dy, j + dx
        if 0 <= y < h and 0 <= x < w:
            out[i][j] = out[y][x] if labels[y][x] == background else labels[y][x]
    return np.asarray(out, dtype=grid.dtype)


def neighbors(mask, offsets, gates=True):
    """Count occupied offsets, optionally restricted by per-direction masks."""
    ys, xs = np.indices(mask.shape)[:, None] + np.asarray(offsets).T[..., None, None]
    h, w = mask.shape
    valid = (ys >= 0) & (ys < h) & (xs >= 0) & (xs < w)
    return (valid & mask[ys % h, xs % w] & gates).sum(axis=0)


def select(parts, mask):
    """Retain groups intersecting the given support."""
    return [indices for indices in parts if mask[indices].any()]


def count(mask, axis):
    if isinstance(mask, list):
        return np.array([[len(mask)]])
    if not isinstance(axis, list):
        return np.count_nonzero(mask, axis=axis, keepdims=True)
    out = np.zeros_like(mask, dtype=int)
    for indices in axis:
        out[indices] = np.count_nonzero(mask[indices])
    return out


def consensus(grid, labels, missing):
    """Propagate observed symbols within equivalence classes without conflicts."""
    known = grid != missing
    lo, hi = np.full((2, labels.max() + 1), [[10], [-1]])
    np.minimum.at(lo, labels[known], grid[known])
    np.maximum.at(hi, labels[known], grid[known])
    return np.where((lo == hi)[labels], lo[labels], grid)


def residue(shape, h, w, anchor=None, folds=(), shear=0, origin=None):
    """Fold coordinates along axes, the diagonal (2) or by quarter turns (3)."""
    coords = np.indices(shape)
    if origin is not None:
        coords -= np.stack(origin[:2])
    for axis in folds:
        if axis == 3 and (valid := anchor >= 0).any():
            z = coords[1] + 1j * coords[0]
            c, p = anchor[valid], z[valid]
            i, j = np.nonzero(c[:, None] == c)
            shift = Counter(p[i] - 1j * p[j]).most_common(1)[0][0]
            z = 2 * z - (1 + 1j) * shift
            first = np.minimum.reduce((z, 1j * z, -z, -1j * z))
            coords = np.array([first.imag, first.real], int)
        elif axis == 2:
            coords.sort(axis=0)
        elif axis < 2 and (lines := anchor.swapaxes(0, axis)).any():
            mids = lines.argmax(0) + len(lines) - 1 - lines[::-1].argmax(0)
            center = Counter(mids[lines.any(0)]).most_common(1)[0][0]
            coords[axis] = np.abs(2 * coords[axis] - center)
    return (coords[0] + shear * coords[1]) % h * w + coords[1] % w


def cover(parts, shape):
    """Union of the bounding boxes of a collection."""
    out = np.zeros(shape, dtype=bool)
    for i, j in parts:
        out[i.min() : i.max() + 1, j.min() : j.max() + 1] = True
    return out


def nearest(mask, diagonal, unique=False, period=None, weights=(1, 1)):
    """Nearest site and modular distance. In unique mode ties stay in place."""
    (rows, cols), (y, x) = np.nonzero(mask), np.indices(mask.shape)
    if not rows.size:
        return y, x, np.full(mask.shape, -1)
    dy, dx = np.abs(y[..., None] - rows), np.abs(x[..., None] - cols)
    distance = np.maximum(dy, dx) if diagonal else dy * weights[0] + dx * weights[1]
    chosen = distance.argmin(axis=-1)
    i, j, dist = rows[chosen], cols[chosen], distance[y, x, chosen]
    if unique:
        tie = (distance == dist[..., None]).sum(axis=-1) > 1
        i, j = np.where(tie, y, i), np.where(tie, x, j)
    return i, j, dist if period is None else dist % period


def ordinal(values, mask, descending, axis=None, base=1):
    """Stable ordering and dense ranks, with ineligible entries placed last."""
    scores = np.where(mask, values * (-1.0 if descending else 1.0), np.inf)
    order = np.argsort(scores, axis=axis, stable=True)
    sorted_values = np.take_along_axis(scores, order, axis=axis)
    starts = sorted_values != np.roll(sorted_values, 1, axis)
    starts.swapaxes(0, axis or 0)[0] = True
    ranks = np.empty_like(order)
    np.put_along_axis(ranks, order, starts.cumsum(axis) + (base - 1), axis=axis)
    return np.where(mask, ranks.reshape(values.shape), 0), order


def render(shape, colors, masks, background):
    """Paint ordered masks or coordinate pairs with constant or per-pixel colors."""
    board = np.full(shape, background, dtype=int)
    for c, m in zip(colors, masks, strict=True):
        m = m if isinstance(m, tuple) else np.asarray(m, bool)
        board[m] = c[m] if np.ndim(c) == 2 else c
    return board


def correspond(grid, parts, label, turns, limit=1):
    """Project a missing label at matching offsets, preferring larger matches."""
    pad = max(grid.shape) * limit
    canvas = np.pad(grid, pad, constant_values=-1)
    hits = np.zeros_like(canvas, bool)
    parts = sorted(parts, key=lambda p: -(grid[p] != label).sum())
    for s, pos in product(range(min(limit, *grid.shape), 0, -1), parts):
        fixed = grid[pos] != label
        if not fixed.any() or fixed.all() or fixed.sum() * s * s > grid.size:
            continue
        offsets = np.stack([a - a[fixed][0] for a in pos])
        known, block = fixed.repeat(s * s), np.indices((s, s)).reshape(2, 1, -1)
        i, j = (s * offsets[:, :, None] + block).reshape(2, -1)
        colors = grid[pos][fixed].repeat(s * s)
        y, x = np.argwhere(canvas[pad:-pad, pad:-pad] == colors[0]).T + pad
        for _ in range(turns):
            rows, cols = y + i[known, None], x + j[known, None]
            valid = (canvas[rows, cols] == colors[:, None]).all(axis=0)
            hits[y[valid] + i[~known, None], x[valid] + j[~known, None]] = True
            canvas[rows[:, valid], cols[:, valid]] = -1
            i, j = j, -i
    return hits[pad:-pad, pad:-pad]
