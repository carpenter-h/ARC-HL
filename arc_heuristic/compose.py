"""Search short programs using demonstrations alone. Only the last step may fit."""

import re
from collections import defaultdict

import numpy as np

from . import fit_color, fit_draw, fit_geometry, fit_objects, fit_panels
from .solver import RULES


_FIXED = {k: v for k, v in RULES.items() if k != "identity"}
_FAMILIES = {
    "color": fit_color,
    "draw": fit_draw,
    "panel": fit_panels,
    "geo": fit_geometry,
    "obj": fit_objects,
}


def template(name):
    """Remove fitted parameters while preserving the fixed prefix and operation."""
    prefix, sep, tail = name.rpartition(">")
    family = tail.partition("_")[0]
    if family == "color":
        tail = re.split(r"_\d", tail, maxsplit=1)[0]
    elif family == "draw":
        tail = tail.partition("_bg")[0]
    elif family == "geo":
        tail = "_".join(tail.split("_")[:2])
    elif family == "obj":
        tail = re.sub(r"\d+", "", tail)
    elif tail.startswith("panel_axis"):
        tail = "panel_" + re.sub(r"\d+", "", tail.split("_")[-1])
    return prefix + sep + tail


def _chain(*steps):
    def run(grid):
        for step in steps:
            grid = step(grid)
            if grid is None:
                break
        return grid

    return run


def _advance(rule, demos):
    advanced = []
    for x, y in demos:
        out = rule(x)
        if out is None:
            return None
        advanced.append((out, y))
    return advanced


def replay(name, demos):
    """Validate a named program or refit its terminal template on new examples."""
    *prefix, tail = name.split(">")
    if not demos or len(prefix) > 2 or any(k not in RULES for k in prefix):
        return None
    steps = [RULES[k] for k in prefix]
    if tail in RULES:
        rule = _chain(*steps, RULES[tail])
        return rule if all(np.array_equal(rule(x), y) for x, y in demos) else None
    family = _FAMILIES.get(tail.partition("_")[0])
    advanced = _advance(_chain(*steps), demos)
    if not family or not advanced:
        return None
    fits = family.candidates(advanced)
    if tail in fits:
        return _chain(*steps, fits[tail])
    for key, rule in fits.items():
        if template(key) == template(tail):
            return _chain(*steps, rule)
    return None


def _key(grid):
    return grid.shape, grid.astype(np.uint8, copy=False).tobytes()


def _endings(target):
    """Index exact predecessors of the first target under invertible final steps."""
    endings = defaultdict(list)
    inverse = {"rotate_90_ccw": "rotate_90_cw", "rotate_90_cw": "rotate_90_ccw"}
    # Flips, transposes, half turns and two-color swaps are their own inverses.
    for name in (
        "flip_left_right",
        "flip_up_down",
        "transpose",
        "reflect_anti_diagonal",
        "rotate_180",
        "rotate_90_cw",
        "rotate_90_ccw",
        "swap_two_colors",
        "swap_two_foreground_colors",
    ):
        prev = RULES[inverse.get(name, name)](target)
        if prev is not None:
            endings[_key(prev)].append(name)
    return endings


def _color_map(demos):
    """Fast path for a pointwise recoloring after a fixed pair."""
    lookup = np.arange(10)
    for x, y in demos:
        if x.shape != y.shape:
            return None
        lookup[x] = y
    if not all(np.array_equal(lookup[x], y) for x, y in demos):
        return None
    changed = np.flatnonzero(lookup != np.arange(10))
    if changed.size:
        name = "color_map_" + "_".join(f"{k}to{lookup[k]}" for k in changed)
        return name, lambda grid: lookup[grid]
    return None


def candidates(demos):
    """Enumerate fixed pairs, fitted endings and bounded three-step programs."""
    if not demos:
        return {}
    pairs, fitted, triples = {}, {}, {}
    target = demos[0][1]
    endings = _endings(target)
    for first, f in _FIXED.items():
        after = _advance(f, demos)
        if not after:
            continue
        for family in _FAMILIES.values():
            for last, rule in family.candidates(after).items():
                fitted[f"{first}>{last}"] = _chain(f, rule)
        for second, g in _FIXED.items():
            # Reject most prefixes on just the first example.
            out = g(after[0][0])
            if out is None:
                continue
            suffixes = endings.get(_key(out), ())
            if not suffixes and out.shape != target.shape:
                continue
            rest = _advance(g, after[1:])
            if rest is None:
                continue
            examples = [(out, target), *rest]
            prefix = f"{first}>{second}"
            if all(np.array_equal(a, b) for a, b in examples):
                pairs[prefix] = _chain(f, g)
            for last in suffixes:
                rule = RULES[last]
                if all(np.array_equal(rule(a), b) for a, b in examples):
                    triples[f"{prefix}>{last}"] = _chain(f, g, rule)
            result = _color_map(examples)
            if result:
                last, rule = result
                triples[f"{prefix}>{last}"] = _chain(f, g, rule)
    return {**pairs, **fitted, **triples}
