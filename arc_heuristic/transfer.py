"""Mine compositions supported on other puzzles and reuse them as search steps."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor


from . import compose
from .solver import RULES


def mine(results):
    """Only demonstration consistency matters here. No test correctness is available."""
    return Counter(
        compose.template(stages[3].rule)
        for stages in results
        if 3 in stages and stages[3].exact
    )


def adapt(demos, bank):
    """Try a learned template directly, then after one extra operation."""
    # Longer prefixes may be learned and reused as one unit. Restrict the new
    # prefix to operations that reduce the search space or change orientation.
    starts = (
        "identity",
        "crop_foreground",
        "strip_border",
        "compress_repeats",
        "extract_largest_object",
        "remove_isolated",
        "transpose",
        "flip_left_right",
        "flip_up_down",
        "swap_two_colors",
    )
    seen = set()
    for first in starts:
        step = RULES[first]
        after = compose._advance(step, demos)
        if after is None:
            continue
        key = tuple(compose._key(x) for x, _ in after)
        if key in seen:
            continue
        seen.add(key)
        for name, _ in bank.most_common():
            fn = compose.replay(name, after)
            if fn is not None:
                yield f"reuse_{first}>{name}", compose._chain(step, fn)


def _attempt(puzzle, bank):
    from .experiment import first_fit

    for name, fn in adapt(puzzle.demos, bank):
        choice = first_fit(5, {name: fn}, puzzle)
        if choice:
            return choice
    return None


def apply_bank(puzzles, results, workers):
    bank = mine(results)
    # An unsolved target never donated a rule. Its template bank consequently
    # contains only programs discovered on other tasks.
    targets = [i for i, s in enumerate(results) if not s[max(s)].exact]
    print(
        f"V5 reuses {len(bank)} templates from {sum(bank.values())} other demonstration fits"
    )
    with ProcessPoolExecutor(max_workers=workers) as pool:
        attempts = pool.map(
            _attempt, [puzzles[i] for i in targets], [bank] * len(targets)
        )
        for i, choice in zip(targets, attempts, strict=True):
            if choice:
                results[i][5] = choice
    return bank
