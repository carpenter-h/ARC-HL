"""Choose one fixed rule per puzzle using only its demonstrations."""

from math import fsum

import numpy as np

from . import fit_color, fit_draw, fit_geometry, fit_objects, fit_panels
from . import geometry, objects, patterns

# Dictionary insertion order supplies the final, deterministic tie-break.
RULES = {**geometry.RULES, **objects.RULES, **patterns.RULES}


def fitted_rules(demos):
    """Fit one operation at a time. Each family emits only exact fits."""
    rules = {}
    for family in (fit_color, fit_draw, fit_panels, fit_geometry, fit_objects):
        rules.update(family.candidates(demos))
    return rules


def grid_error(prediction, target):
    if prediction is None or prediction.shape != target.shape:
        return 1.0
    return np.count_nonzero(prediction != target) / target.size


def select_rule(demos, rules=RULES):
    """Return the winner, number of exact examples, mean error and all perfect fits."""
    scores = {}
    perfect = []
    for name, rule in rules.items():
        errors = [grid_error(rule(x), y) for x, y in demos]
        misses = len(demos) - errors.count(0)
        scores[name] = (misses, fsum(errors) / len(demos))
        if not misses:
            perfect.append(name)
    winner = min(scores, key=scores.get)
    misses, error = scores[winner]
    return winner, len(demos) - misses, error, perfect
