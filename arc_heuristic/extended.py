"""V5 with additional hand-designed hypotheses. Selection still uses demonstrations."""

from . import (
    completion,
    dynamics,
    extract,
    motifs,
    paths,
    reduce,
    relations,
    spatial,
    structures,
    propagate,
    restore,
)
from .experiment import first_fit

FAMILIES = (
    spatial,
    reduce,
    extract,
    motifs,
    paths,
    completion,
    dynamics,
    relations,
    structures,
    propagate,
    restore,
)


def discover(puzzle):
    for family in FAMILIES:
        result = first_fit(6, family.candidates(puzzle.demos), puzzle)
        if result:
            return result
    return None
