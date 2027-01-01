"""Check anonymous predictions, the scorecard and equivariance to palette changes."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random

import numpy as np

from .run import split_tasks, summarize
from .solver import solve

ROOT = Path(__file__).parent


def verify(originals, predictions):
    if set(predictions) != set(originals):
        raise ValueError("Missing or additional predictions")
    correct = total = solved = 0
    with (ROOT / "results.csv").open() as f:
        expected = {r["task"]: r for r in csv.DictReader(f)}
    if set(expected) != {p.stem for p in originals.values()}:
        raise ValueError("Scorecard and training set differ")
    for alias, path in originals.items():
        targets = [t["output"] for t in json.loads(path.read_text())["test"]]
        actual = predictions[alias]["outputs"]
        matches = sum(a == b for a, b in zip(actual, targets, strict=True))
        row = expected[path.stem]
        if (matches, len(targets), int(actual == targets)) != tuple(
            int(row[k]) for k in ("exact_tests", "tests", "solved")
        ):
            raise ValueError(f"Scorecard mismatch for {path.stem}")
        if "rule" in predictions[alias] and predictions[alias]["rule"] != row["rule"]:
            raise ValueError(f"Rule changed for {path.stem}")
        if "exact_demos" in predictions[alias] and predictions[alias][
            "exact_demos"
        ] != int(row["exact_demos"]):
            raise ValueError(f"Demonstration score changed for {path.stem}")
        if "depth" in predictions[alias]:
            result = predictions[alias]
            if (
                result["depth"] != int(row["depth"])
                or " ".join(result["primitives"]) != row["primitives"]
            ):
                raise ValueError("Program metadata mismatch")
        total += len(targets)
        correct += matches
        solved += actual == targets
    for row in expected.values():
        for key in ("demos", "exact_demos", "depth", "solved"):
            row[key] = int(row[key])
    if min(summarize(list(expected.values())).values()) < 3:
        raise ValueError("Primitive used on fewer than three solved training tasks")
    print(f"Exact puzzles {solved}/{len(originals)}, exact grids {correct}/{total}")


def check_palette(train, inputs, palette):
    result = solve(train, inputs)
    demos = [{k: palette[v] for k, v in pair.items()} for pair in train]
    transformed = solve(demos, [palette[g] for g in inputs])
    if (
        transformed.rule != result.rule
        or transformed.exact_demos != result.exact_demos
        or transformed.outputs != [palette[g].tolist() for g in result.outputs]
    ):
        raise AssertionError("Color permutation changed the rule or prediction")
    return result


def verify_file(item):
    path, palette = item
    task = json.loads(path.read_text())
    inputs = [t["input"] for t in task["test"]]
    return check_palette(task["train"], inputs, palette)._asdict()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training_dir", type=Path)
    args = parser.parse_args()
    files, _ = split_tasks(args.training_dir)
    rng = Random(2026)
    rng.shuffle(files)
    originals = dict(enumerate(files))
    jobs = [(p, np.array(rng.sample(range(10), 10))) for p in files]
    with ProcessPoolExecutor(6) as pool:
        predictions = dict(enumerate(pool.map(verify_file, jobs)))
    verify(originals, predictions)
    print(f"Palette check passed on {len(files)} puzzles")


if __name__ == "__main__":
    main()
