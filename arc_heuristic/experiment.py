"""Run the staged V3–V5 search. Prediction and scoring are separate passes."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np

from . import compose
from .solver import RULES, fitted_rules, select_rule


@dataclass
class Puzzle:
    demos: list
    inputs: list

    @classmethod
    def read(cls, path):
        task = json.loads(path.read_text())
        return cls(
            [(np.array(d["input"]), np.array(d["output"])) for d in task["train"]],
            [np.array(t["input"]) for t in task["test"]],
        )


@dataclass
class Prediction:
    version: int
    rule: str
    exact: bool
    outputs: list


def predict(version, name, rule, inputs, exact=True):
    outputs = []
    for grid in inputs:
        out = rule(grid)
        if out is not None and (
            out.ndim != 2
            or min(out.shape) < 1
            or max(out.shape) > 30
            or out.min() < 0
            or out.max() > 9
            or not np.issubdtype(out.dtype, np.integer)
        ):
            raise ValueError(f"Invalid grid from {name}")
        outputs.append(None if out is None else out.tolist())
    return Prediction(version, name, exact, outputs)


def first_fit(version, candidates, puzzle):
    for name, rule in candidates.items():
        if not all(np.array_equal(rule(x), y) for x, y in puzzle.demos):
            raise ValueError(f"Invalid demonstration fit for {name}")
        result = predict(version, name, rule, puzzle.inputs)
        if None not in result.outputs:
            return result
    return None


def search(puzzle, version):
    demos = puzzle.demos
    base, _, _, fixed = select_rule(demos)
    fitted = {} if fixed else fitted_rules(demos)
    name = next(iter(fitted), base)
    rule = fitted[name] if fitted else RULES[name]
    prior = predict(2, name, rule, puzzle.inputs, bool(fixed or fitted))
    stages = {2: prior}
    if prior.exact and None not in prior.outputs:
        return stages
    result = first_fit(3, compose.candidates(demos), puzzle)
    if result:
        stages[3] = result
    if version >= 4 and not result:
        from . import expand, induce, induce_objects

        for family in (expand, induce_objects, induce):
            result = first_fit(4, family.candidates(demos), puzzle)
            if result:
                stages[4] = result
                break
    return stages


def latest(stages, version):
    return stages[max(k for k in stages if k <= version)]


def score(paths, results, version):
    rows = []
    for path, stages in zip(paths, results, strict=True):
        tests = json.loads(path.read_text())["test"]
        current, prior = latest(stages, version), latest(stages, version - 1)

        def correct(pred):
            return sum(
                p == t["output"] for p, t in zip(pred.outputs, tests, strict=True)
            )

        count = correct(current)
        rows.append(
            dict(
                task=path.stem,
                rule=current.rule,
                origin=current.version,
                exact_fit=int(current.exact),
                tests=len(tests),
                exact_tests=count,
                solved=int(count == len(tests)),
                previous_rule=prior.rule,
                previous_solved=int(correct(prior) == len(tests)),
            )
        )
    return rows


def report(rows, version, directory):
    solves = sum(r["solved"] for r in rows)
    fits = sum(r["exact_fit"] for r in rows)
    gains = sum(r["solved"] > r["previous_solved"] for r in rows)
    losses = sum(r["solved"] < r["previous_solved"] for r in rows)
    label = "V5 expanded" if version == 6 else f"V{version}"
    suffix = "expanded" if version == 6 else f"v{version}"
    print(
        f"{label}: {solves}/{len(rows)} ({solves / len(rows):.2%}), {fits} perfect fits, "
        f"+{gains} -{losses}, {sum(r['exact_tests'] for r in rows)} test grids correct"
    )
    with (directory / f"results_{suffix}.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training_dir", type=Path)
    parser.add_argument("--version", type=int, choices=(3, 4, 5), required=True)
    parser.add_argument(
        "--expanded",
        action="store_true",
        help="Also score V5 with the expanded library",
    )
    parser.add_argument(
        "--predict-only",
        action="store_true",
        help="Save predictions without loading labels",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--labels", type=Path, help="Separate directory for scoring blind data"
    )
    args = parser.parse_args()
    if args.expanded and args.version != 5:
        parser.error("--expanded requires --version 5")
    paths = sorted(args.training_dir.glob("*.json"))
    if len(paths) != 400:
        parser.error("Expected 400 training tasks")
    args.output_dir.mkdir(exist_ok=True, parents=True)
    start = perf_counter()
    puzzles = [Puzzle.read(p) for p in paths]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(search, puzzles, [args.version] * len(puzzles)))
    if args.version == 5:
        from .transfer import apply_bank

        bank = apply_bank(puzzles, results, args.workers)
        (args.output_dir / "templates.json").write_text(
            json.dumps(bank, indent=2) + "\n"
        )
    last = args.version
    if args.expanded:
        from .extended import discover

        last = 6
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for stages, choice in zip(
                results, pool.map(discover, puzzles), strict=True
            ):
                if choice:
                    stages[last] = choice
    print(f"Search finished in {perf_counter() - start:.2f}s")
    for version in range(3, last + 1):
        save = {
            p.stem: vars(latest(s, version))
            for p, s in zip(paths, results, strict=True)
        }
        suffix = "expanded" if version == 6 else f"v{version}"
        (args.output_dir / f"predictions_{suffix}.json").write_text(json.dumps(save))
    if args.predict_only:
        return
    if args.labels:
        paths = [args.labels / path.name for path in paths]
    for version in range(3, last + 1):
        report(score(paths, results, version), version, args.output_dir)


if __name__ == "__main__":
    main()
