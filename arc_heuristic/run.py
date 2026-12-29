"""Benchmark fixed or demonstration-fitted single rules on ARC-AGI-1 training tasks."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np

from .solver import RULES, fitted_rules, select_rule


def has_matching_shapes(demos):
    """Could any one rule produce all demonstration output sizes?"""
    return any(
        all((out := rule(x)) is not None and out.shape == y.shape for x, y in demos)
        for rule in RULES.values()
    )


def evaluate(task_id, task, version=1):
    demos = [(np.array(d["input"]), np.array(d["output"])) for d in task["train"]]
    v1_name, matches, error, perfect = select_rule(demos)
    fitted = fitted_rules(demos) if version == 2 else {}
    # Fitted candidates are exact by construction. Fixed rules win ties.
    perfect.extend(fitted)
    name = perfect[0] if perfect else v1_name
    if name in fitted:
        matches, error = len(demos), 0.0
    rule = fitted[name] if name in fitted else RULES[name]
    inputs = [np.array(t["input"]) for t in task["test"]]
    predictions = [rule(grid) for grid in inputs]
    v1_predictions = predictions if name == v1_name else [RULES[v1_name](grid) for grid in inputs]

    # Test labels enter only after selecting one rule and making every prediction.
    targets = [np.array(t["output"]) for t in task["test"]]
    correct = sum(np.array_equal(p, y) for p, y in zip(predictions, targets))
    shape_key = "no_shape_match" if version == 1 else "v1_no_shape_match"
    row = {
        "task": task_id,
        "rule": name,
        "demos": len(demos),
        "exact_demos": matches,
        "mean_demo_error": round(error, 8),
        "perfect_rules": " ".join(perfect),
        "new_demo_color": int(any(set(y.flat) - set(x.flat) - {0} for x, y in demos)),
        shape_key: int(not has_matching_shapes(demos)),
        "tests": len(targets),
        "exact_tests": correct,
        "solved": int(correct == len(targets)),
        "identity_solved": int(all(np.array_equal(x, y) for x, y in zip(inputs, targets))),
    }
    if version == 2:
        row["v1_rule"] = v1_name
        row["v1_solved"] = int(all(np.array_equal(p, y) for p, y in zip(v1_predictions, targets)))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training_dir", type=Path, help="Official ARC-AGI-1 data/training directory")
    parser.add_argument("--version", type=int, choices=(1, 2), default=1)
    parser.add_argument("--output-csv", type=Path, help="Optional per-task results")
    args = parser.parse_args()
    paths = sorted(args.training_dir.glob("*.json"))
    if len(paths) != 400:
        parser.error(f"Expected 400 training tasks, found {len(paths)} in {args.training_dir}")

    start = perf_counter()
    rows = [evaluate(p.stem, json.loads(p.read_text()), args.version) for p in paths]
    elapsed = perf_counter() - start
    solved = [r for r in rows if r["solved"]]
    fits = [r for r in rows if r["perfect_rules"]]
    print(f"V{args.version}, {len(rows)} tasks in {elapsed:.2f}s (including file reads)")
    print(f"Identity baseline: {sum(r['identity_solved'] for r in rows)}/{len(rows)}")
    print(f"Solved: {len(solved)}/{len(rows)} ({len(solved)/len(rows):.2%})")
    print(f"Perfect demonstration fit: {len(fits)}, of which {sum(r['solved'] for r in fits)} solved")
    print(f"Multiple perfect rules: {sum(' ' in r['perfect_rules'] for r in fits)}")
    print(f"New nonzero color required: {sum(r['new_demo_color'] for r in rows)}")
    if args.version == 1:
        print(f"No matching output shapes: {sum(r['no_shape_match'] for r in rows)}")
        print(f"Both limitations: {sum(r['new_demo_color'] * r['no_shape_match'] for r in rows)}")
        counts = Counter(r["rule"] for r in solved)
    else:
        gains = [r for r in solved if not r["v1_solved"]]
        losses = [r for r in rows if r["v1_solved"] and not r["solved"]]
        print(f"Compared with V1: {len(gains)} gains, {len(losses)} losses")
        print("New solves by family")
        counts = Counter(r["rule"].split("_")[0] for r in gains)
    for name, count in counts.most_common():
        print(f"  {name}: {count}")

    if args.output_csv:
        with args.output_csv.open("w", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
