"""Report aggregate generalization metrics. Only training can export rows."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random

from . import dsl
from .solver import solve

# Locked before scoring. The digest covers the full ordered list, with no grid data.
SPLIT_DIGEST = "66c4fa50932551dd13fbb0dbe45bc52cb8f351e1d5e6869ba98f6a08cd199968"


def split_tasks(training_dir):
    """Return the fixed 300 development paths and 100 blind validation paths."""
    files = sorted(training_dir.glob("*.json"))
    Random(2026).shuffle(files)
    digest = hashlib.sha256("\n".join(p.stem for p in files).encode()).hexdigest()
    if len(files) != 400 or digest != SPLIT_DIGEST:
        raise ValueError("Expected the pinned ARC-AGI-1 training set and fixed split")
    return files[:300], files[300:]


def evaluate(task_id, task):
    result = solve(task["train"], [t["input"] for t in task["test"]])
    targets = [t["output"] for t in task["test"]]
    correct = sum(p == y for p, y in zip(result.outputs, targets, strict=True))
    return {
        "task": task_id,
        "rule": result.rule,
        "demos": len(task["train"]),
        "exact_demos": result.exact_demos,
        "tests": len(targets),
        "exact_tests": correct,
        "solved": int(correct == len(targets)),
        "depth": result.depth,
        "primitives": " ".join(result.primitives),
    }


def score_file(path):
    return evaluate(path.stem, json.loads(path.read_text()))


def blind_batch(files):
    solved = depth = uses = 0
    for path in files:
        row = score_file(path)
        if row["solved"]:
            solved += 1
            depth += row["depth"]
            if row["demos"] == row["exact_demos"]:
                uses += len(set(row["primitives"].split()))
    return solved, depth, uses


def primitives():
    return [
        k
        for k, v in vars(dsl).items()
        if getattr(v, "__module__", None) == dsl.__name__
    ]


def report(total, solved, depth, uses):
    print(
        f"{solved}/{total} ({solved / total:.2%}) mean depth {depth / max(1, solved):.2f}, "
        f"mean reuse {uses / len(primitives()):.2f}",
        flush=True,
    )


def summarize(rows):
    solved = [r for r in rows if r["solved"]]
    reuse = Counter(
        op
        for r in solved
        if r["demos"] == r["exact_demos"]
        for op in r["primitives"].split()
    )
    counts = {op: reuse[op] for op in primitives()}
    report(
        len(rows), len(solved), sum(r["depth"] for r in solved), sum(counts.values())
    )
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--output-csv", type=Path)
    parser.add_argument("--train-only", action="store_true")
    args = parser.parse_args()
    training, validation = split_tasks(args.data / "training")
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(score_file, training, chunksize=3))
        print("training", end=" ")
        counts = summarize(rows)
        if args.output_csv:
            with args.output_csv.open("w", newline="") as out:
                writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
        if any(v < 3 for v in counts.values()):
            rare = [k for k, v in counts.items() if v < 3]
            raise ValueError(f"Underused training primitives: {rare}")
        if not args.train_only:
            print("blind validation", end=" ", flush=True)
            batches = [validation[i : i + 10] for i in range(0, len(validation), 10)]
            totals = zip(*pool.map(blind_batch, batches), strict=True)
            report(len(validation), *(sum(column) for column in totals))


if __name__ == "__main__":
    main()
