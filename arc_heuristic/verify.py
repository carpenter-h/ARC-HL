"""Replay with randomized filenames and no test labels, then check every output."""

import argparse
import json
from pathlib import Path
from random import Random
import subprocess
import sys
from tempfile import TemporaryDirectory


def anonymize(files, directory):
    aliases = list(range(len(files)))
    Random(2026).shuffle(aliases)
    originals = {}
    for source, idx in zip(files, aliases, strict=True):
        task = json.loads(source.read_text())
        inputs = [{"input": t["input"]} for t in task["test"]]
        alias = f"example_{idx:03d}"
        originals[alias] = source
        (directory / f"{alias}.json").write_text(
            json.dumps({"train": task["train"], "test": inputs})
        )
    return originals


def verify(originals, predictions):
    if set(predictions) != set(originals):
        raise ValueError("Missing or additional predictions")
    correct = total = 0
    failed = []
    for alias, path in originals.items():
        expected = [t["output"] for t in json.loads(path.read_text())["test"]]
        actual = predictions[alias]["outputs"]
        if not expected or len(expected) != len(actual):
            raise ValueError(f"Wrong number of outputs for {path.stem}")
        total += len(expected)
        correct += sum(a == b for a, b in zip(actual, expected, strict=True))
        if actual != expected:
            failed.append(path.stem)
    print(
        f"Exact puzzles {len(originals) - len(failed)}/{len(originals)}, exact grids {correct}/{total}"
    )
    if failed:
        raise SystemExit("Missed " + " ".join(failed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training_dir", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    files = sorted(args.training_dir.glob("*.json"))
    if len(files) != 400:
        parser.error("Expected 400 ARC-AGI-1 training puzzles")
    with TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        original = anonymize(files, scratch)
        # Give the predictor only the redacted tasks, with no paths to labels.
        subprocess.run(
            [
                sys.executable,
                "-m",
                "arc_heuristic.experiment",
                str(scratch),
                "--output-dir",
                str(scratch / "out"),
                "--version",
                "5",
                "--expanded",
                "--workers",
                str(args.workers),
                "--predict-only",
            ],
            check=True,
        )
        verify(
            original,
            json.loads((scratch / "out/predictions_expanded.json").read_text()),
        )


if __name__ == "__main__":
    main()
