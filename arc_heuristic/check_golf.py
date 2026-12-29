"""Verify standalone ARC golf entries without passing answers or identifiers."""

import argparse
import ast
import json
from pathlib import Path
from random import Random
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

from .verify import verify

ROOT = Path(__file__).parent


def check_files():
    source = ROOT / "golf.py"
    archive = ROOT / "golf.pyz"
    code = source.read_bytes()
    with ZipFile(archive) as z:
        if z.namelist() != ["__main__.py"] or z.read("__main__.py") != code:
            raise ValueError("Archive must contain exactly the golf.py source")
    for node in ast.walk(ast.parse(code)):
        if isinstance(node, ast.Import):
            names = [item.name for item in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or ""]
        else:
            continue
        if any(
            name.split(".")[0] not in sys.stdlib_module_names | {"numpy"}
            for name in names
        ):
            raise ValueError(f"Unexpected dependency: {names}")
    return source, archive


def evaluate(entry, files):
    tasks = []
    for file in files:
        puzzle = json.loads(file.read_text())
        tasks.append(
            {
                "train": puzzle["train"],
                "test": [{"input": t["input"]} for t in puzzle["test"]],
            }
        )
    with TemporaryDirectory() as folder:
        # The predictor receives only the executable and anonymous JSON over stdin.
        copy = shutil.copyfile(entry, Path(folder) / entry.name)
        start = perf_counter()
        run = subprocess.run(
            [sys.executable, "-EP", copy.name],
            cwd=folder,
            check=True,
            text=True,
            input=json.dumps(tasks),
            stdout=subprocess.PIPE,
        )
        elapsed = perf_counter() - start
    outputs = json.loads(run.stdout)
    print(f"{entry.name} · {entry.stat().st_size:,} bytes · {elapsed:.2f}s")
    predictions = {
        file.stem: {"outputs": grids}
        for file, grids in zip(files, outputs, strict=True)
    }
    verify({file.stem: file for file in files}, predictions)
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training_dir", type=Path)
    args = parser.parse_args()
    files = sorted(args.training_dir.glob("*.json"))
    if len(files) != 400:
        parser.error("Expected 400 ARC-AGI-1 training puzzles")
    source, archive = check_files()
    Random(2026).shuffle(files)
    first = evaluate(source, files)
    second = evaluate(archive, files[::-1])
    if first != second:
        raise ValueError("Predictions differed between the two formats")


if __name__ == "__main__":
    main()
