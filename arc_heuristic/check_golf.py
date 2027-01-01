"""Verify standalone ARC golf entries without passing answers or identifiers."""

import argparse
import ast
import json
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

from .run import split_tasks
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
        # The predictor receives only the source modules and anonymous JSON.
        copy = shutil.copyfile(entry, Path(folder) / entry.name)
        if entry.name == "solver.py":
            shutil.copyfile(ROOT / "dsl.py", Path(folder) / "dsl.py")
        start = perf_counter()

        def batch(items):
            run = subprocess.run(
                [sys.executable, "-E", copy.name],
                cwd=folder,
                check=True,
                text=True,
                input=json.dumps(items),
                stdout=subprocess.PIPE,
            )
            return json.loads(run.stdout)

        with ThreadPoolExecutor(6) as pool:
            batches = [tasks[i : i + 32] for i in range(0, len(tasks), 32)]
            outputs = [
                grids
                for batch_outputs in pool.map(batch, batches)
                for grids in batch_outputs
            ]
        elapsed = perf_counter() - start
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
    files, _ = split_tasks(args.training_dir)
    source, archive = check_files()
    Random(2026).shuffle(files)
    readable = evaluate(ROOT / "solver.py", files)
    first = evaluate(source, files)
    second = evaluate(archive, files[::-1])
    if not readable == first == second:
        raise ValueError("Predictions differed between source, standalone and zipapp")


if __name__ == "__main__":
    main()
