# Reproducing the shared solvers

Run commands from the repository root. Use Python 3.13. Prediction requires NumPy and the standard library. Rebuilding the compact files also requires python-minifier.

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## ARC-AGI-1

Fetch the pinned ARC-AGI-1 training directory if needed. The dataset is distributed under the [Apache License 2.0](ARC-AGI-LICENSE.txt).

```sh
git clone --filter=blob:none --no-checkout https://github.com/fchollet/ARC-AGI.git
git -C ARC-AGI checkout 399030444e0ab0cc8b4e199870fb20b863846f34 -- data/training
```

Use `solve` to see the selected program, or `play(train, grid)` for a single grid. This example reads only from the 300 development puzzles.

```python
import json
from pathlib import Path
from arc_heuristic.run import split_tasks
from arc_heuristic.solver import solve

training, _ = split_tasks(Path("ARC-AGI/data/training"))
task = json.loads(training[0].read_text())
result = solve(task["train"], [t["input"] for t in task["test"]])
print(result.rule, result.exact_demos, result.outputs)
```

### Score and verify

```sh
python -m unittest discover -s arc_heuristic
python -m arc_heuristic.run ARC-AGI/data --output-csv /tmp/arc1-results.csv
python -m arc_heuristic.verify ARC-AGI/data/training
python -m arc_heuristic.check_golf ARC-AGI/data/training
```

[run.py](arc_heuristic/run.py) sorts the 400 training paths, shuffles with `Random(2026)`, and checks the ordered identifiers against a locked digest. It exports only the first 300 rows. The last 100 puzzles are scored in workers that return only aggregate metrics. Use `--train-only` during development. The full run checks primitive reuse on the 300 development puzzles before starting blind validation. See [validation history](README.md#validation-history) for the definitions and current accuracy, mean depth and reuse.

[verify.py](arc_heuristic/verify.py) checks the training programs, scores, depths and primitive names against [results.csv](arc_heuristic/results.csv). It repeats each prediction with a seeded permutation of the ten colors. [check_golf.py](arc_heuristic/check_golf.py) runs the readable modules and both standalone builds in temporary directories and compares all predictions. Each receives only demonstrations and anonymous query inputs. The zipapp processes the puzzles in reverse order.

### Rebuild the standalone files

```sh
python -m pip install python-minifier==3.1.1
python -m arc_heuristic.build_golf
python -m arc_heuristic.check_golf ARC-AGI/data/training
```

## Rebuild and test the ARC-AGI-3 agent

Follow the [public game setup](arc3/README.md#reproduce-the-public-score) first. From the repository root, test the readable policies on two games, rebuild the standalone agent, then run the full benchmark and tests.

```sh
python -m arc3.benchmark --source tn36 sb26
python -m arc3.build_golf
python -m arc3.benchmark --csv arc3/results.csv
python -m unittest arc3.test_agent
```
