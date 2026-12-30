# Reproducing the heuristic learning experiments

## Run the ARC-AGI-1 solver

Use Python 3.13 and NumPy. The solver runs on a CPU and needs no model files or network connection. From the repository root, set up a virtual environment and fetch the training split from [ARC-AGI](https://github.com/fchollet/ARC-AGI).

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

git clone --filter=blob:none --no-checkout https://github.com/fchollet/ARC-AGI.git
git -C ARC-AGI checkout 399030444e0ab0cc8b4e199870fb20b863846f34 -- data/training
python arc_heuristic/golf.py < ARC-AGI/data/training/67e8384a.json
```

The command prints one JSON array of predicted grids in test order. In Python, pass a puzzle’s demonstrations and a single test input to `play`.

```python
import json
from pathlib import Path
from arc_heuristic.golf import play

task = json.loads(Path("ARC-AGI/data/training/67e8384a.json").read_text())
prediction = play(task["train"], task["test"][0]["input"])
print(prediction)
```

## Verify the ARC-AGI-1 results

```sh
python -m arc_heuristic.check_golf ARC-AGI/data/training
python -m arc_heuristic.verify ARC-AGI/data/training
python -m unittest discover -s arc_heuristic
```

[The compact solver check](arc_heuristic/check_golf.py) runs each standalone file in a fresh directory. It removes puzzle IDs and test answers, shuffles the puzzles for one run, and reverses the order for the other. A separate process scores the predictions. [The expanded solver check](arc_heuristic/verify.py) repeats the experiment with randomized filenames. Each run should report `Exact puzzles 400/400, exact grids 416/416`.

## Rebuild the ARC-AGI-1 solver and animation

```sh
python -m pip install python-minifier==3.1.1
python arc_heuristic/build_golf.py
python -m arc_heuristic.check_golf ARC-AGI/data/training
```

To render the video, install FFmpeg and either the macOS system fonts or DejaVu. The [renderer](arc_heuristic/animate_golf.py) checks all 416 predictions before writing the MP4.

```sh
python -m pip install Pillow
python -m arc_heuristic.animate_golf ARC-AGI/data/training
```

## Rebuild and test the ARC-AGI-3 agent

Follow the [public game setup](arc3/README.md#reproduce-the-public-score) first. From the repository root, test the readable policies on two games, rebuild the standalone agent, then run the full benchmark and tests.

```sh
python -m arc3.benchmark --source tn36 sb26
python -m arc3.build_golf
python -m arc3.benchmark --csv arc3/results.csv
python -m unittest arc3.test_agent
```
