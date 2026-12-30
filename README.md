# ARC-HL

**Heuristic learning for ARC-AGI-1.** A 69 KB Python program solves all **400 training puzzles** with one prediction per test input. All 416 output grids match exactly.

The solver searches for a short program that explains a puzzle’s examples. Development feedback changed the rules and their search order. The score measures coverage of the training set used to build the solver. Performance on unseen puzzles is unknown.

**[ARC-AGI-3 public games](arc3/README.md).** A separate 71 KB agent clears all 183 levels across 25 games and scores **100%** in the offline SDK. The rules were developed on these games. The semi-private and private sets remain untested.

## ARC-AGI-3 · Thread the beads

![The agent slides a rod through the red bead, retracts it to pass blue, then picks up green and blue in 14 moves.](arc3/sk48.gif)

[Watch the 14-move solution in 1080p](arc3/sk48.mp4) · [Read the bead solver](arc3/beads.py) · [See the scorecard](arc3/results.csv)

## ARC-AGI-1 · Find the grid rule

![Four candidate rules for an ARC puzzle. Repeating and enlarging the input fail. Mirroring right and then down matches every example and solves the test grid.](arc_heuristic/golf.gif)

[Watch in 1080p](arc_heuristic/golf.mp4) · [Read the search loop](arc_heuristic/build_golf.py#L182) · [Open the standalone solver](arc_heuristic/golf.py)

In puzzle `67e8384a`, every example turns a 3 × 3 input into a 6 × 6 output. Doubling the size of each cell gives the right dimensions, but 23 of the 36 cells have the wrong color in the first example. Repeating the grid misses 18.

The 69th candidate reflects the input to the right, then reflects both halves down. It matches all four demonstrations. The solver applies the same transformation to the new input and gets all 36 cells right. The animation shows four selected attempts in search order, followed by one predicted grid from each training puzzle.

## Try it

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

## How the rules evolved

Two searches happen at different times. During development, failures on the training set guided changes to the code. At prediction time, the compact solver tries an ordered library of transformations, fits parameters from the puzzle’s demonstrations, and uses the first rule that fits every example and produces a prediction for the new input. When several rules fit, their order matters.

| Experiment | Training puzzles solved | Exact test grids |
| --- | ---: | ---: |
| [Fixed transformations](arc_heuristic/results.csv) | 36 / 400 | 38 / 416 |
| [Fit parameters to examples](arc_heuristic/results_v2.csv) | 73 / 400 | 77 / 416 |
| [Compose short programs](arc_heuristic/results_v3.csv) | 89 / 400 | 94 / 416 |
| [Generate layout, object and pixel rules](arc_heuristic/results_v4.csv) | 134 / 400 | 139 / 416 |
| [Reuse successful compositions](arc_heuristic/results_v5.csv) | 133 / 400 | 138 / 416 |
| [Expand the rule library](arc_heuristic/results_expanded.csv) | **400 / 400** | **416 / 416** |

The largest gain came from adding specialized rules for shapes, paths, symmetry, object motion and other patterns. Some rules assume specific colors or layouts. The public evaluation split was left untouched.

[The builder](arc_heuristic/build_golf.py) combines the readable rule modules, shortens the search and removes unused code. The standalone [Python source](arc_heuristic/golf.py) is 69,352 bytes. The [compressed executable](arc_heuristic/golf.pyz) contains the same source and is 28,763 bytes. Both sizes exclude Python and NumPy.

## Verify the result

```sh
python -m arc_heuristic.check_golf ARC-AGI/data/training
python -m arc_heuristic.verify ARC-AGI/data/training
python -m unittest discover -s arc_heuristic
```

[The compact solver check](arc_heuristic/check_golf.py) runs each standalone file in a fresh directory. It removes puzzle IDs and test answers, shuffles the puzzles for one run, and reverses the order for the other. A separate process scores the predictions. [The expanded solver check](arc_heuristic/verify.py) repeats the experiment with randomized filenames. Each run should report `Exact puzzles 400/400, exact grids 416/416`.

## Rebuild the solver and animation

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

The animation adapts grids from the [ARC-AGI-1 training set](https://github.com/fchollet/ARC-AGI/tree/399030444e0ab0cc8b4e199870fb20b863846f34/data/training), with colors, annotations and motion added. The original dataset is distributed under the [Apache License 2.0](ARC-AGI-LICENSE.txt).
