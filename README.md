# ARC-HL · Heuristic learning for ARC-AGI

**Heuristic learning for ARC-AGI-1.** A 69 KB Python program solves all **400 training puzzles** with one prediction per test input. All 416 output grids match exactly.

The solver searches for a short program that explains a puzzle’s examples. Development feedback changed the rules and their search order. The score measures coverage of the training set used to build the solver. Performance on unseen puzzles is unknown.

**[Heuristic learning for ARC-AGI-3](arc3/README.md).** A separate 71 KB agent clears all 183 levels across 25 games and scores **100%** in the offline SDK. The rules were developed on these games. The semi-private and private sets remain untested.

## ARC-AGI-3 · SK48, level 1

![The agent slides a rod through the red bead, retracts it to pass blue, then picks up green and blue in 14 moves.](arc3/sk48.gif)

[Watch the 14-move replay](arc3/sk48.mp4) · [Read the bead solver](arc3/beads.py) · [See the scorecard](arc3/results.csv)

## ARC-AGI-1 · Find the grid rule

![Four candidate rules for an ARC puzzle. Repeating and enlarging the input fail. Mirroring right and then down matches every example and solves the test grid.](arc_heuristic/golf.gif)

[Watch in 1080p](arc_heuristic/golf.mp4) · [Read the search loop](arc_heuristic/build_golf.py#L182) · [Open the standalone solver](arc_heuristic/golf.py)

In puzzle `67e8384a`, every example turns a 3 × 3 input into a 6 × 6 output. Doubling the size of each cell gives the right dimensions, but 23 of the 36 cells have the wrong color in the first example. Repeating the grid misses 18.

The 69th candidate reflects the input to the right, then reflects both halves down. It matches all four demonstrations. The solver applies the same transformation to the new input and gets all 36 cells right. The animation shows four selected attempts in search order, followed by one predicted grid from each training puzzle.

## Try it

Both solvers run on a CPU with Python 3.13 and NumPy. The ARC-AGI-3 benchmark also uses the official SDK.

- [Run the ARC-AGI-1 solver on a puzzle or call it from Python](REPRODUCE.md#run-the-arc-agi-1-solver)
- [Run the ARC-AGI-3 agent on the public games](arc3/README.md#reproduce-the-public-score)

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

## Reproduce the results

[Verify the ARC-AGI-1 results](REPRODUCE.md#verify-the-arc-agi-1-results) · [Rebuild the solver and animation](REPRODUCE.md#rebuild-the-arc-agi-1-solver-and-animation)

The animation adapts grids from the [ARC-AGI-1 training set](https://github.com/fchollet/ARC-AGI/tree/399030444e0ab0cc8b4e199870fb20b863846f34/data/training), with colors, annotations and motion added. The original dataset is distributed under the [Apache License 2.0](ARC-AGI-LICENSE.txt).
