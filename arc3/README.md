# Golfing an ARC-AGI-3 agent

![Level 1 of SK48. The pink handle moves a rod that picks up red, green and blue in 14 moves.](sk48.gif)

[Watch in 1080p](sk48.mp4) · [Read the solver](beads.py) · [Render the walkthrough](walkthrough.py)

On the first level of `sk48`, the blue bead sits between red and green, but the goal puts blue last. After threading red, the agent pulls the rod back one space so it can slide past blue. It picks up green, retracts again and moves up to collect blue. The animation redraws the board from the SDK observations after each of the agent’s 14 moves.

**100% on the 25 pinned public games** in the offline ARC-AGI-3 SDK. The [scorecard](results.csv) records 183 of 183 levels completed in 6,346 actions, compared with 17,135 actions across the SDK's human baselines. The agent used fewer actions than the baseline on 182 levels and tied it on one. The standalone agent is 71,020 bytes.

[golf.py](golf.py) is a single Python file that needs only NumPy and the standard library. The [benchmark](benchmark.py) handles the SDK. Each level starts a fresh `play(frame, actions)` generator. Call `next` for the first move, then send the last visible frame after each step. Moves are action numbers or `(x, y)` clicks.

The [readable agent](agent.py) chooses rules by the available actions and visible features. It gets no game ID, level number, environment object, or human action counts. These rules were developed on the public games and include game-specific colors, layouts and mechanics. Performance on unseen games is unknown.

## How ARC-HL transfers

ARC-HL searches for a short program that maps example grids to output grids. Here the program has to choose an action, observe the result and continue until the level ends. Both solvers use compact rules to extract objects and narrow the search. The interactive agent needs additional rules for how objects move and which positions count as success.

For example, [rings.py](rings.py) watches how colors move when it presses a button. It uses the inferred permutations to search backward from the target positions. [beads.py](beads.py) reads the desired bead sequences from the legend, models pushes and transfers between rods, and searches forward for a matching arrangement. The logic for recognizing these mechanics was written by hand.

## How much transfers?

[Watch the separate ring experiment](generalization.mp4) · [Read the experiment](animate.py)

On the first level of `lp85`, the agent tries a control three times, infers how tiles move, then plans two more clicks. The animation redraws the loop as a circle and marks the goal tile with a gold diamond.

We rotated the loop up to four clicks in either direction before starting a fresh agent. This produced nine starting positions, including the original one. The setup clicks also shortened a green meter along the left edge.

| First frame shown to the agent | Starts solved | Starts with no move |
| --- | ---: | ---: |
| Original meter after setup | 5 of 9 | 4 |
| Meter set to 51 green pixels | 9 of 9 | 0 |
| Meter set to 50 green pixels | 0 of 9 | 9 |

The two controlled inputs differ at exactly one pixel in each pair. Only the first observation changes. The SDK keeps the same board, controls and remaining action budget for each pair. The [agent](agent.py) selects the ring solver only when it counts more than 50 green pixels in the first column. The solver can handle all nine positions once selected.

These 27 trials isolate a failure in recognizing one familiar puzzle. They are separate from the public score and give no estimate of performance on unseen games.

## Reproduce the public score

Run from the repository root with Python 3.13. The fetch step downloads the [pinned public games](public.txt) using the official SDK. Subsequent evaluation runs offline.

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r arc3/requirements.txt
python -m arc3.benchmark --fetch
python -m arc3.benchmark --csv arc3/results.csv
```

[results.csv](results.csv) includes every game, even when the agent has no applicable rule. The evaluator stops on a loss, an exhausted policy, or 2,000 actions in one level. It reads scores and human baselines from the SDK after play. The [scoring rules](https://docs.arcprize.org/theory/scoring) account for both level completion and action efficiency. This local run covers only the [public games](https://docs.arcprize.org/theory/intro-to-games). It does not measure performance on the semi-private or private sets.

After fetching the games, run `python -m arc3.walkthrough` to replay the bead solution and render its MP4 and GIF. Rendering requires Pillow, ffmpeg with libx264, and either macOS system fonts or DejaVu. For the separate ring experiment, run `python -m arc3.animate --check` to verify the 27 trials or `python -m arc3.animate` to render them.

## Change a policy

Edit the readable modules. For example, [fluid.py](fluid.py) searches tank configurations, [program.py](program.py) compiles a path into switch settings, and [expand.py](expand.py) fills a recursive program by matching its output to the displayed colors.

```sh
python -m arc3.benchmark --source tn36 sb26
python -m arc3.build_golf
python -m arc3.benchmark --csv arc3/results.csv
python -m unittest arc3.test_agent
```

The builder links the policies with the ARC-AGI-1 connected-component routine and minifies the result. Tests check the generated file, replay the public games in reverse order, compare every action with the readable agent, and check the resulting scorecard against the CSV.
