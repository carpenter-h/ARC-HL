"""Run a fresh, observation-only agent per level against the public ARC-AGI-3 games."""

import argparse
import csv
import logging
from pathlib import Path

import arc_agi
import numpy as np
from arcengine import GameAction, GameState

MANIFEST = Path(__file__).with_name("public.txt")


def run(env, play, limit):
    obs = env.observation_space
    count = 0
    while obs.state == GameState.NOT_FINISHED:
        level = obs.levels_completed
        policy = play(np.array(obs.frame[-1]), tuple(obs.available_actions))
        move = next(policy, None)
        for _ in range(limit):
            if move is None:
                return count
            if isinstance(move, tuple):
                x, y = move
                action = 6
                data = {"x": int(x), "y": int(y)}
            else:
                action = int(move)
                if action == 6:
                    raise ValueError("Click requires coordinates")
                data = {}
            if action not in obs.available_actions:
                raise ValueError(f"Unavailable action {action}")
            obs = env.step(GameAction.from_id(action), data=data)
            if obs is None:
                raise RuntimeError("No frame returned")
            count += 1
            if obs.state != GameState.NOT_FINISHED or obs.levels_completed != level:
                break
            try:
                move = policy.send(np.array(obs.frame[-1]))
            except StopIteration:
                return count
        else:
            return count
    return count


def evaluate(play, games, limit=2000):
    arc = arc_agi.Arcade(operation_mode=arc_agi.OperationMode.OFFLINE)
    if arc.operation_mode != arc_agi.OperationMode.OFFLINE:
        raise RuntimeError("Offline evaluation required")
    rows = []
    for name in games:
        env = arc.make(name)
        if env is None or env.observation_space is None:
            raise RuntimeError(f"Missing game {name}. Run with --fetch first.")
        count = run(env, play, limit)
        obs = env.observation_space
        row = next(
            group.runs[0]
            for group in arc.get_scorecard().environments
            if group.id == name
        ).model_dump()
        if (
            row["actions"] != count
            or obs.levels_completed != row["levels_completed"]
            or len(row["level_scores"]) != obs.win_levels
        ):
            raise RuntimeError(f"Inconsistent SDK totals for {name}")
        rows.append(
            {
                "game": name,
                "solved": obs.levels_completed,
                "levels": obs.win_levels,
                "actions": count,
                "score": row["score"],
                "level_actions": row["level_actions"],
                "baselines": row["level_baseline_actions"],
            }
        )
        print(
            f"{name}  {obs.levels_completed}/{obs.win_levels}  {count:4} actions  {row['score']:.4f}%",
            flush=True,
        )
    score = arc.close_scorecard().score
    if not np.isclose(score, np.mean([r["score"] for r in rows])):
        raise RuntimeError("Scorecard average mismatch")
    print(
        f"{len(rows)} games, {sum(r['solved'] for r in rows)}/{sum(r['levels'] for r in rows)} levels, local score {score:.6f}%"
    )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "games", nargs="*", help="Short IDs, default all pinned public games"
    )
    parser.add_argument(
        "--source", action="store_true", help="Run readable agent instead of golf.py"
    )
    parser.add_argument(
        "--fetch",
        action="store_true",
        help="Download public games with the official SDK",
    )
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    logging.disable(logging.INFO)
    names = MANIFEST.read_text().split()
    if args.games:
        wanted = set(args.games)
        names = [n for n in names if n.split("-")[0] in wanted]
        if len(names) != len(wanted):
            parser.error("Unknown game")
    if args.fetch:
        arc = arc_agi.Arcade()
        if arc.operation_mode != arc_agi.OperationMode.NORMAL:
            raise RuntimeError("Downloading requires normal SDK mode")
        for name in names:
            env = arc.make(name)
            if env is None or env.info.game_id != name:
                raise RuntimeError(f"Could not fetch {name}")
        return
    if args.source:
        from .agent import play
    else:
        from .golf import play
    rows = evaluate(play, names)
    if args.csv:
        with args.csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
