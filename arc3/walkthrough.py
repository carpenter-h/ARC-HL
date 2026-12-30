"""Record the SK48 level 1 solve using only the SDK's own frames and palette."""

import csv
import json
import logging
import subprocess
from pathlib import Path

import arc_agi
import numpy as np
from arc_agi.rendering import frame_to_rgb_array
from arcengine import GameAction
from PIL import Image

from .golf import play

ROOT = Path(__file__).parent


def record():
    with (ROOT / "results.csv").open() as f:
        score = next(r for r in csv.DictReader(f) if r["game"].startswith("sk48-"))
    arcade = arc_agi.Arcade(operation_mode=arc_agi.OperationMode.OFFLINE)
    env = arcade.make(score["game"])
    fps = env.info.default_fps
    obs = env.observation_space
    policy = play(np.array(obs.frame[-1]), tuple(obs.available_actions))
    frames = [np.array(obs.frame[-1])] * round(1.5 * fps)
    action = next(policy)
    moves = json.loads(score["level_actions"])[0]
    for step in range(1, moves + 1):
        obs = env.step(GameAction.from_id(action))
        if obs.levels_completed:
            if step != moves or obs.levels_completed != 1:
                raise ValueError("SK48 solve differs from the scorecard")
            # End on the last full-color winning frame before the white-out and
            # level change. Keep the game's own pickup and victory animations.
            goal = frames[0][57, 30:46:6]
            end = next(
                i
                for i in reversed(range(len(obs.frame)))
                if np.array_equal(obs.frame[i][26, 32:46:6], goal)
            )
            frames.extend(np.array(f) for f in obs.frame[: end + 1])
            frames.extend([frames[-1]] * (2 * fps))
            print(f"{score['game']} level 1 solved in {step} moves")
            return fps, frames
        frames.extend(np.array(f) for f in obs.frame)
        # Pause between inputs so individual actions are easy to follow.
        frames.extend(
            [frames[-1]] * round(fps * (0.85 if len(obs.frame) > 2 else 0.44))
        )
        action = policy.send(frames[-1].copy())
    raise ValueError("SK48 level 1 did not finish")


def main():
    logging.disable(logging.INFO)
    fps, frames = record()
    # Collapse consecutive duplicates for GIF timing. Preserve the SDK cadence
    # for the intermediate frames within each action.
    images, durations = [], []
    raw = bytearray()
    for i, frame in enumerate(frames):
        duration = 10 * (round((i + 1) * 100 / fps) - round(i * 100 / fps))
        if i and np.array_equal(frame, frames[i - 1]):
            durations[-1] += duration
        else:
            rgb = frame_to_rgb_array(i, frame, scale=1)
            images.append(
                Image.fromarray(rgb).resize((640, 640), Image.Resampling.NEAREST)
            )
            durations.append(duration)
        raw.extend(rgb.tobytes())

    images[0].save(
        ROOT / "sk48.gif",
        save_all=True,
        append_images=images[1:],
        duration=durations,
        loop=0,
    )
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgb24",
            "-video_size",
            "64x64",
            "-framerate",
            str(fps),
            "-i",
            "-",
            "-vf",
            "scale=1024:1024:flags=neighbor:out_color_matrix=bt709",
            "-colorspace",
            "bt709",
            "-pix_fmt",
            "yuv420p",
            "-c:v",
            "libx264",
            "-crf",
            "8",
            "-movflags",
            "+faststart",
            str(ROOT / "sk48.mp4"),
        ],
        input=raw,
        check=True,
    )


if __name__ == "__main__":
    main()
