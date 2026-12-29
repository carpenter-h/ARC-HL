"""Render the generalization experiment from live offline SDK runs.

Run python -m arc3.animate after fetching the public games. Requires Pillow,
ffmpeg with libx264, and either the macOS system fonts or DejaVu.
"""

import argparse
import csv
import logging
import math
import subprocess
from functools import lru_cache
from pathlib import Path

import arc_agi
import numpy as np
from arcengine import GameAction, GameState
from PIL import Image, ImageDraw, ImageFont

from .golf import play

ROOT = Path(__file__).parent
FPS = 30
DURATION = 39
BG = "#0D1321"
INK = "#F5F6F0"
SOFT = "#B4C0D7"
DIM = "#8190A9"
LINE = "#2C3950"
MINT = "#69E8BE"
GOLD = "#FFCF56"
CORAL = "#FF816E"
PALETTE = {
    1: "#E4ECF4",
    2: "#738299",
    9: "#518BF5",
    10: "#5DD3E6",
    11: GOLD,
    15: "#B38BFA",
}
LEFT, RIGHT = (4, 32), (58, 32)
# Read the loop clockwise from its marked slot. The drawings use polar coordinates.
SLOTS = (
    [(19, x) for x in range(12, 49, 6)]
    + [(y, 48) for y in range(25, 44, 6)]
    + [(43, x) for x in range(42, 11, -6)]
    + [(y, 12) for y in range(37, 19, -6)]
)


def trial(arc, game, offset, count):
    """Start a fresh policy after setup moves. Change only its first observation."""
    env = arc.make(game)
    obs = env.observation_space

    def press(key):
        return env.step(GameAction.ACTION6, {"x": key[0], "y": key[1]})

    for _ in range(abs(offset)):
        obs = press(LEFT if offset < 0 else RIGHT)
    frame = np.array(obs.frame[-1], copy=True)
    if count is not None:
        frame[:, 0] = 5
        frame[-count:, 0] = 14
    initial = frame.copy()
    tiles = [int(frame[p]) for p in SLOTS]
    policy = play(frame, obs.available_actions)
    direction = []
    action = next(policy, None)
    while action is not None:
        if action not in (LEFT, RIGHT) or len(direction) >= 14:
            raise ValueError("Unexpected move in lp85")
        direction.append(-1 if action == LEFT else 1)
        obs = press(action)
        if obs.levels_completed or obs.state != GameState.NOT_FINISHED:
            break
        frame = np.array(obs.frame[-1])
        if list(np.roll(tiles, sum(direction))) != [frame[p] for p in SLOTS]:
            raise ValueError("Tile motion changed")
        try:
            action = policy.send(frame)
        except StopIteration:
            break
    return initial, tiles, direction, bool(obs.levels_completed)


def record():
    with (ROOT / "results.csv").open() as f:
        rows = list(csv.DictReader(f))
    if (
        len(rows) != 25
        or sum(int(r["solved"]) for r in rows) != 183
        or any(float(r["score"]) != 100 for r in rows)
    ):
        raise ValueError("Review the public score before rendering")
    game = next(r["game"] for r in rows if r["game"].startswith("lp85-"))
    arc = arc_agi.Arcade(operation_mode=arc_agi.OperationMode.OFFLINE)
    traces = {}
    for count in (None, 51, 50):
        tests = [trial(arc, game, i, count) for i in range(-4, 5)]
        solved = sum(won for _, _, _, won in tests)
        print("First column", count or "unchanged", solved, "of 9 solved")
        for i, (image, tiles, path, won) in enumerate(tests, 1):
            green = int((image[:, 0] == 14).sum())
            if (
                tiles.index(11) != i
                or won != (green > 50)
                or path != ([-1] * i if won else [])
            ):
                raise ValueError("Review the plan or routing rule before rendering")
        traces[count] = tests
    for a, b in zip(traces[51], traces[50], strict=True):
        if np.argwhere(a[0] != b[0]).tolist() != [[13, 0]]:
            raise ValueError("Expected a single changed pixel")
    if [int((t[0][:, 0] == 14).sum()) for t in traces[None]] != [
        44,
        49,
        54,
        59,
        64,
        59,
        54,
        49,
        44,
    ]:
        raise ValueError("Unexpected meter readings")
    return traces


@lru_cache(None)
def font(size, style):
    name, index, fallback = {
        "title": ("Avenir Next", 0, "DejaVuSans-Bold"),
        "body": ("Avenir Next", 5, "DejaVuSans"),
        "mono": ("Menlo", 1, "DejaVuSansMono-Bold"),
    }[style]
    try:
        return ImageFont.truetype(
            f"/System/Library/Fonts/{name}.ttc", size, index=index
        )
    except OSError:
        return ImageFont.truetype(fallback + ".ttf", size)


def label(d, x, y, s, size=32, color=INK, style="body", anchor="lm"):
    d.text((round(x), round(y)), s, font=font(size, style), anchor=anchor, fill=color)


def smooth(x):
    x = min(1, max(0, x))
    return x * x * (3 - 2 * x)


def circle(d, x, y, r, **kwargs):
    d.ellipse((x - r, y - r, x + r, y + r), **kwargs)


def pos(x, y, r, i):
    a = i * math.pi / 10
    return x + math.sin(a) * r, y - math.cos(a) * r


def wheel(d, x, y, r, tiles, turn=0, large=False):
    # Original diagram. The gold diamond marks the only tile needed for the goal.
    if large:
        for dr in (-67, 67):
            circle(d, x, y, r + dr, outline=LINE, width=2)
        for i in range(100):
            d.line(
                [
                    pos(x, y, r + 76, i / 5),
                    pos(x, y, r + (90 if i % 5 == 0 else 81), i / 5),
                ],
                fill=DIM if i % 5 == 0 else LINE,
                width=2,
            )
        for i in range(20):
            circle(d, *pos(x, y, r - 67, i), 4, fill=DIM)
        label(d, x, y - r - 116, "TARGET", 24, GOLD, "mono", "mm")
    circle(d, x, y, r, outline=LINE, width=3)
    for i, c in enumerate(tiles):
        u, v = pos(x, y, r, i + turn)
        a = r * 0.097
        if c == 11:
            a *= 1.28
            d.polygon([(u - a, v), (u, v - a), (u + a, v), (u, v + a)], fill=GOLD)
        elif large:
            d.rounded_rectangle(
                (u - a, v - a, u + a, v + a), radius=10, fill=PALETTE[c]
            )
        else:
            circle(d, u, v, a * 0.86, fill=PALETTE[c])
    k = r * 0.148
    d.rounded_rectangle(
        (x - k, y - r - k, x + k, y - r + k),
        radius=15 if large else 5,
        outline=GOLD,
        width=5 if large else 2,
    )


def headline(d, first, second, accent=INK):
    label(d, 108, 255, first, 88, INK, "title")
    label(d, 108, 357, second, 88, accent, "title")


def copy(d, lines, y=485):
    for i, s in enumerate(lines):
        label(d, 112, y + 50 * i, s, 36, SOFT)


def hero(d, t, tests):
    tiles = tests[4][1]
    if t < 4:
        headline(d, "What does", "100% tell us?", MINT)
        copy(
            d,
            [
                "The agent cleared every public level.",
                "Can it adapt when the screen changes?",
            ],
        )
        for i, (value, name) in enumerate(
            [("25", "GAMES"), ("183", "LEVELS"), ("71 KB", "PYTHON")]
        ):
            x = 112 + 233 * i
            label(d, x, 735, value, 62, INK, "title")
            label(d, x, 802, name, 24, DIM, "mono")
        wheel(d, 1370, 572, 284, tiles, -2 + 2 * smooth(t / 3.4), True)
        label(d, 1370, 540, "100%", 106, MINT, "title", "mm")
        label(d, 1370, 628, "PUBLIC SCORE", 25, SOFT, "mono", "mm")
        return
    # Three observations of the same control, followed by the two search moves.
    steps = [smooth((t - p) / 0.66) for p in (5.1, 6.25, 7.4, 9.35, 10.45)]
    moved = sum(steps)
    n = sum(s == 1 for s in steps)
    headline(d, "Move gold to", "the target.", GOLD)
    copy(
        d,
        [
            "Three clicks reveal how the tiles shift.",
            "The agent then plans two more clicks.",
        ],
    )
    wheel(d, 1370, 572, 284, tiles, -moved, True)
    label(d, 1370, 530, str(5 - n), 120, MINT if n == 5 else INK, "title", "mm")
    label(
        d,
        1370,
        624,
        "SOLVED" if n == 5 else "SLOT TO GO" if n == 4 else "SLOTS TO GO",
        26,
        MINT if n == 5 else SOFT,
        "mono",
        "mm",
    )
    for i, p in enumerate(steps):
        x = 112 + i * 116 + (40 if i >= 3 else 0)
        color = GOLD if i < 3 else MINT
        d.rounded_rectangle(
            (x, 688, x + 98, 767), radius=12, fill=color if p == 1 else LINE
        )
        label(d, x + 49, 727, str(i + 1), 32, BG if p == 1 else INK, "mono", "mm")
        if 0 < p < 1:
            d.rectangle((x, 776, x + 98 * p, 780), fill=color)
    label(d, 112, 819, "PROBE", 25, GOLD, "mono")
    label(d, 500, 819, "PLAN", 25, MINT, "mono")


def meter(d, x, y, n, t):
    # Lay the left edge out horizontally, starting at the bottom pixel.
    for j in range(64):
        left = x + 12 * j
        d.rounded_rectangle(
            (left, y - 17, left + 8, y + 17), radius=2, fill=MINT if j < n else LINE
        )
    u = x + 12 * 50 + 4
    d.rounded_rectangle((u - 9, y - 26, u + 9, y + 26), radius=4, outline=GOLD, width=3)
    d.line((u, y + 26, u, y + 51), fill=GOLD, width=2)
    scale = smooth((t - 0.25) / 0.5)
    r = scale * 32
    if r > 1:
        d.rounded_rectangle(
            (u - r, y + 90 - r, u + r, y + 90 + r),
            radius=6,
            fill=MINT if n == 51 else DIM,
            outline=GOLD,
            width=3,
        )
        label(d, u, y + 160, "PIXEL 51", 22, GOLD, "mono", "mm")
        pulse = (t % 1.65) / 1.65
        circle(d, u, y + 90, 52 + 13 * pulse, outline=LINE, width=2)


def variants(d, t, traces):
    case = None if t < 18.5 else 51 if t < 25 else 50
    tests = traces[case]
    dt = t - (12 if case is None else 18.5 if case == 51 else 25)
    if case is None:
        headline(d, "Nine starts,", "one puzzle.")
        copy(
            d,
            [
                "We turn the ring before the agent starts.",
                "Each turn also drains the green meter.",
            ],
        )
        label(d, 112, 686, "UNEDITED METER READINGS", 25, SOFT, "mono")
    else:
        headline(
            d,
            "51 green pixels." if case == 51 else "50 green pixels.",
            "Nine solves." if case == 51 else "No first move.",
            MINT if case == 51 else CORAL,
        )
        copy(
            d,
            [
                "We set the meter in the first frame.",
                "The puzzle and controls stay the same.",
            ]
            if case == 51
            else [
                "One pixel turns gray in the first frame.",
                "The agent skips its ring solver.",
            ],
        )
        label(d, 112, 630, "LEFT EDGE   /   64 PIXELS", 23, DIM, "mono")
        meter(d, 112, 695, case, dt)
    wins = 0
    for i, (frame, tiles, path, won) in enumerate(tests):
        x, y = 1090 + 290 * (i % 3), 271 + 272 * (i // 3)
        tm = dt - 0.6 - 0.12 * i
        turn = sum(a * smooth((tm - 0.30 * k) / 0.28) for k, a in enumerate(path))
        done = tm > max(0.7, len(path) * 0.30)
        wins += int(done and won)
        wheel(d, x, y, 87, tiles, turn)
        color = (MINT if won else CORAL) if done else INK
        label(
            d,
            x,
            y,
            "OK" if done and won else "STOP" if done else str(i + 1),
            31,
            color,
            "mono",
            "mm",
        )
        n = int((frame[:, 0] == 14).sum())
        label(
            d,
            x,
            y + 118,
            f"{n} GREEN" if case is None else f"START {i + 1}",
            21,
            SOFT,
            "mono",
            "mm",
        )
    if case is None:
        label(d, 109, 788, f"{wins} / 9", 88, MINT, "title")
        label(d, 370, 796, "solved", 38, INK)
    else:
        label(d, 112, 818, "Same nine starting positions", 30, SOFT)


def finish(d, t):
    headline(d, "The search works.", "The selector is brittle.", CORAL)
    copy(
        d,
        [
            "A hand-written rule checks the first column.",
            "It calls the ring solver only above 50 green pixels.",
        ],
        495,
    )
    label(d, 112, 707, "WHAT TRANSFERRED", 24, MINT, "mono")
    label(d, 112, 766, "The solver adapted to each tile position.", 36, INK)
    label(d, 112, 849, "WHAT REMAINS UNKNOWN", 24, GOLD, "mono")
    label(d, 112, 908, "How it handles unfamiliar games.", 36, INK)
    for i, n in enumerate((51, 50)):
        y = 457 + i * 291
        x = 1160
        color = MINT if i == 0 else CORAL
        label(d, x, y, f"{n} GREEN", 27, SOFT, "mono")
        label(d, 1795, y, "9 / 9" if i == 0 else "0 / 9", 56, color, "title", "rm")
        for j in range(9):
            u = x + j * 72
            k = 26 * smooth((t - 31.2 - 0.055 * j) / 0.45)
            if k > 0:
                circle(d, u + 26, y + 100, k, fill=color)
                if i == 0:
                    d.line(
                        [(u + 14, y + 100), (u + 23, y + 109), (u + 39, y + 91)],
                        fill=BG,
                        width=5,
                    )
                else:
                    d.line((u + 14, y + 100, u + 38, y + 100), fill=BG, width=5)


def draw(t, traces):
    img = Image.new("RGB", (1920, 1080), BG)
    d = ImageDraw.Draw(img)
    boundaries = (0, 4, 12, 18.5, 25, 31, DURATION)
    scene = sum(t >= b for b in boundaries[1:-1])
    titles = (
        "PUBLIC BENCHMARK",
        "LP85   /   LEVEL 01",
        "SHIFTED STARTS",
        "CONTROLLED TEST   /   A",
        "CONTROLLED TEST   /   B",
        "GENERALIZATION",
    )
    if scene < 2:
        hero(d, t, traces[None])
    elif scene < 5:
        variants(d, t, traces)
    else:
        finish(d, t)
    fade = 1 - min(
        smooth((t - boundaries[scene]) / 0.22) if scene else 1,
        smooth((boundaries[scene + 1] - t) / 0.19) if scene < 5 else 1,
    )
    if fade:
        img = Image.blend(img, Image.new("RGB", img.size, BG), fade)
        d = ImageDraw.Draw(img)
    for j, c in enumerate((MINT, GOLD, CORAL)):
        d.rectangle((112 + 21 * j, 77, 127 + 21 * j, 92), fill=c)
    label(d, 194, 85, "ARC-HL    /    ARC-AGI-3", 28, INK, "mono")
    label(d, 1808, 85, titles[scene], 26, MINT, "mono", "rm")
    d.line((112, 143, 1808, 143), fill=LINE, width=2)
    d.line((112, 992, 1808, 992), fill=LINE, width=4)
    d.line((112, 992, 112 + 1696 * t / DURATION, 992), fill=MINT, width=4)
    for b in boundaries:
        circle(d, 112 + 1696 * b / DURATION, 992, 7, fill=MINT if b <= t else DIM)
    return img


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="Verify all 27 trials without encoding"
    )
    args = parser.parse_args()
    logging.disable(logging.INFO)
    traces = record()
    if args.check:
        return
    out = ROOT / "generalization"
    with subprocess.Popen(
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
            "1920x1080",
            "-framerate",
            str(FPS),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "16",
            "-movflags",
            "+faststart",
            str(out.with_suffix(".mp4")),
        ],
        stdin=subprocess.PIPE,
    ) as proc:
        for i in range(FPS * DURATION):
            proc.stdin.write(draw(i / FPS, traces).tobytes())
    if proc.returncode:
        raise RuntimeError("Video encoding failed")
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(out.with_suffix(".mp4")),
            "-filter_complex",
            "fps=10,scale=880:-1:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle",
            "-loop",
            "0",
            str(out.with_suffix(".gif")),
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
