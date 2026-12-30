"""Draw the SK48 level 1 solution from an offline run of the compact agent."""

import csv
import json
import logging
import subprocess
from functools import lru_cache

import arc_agi
import numpy as np
from arcengine import GameAction
from PIL import Image, ImageDraw, ImageFilter

from .animate import INK, MINT, ROOT, SOFT, label, smooth
from .golf import play

# Timings for the fourteen actions, with pauses at each pickup.
START = (
    2.6,
    3.35,
    4.1,
    5.25,
    5.98,
    6.71,
    7.44,
    9.5,
    10.9,
    11.85,
    13.1,
    15.1,
    16.55,
    18,
)
SECONDS = 22
PITCH = 160
X, Y = 203, 218
RED, GREEN, BLUE = 8, 14, 9
RGB = {RED: (249, 65, 67), GREEN: (23, 192, 113), BLUE: (47, 132, 251)}
LIGHT = {RED: "#FF8982", GREEN: "#5DE5A8", BLUE: "#86B9FF"}
PINK = (242, 73, 156)
DARK = "#10192B"
DIM = "#8796B2"


def decode(g, goal):
    """Read slider row, rod length and bead centers in six-pixel grid units."""
    row = int(np.flatnonzero(g[14:40:6, 14] == 6)[0])
    length = int(np.flatnonzero(g[14 + 6 * row, 16:47:6] == 1)[-1])
    coords = []
    for c in goal:
        ((r, x),) = np.argwhere(g[14:40:6, 14:47:6] == c)
        coords.extend((int(x), int(r)))
    return np.array([row, length, *coords])


def record():
    with (ROOT / "results.csv").open() as f:
        score = next(r for r in csv.DictReader(f) if r["game"].startswith("sk48-"))
    arcade = arc_agi.Arcade(operation_mode=arc_agi.OperationMode.OFFLINE)
    e = arcade.make(score["game"])
    obs = e.observation_space
    g = np.array(obs.frame[-1])
    goal = tuple(map(int, g[57, 30:46:6]))
    policy = play(g, tuple(obs.available_actions))
    states = [decode(g, goal)]
    actions = []
    a = next(policy)
    while len(actions) < len(START):
        actions.append(a)
        obs = e.step(GameAction.from_id(a))
        # The SDK flashes the winning arrangement before loading the next board.
        g = np.array(obs.frame[2 if obs.levels_completed else -1])
        states.append(decode(g, goal))
        if obs.levels_completed:
            break
        a = policy.send(g)
    if (
        obs.levels_completed != 1
        or len(actions) != json.loads(score["level_actions"])[0]
    ):
        raise ValueError("Expected a first-level solve matching the public scorecard")
    if goal != (RED, GREEN, BLUE) or actions != [
        1,
        1,
        1,
        4,
        4,
        4,
        4,
        3,
        2,
        2,
        4,
        3,
        1,
        4,
    ]:
        raise ValueError("Review captions for the new solution")
    for state, expected in zip(states, [0] * 7 + [1] * 4 + [2] * 3 + [3], strict=True):
        row, n, *coords = state
        if sorted(
            (x, i)
            for i, (x, y) in enumerate(zip(coords[::2], coords[1::2]))
            if y == row and x <= n
        ) != [(n - expected + 1 + i, i) for i in range(expected)]:
            raise ValueError("Unexpected bead order")
    print(score["game"], "level 1 solved", actions, flush=True)
    return states, actions, goal


def rect(d, x, y, w, h, r, fill, edge=None, width=1):
    d.rounded_rectangle(
        (x - w / 2, y - h / 2, x + w / 2, y + h / 2),
        radius=r,
        fill=fill,
        outline=edge,
        width=width,
    )


def stamp(img, sprite, x, y):
    img.paste(
        sprite, (round(x - sprite.width / 2), round(y - sprite.height / 2)), sprite
    )


@lru_cache(None)
def shadow(w, h, r, blur, alpha):
    m = Image.new("L", (w + blur * 6, h + blur * 6))
    rect(ImageDraw.Draw(m), m.width / 2, m.height / 2, w, h, r, alpha)
    s = Image.new("RGBA", m.size, (8, 15, 33))
    s.putalpha(m.filter(ImageFilter.GaussianBlur(blur)))
    return s


@lru_cache(None)
def bead(c, size):
    """Shade a rounded, lathe-turned bead with a pair of recessed edge grooves."""
    y, x = np.mgrid[-1 : 1 : complex(size), -1 : 1 : complex(size)]
    u = np.abs(x)
    end = np.clip((u - 0.60) / 0.29, 0, 1)
    radius = 0.96 - 0.07 * x * x - 0.19 * end**3
    v = y / radius
    z = np.sqrt(np.maximum(0, 1 - v * v))
    light = 0.46 + 0.48 * z - 0.23 * v - 0.09 * x - 0.25 * end**3
    light += 0.13 * np.exp(-(((v - 0.84) / 0.10) ** 2))
    light -= 0.22 * np.exp(-(((u - 0.7) / 0.02) ** 2))
    glare = 0.42 * np.exp(-(((v + 0.54) / 0.12) ** 2) - (x / 0.72) ** 6)
    glare += 0.32 * np.exp(-(((u - 0.75) / 0.032) ** 2) - (v / 0.75) ** 6)
    glare += 0.13 * np.exp(-(((v + 0.81) / 0.04) ** 2))
    color = np.array(RGB[c]) * light[..., None]
    color += (255 - color) * glare[..., None]
    edge = np.minimum(0.88 - u, radius - np.abs(y))
    alpha = np.clip(edge * size * 0.5 + 0.5, 0, 1)
    return Image.fromarray(
        np.dstack((color, 255 * alpha)).clip(0, 255).astype(np.uint8)
    )


def metal(d, left, right, y, r):
    for j in range(-r, r + 1):
        a = j / r
        b = int(161 - 63 * a + 57 * np.cos(5 * a) + 27 * np.cos(8 * a))
        color = tuple(max(0, min(255, b + delta)) for delta in (-16, -6, 6))
        d.line((left, y + j, right, y + j), fill=color)


def arrow(d, x, y, a, color, k=1):
    dx, dy = {1: (0, -1), 2: (0, 1), 3: (-1, 0), 4: (1, 0)}[a]

    def p(f, s):
        return x + k * (f * dx - s * dy), y + k * (f * dy + s * dx)

    d.polygon(
        [
            p(-15, -3),
            p(3, -3),
            p(-4, -10),
            p(0, -14),
            p(15, 0),
            p(0, 14),
            p(-4, 10),
            p(3, 3),
            p(-15, 3),
        ],
        fill=color,
    )


@lru_cache(None)
def base():
    # Fixed camera. One grid step in the SDK is one pitch on the drawing.
    img = Image.new("RGB", (1920, 1080), DARK)
    d = ImageDraw.Draw(img)
    rect(d, 603, 549, 1068, 916, 64, "#080F1C")
    rect(d, 603, 542, 1068, 906, 64, "#ABA899")
    rect(d, 603, 532, 1068, 906, 64, "#E4E1D4", "#FFFFF9", 4)
    rect(d, 603, 535, 984, 818, 35, "#F9F9EE")
    rect(d, 603, 531, 984, 818, 35, "#C0BEB5")
    rect(d, 603, 535, 980, 810, 34, "#F4F2E8")
    for j in range(1, 6):
        for i in range(5):
            x, y = X + j * PITCH, Y + i * PITCH
            rect(d, x, y + 4, 143, 143, 26, "#FFFFF9")
            rect(d, x, y, 143, 143, 26, "#CACAC1")
            rect(d, x, y + 2, 141, 139, 25, "#E5E5DC")
            rect(d, x, y, 13, 13, 6, "#C1C4BB")
    for x in (111, 1095):
        for y in (119, 945):
            rect(d, x, y, 24, 24, 12, "#999D98")
            rect(d, x, y - 2, 20, 20, 10, "#C8CBC5")
            d.line((x - 5, y + 4, x + 5, y - 6), fill="#797F7C", width=3)
    # The vertical guide and its five stops.
    rect(d, X, 538, 116, 774, 40, "#B4B9BA")
    rect(d, X, 538, 106, 767, 38, "#202B3D")
    rect(d, X, 538, 46, 724, 22, "#111925")
    for i in range(5):
        rect(d, X, Y + i * PITCH, 29, 29, 15, "#435065")
        rect(d, X - 39, Y + i * PITCH, 10, 4, 2, "#A0ADB7")
        rect(d, X + 39, Y + i * PITCH, 10, 4, 2, "#A0ADB7")
    label(d, 1210, 115, "ARC-AGI-3   /   SK48   /   LEVEL 01", 25, MINT, "mono")
    label(d, 1206, 204, "Thread the beads", 68, INK, "title")
    label(d, 1210, 302, "TARGET ORDER", 24, DIM, "mono")
    metal(d, 1278, 1776, 397, 10)
    rect(d, 1252, 397, 70, 78, 18, PINK)
    rect(d, 1252, 397, 36, 36, 18, "#B6296A")
    rect(d, 1252, 397, 17, 17, 8, "#FFBCD9")
    for i, c in enumerate((RED, GREEN, BLUE)):
        x = 1372 + 150 * i
        stamp(img, bead(c, 94), x, 397)
        label(d, x, 480, ("RED", "GREEN", "BLUE")[i], 22, LIGHT[c], "mono", "mm")
    for y in (544, 786):
        d.line((1210, y, 1840, y), fill="#34415A", width=2)
    return img


def message(i):
    if not i:
        return (
            "Match the pattern",
            "Slide the pink handle up or down.\nExtend the rod to pick up a bead.",
        )
    if i <= 3:
        return "Line up with red", "Move the handle up three rows."
    if i <= 7:
        return "Thread red", "Extend the rod to the far edge."
    if i == 8:
        return "Pull red back", "Leave the last column clear."
    if i <= 10:
        return "Pass blue", "Move down to green first."
    if i == 11:
        return "Thread green", "Green goes after red."
    if i == 12:
        return "Make one more gap", "Pull both beads back together."
    if i == 13:
        return "Line up with blue", "Move both beads up one row."
    return "Thread blue", "Complete the target order."


def draw(t, states, actions, goal):
    img = base().copy()
    d = ImageDraw.Draw(img)
    i = sum(t >= s for s in START)
    dt = t - START[i - 1] if i else 0
    f = smooth(dt / 0.52) if i else 1
    a = states[max(0, i - 1)]
    b = states[i]
    row, n, *xy = a + (b - a) * f
    y = round(Y + PITCH * row)
    tip = round(X + PITCH * n + 66)
    done = i == len(actions) and dt > 0.62
    # The rod slides behind the beads. Its right end emerges on a pickup.
    rect(d, (tip + X) / 2, y + 14, tip - X, 33, 15, "#B4B6AD")
    metal(d, X, tip - 3, y, 17)
    rect(d, tip - 4, y, 11, 34, 5, "#556473")
    rect(d, tip - 4, y - 4, 9, 17, 4, "#BDCAD0")
    stamp(img, shadow(144, 133, 31, 10, 104), X + 3, y + 14)
    rect(d, X, y + 6, 148, 137, 30, "#A71F5D")
    rect(d, X, y - 3, 148, 134, 30, PINK, "#FF9DCF", 4)
    rect(d, X, y, 90, 90, 45, "#A51F59")
    rect(d, X, y + 3, 78, 78, 39, "#FF98C9")
    rect(d, X, y + 1, 54, 54, 27, "#D93883")
    if i and not done:
        arrow(d, X, y, actions[i - 1], INK, 1.32)
    else:
        rect(d, X, y, 26, 26, 13, INK)
    held = 0
    for j, c in enumerate(goal):
        col, r = xy[j * 2 : j * 2 + 2]
        u, v = round(X + PITCH * col), round(Y + PITCH * r)
        attached = abs(row - r) < 0.01 and col <= n + 0.01
        held += int(attached)
        stamp(img, shadow(104, 112, 32, 9, 92), u + 3, v + 13)
        stamp(img, bead(c, 126), u, v)
        if attached:
            # A tiny latch lights up on the actual bead and on the pattern.
            rect(d, u, v + 7, 32, 32, 16, "#10192B")
            rect(d, u, v + 7, 17, 17, 8, "#FFFFFF")
            p = 1372 + 150 * j
            rect(d, p, 397, 26, 26, 13, DARK)
            d.line([(p - 7, 397), (p - 2, 402), (p + 7, 392)], fill=INK, width=4)
            if (
                i
                and col == n
                and a[1] < b[1]
                and 0.5 < dt < 1.25
                and a[2 + 2 * j] > a[1]
            ):
                r = 69 + 17 * smooth((dt - 0.5) / 0.75)
                rect(
                    d,
                    u,
                    v,
                    r * 2,
                    r * 2,
                    32,
                    None,
                    RGB[c],
                    max(1, round(5 * (1 - (dt - 0.5) / 0.75))),
                )
    label(d, 1840, 302, f"{held} / 3", 27, MINT if held == 3 else INK, "mono", "rm")
    title, body = message(i)
    if done:
        title, body = "Level solved", "Red, green, blue. All three match."
        rect(d, 603, 849, 540, 97, 49, DARK)
        label(d, 603, 849, "SOLVED IN 14 MOVES", 34, MINT, "mono", "mm")
    label(d, 1208, 621, title, 51, MINT if done else INK, "title")
    for j, line in enumerate(body.splitlines()):
        label(d, 1210, 696 + 42 * j, line, 32, SOFT)
    label(d, 1210, 837, "golf.py   /   MOVES", 24, DIM, "mono")
    label(d, 1840, 837, f"{i:02d} / 14", 26, INK, "mono", "rm")
    for j, key in enumerate(actions):
        x = 1230 + j * 45
        active = j == i - 1 and not done
        color = MINT if j < i else "#2B374C"
        yy = 918 + (6 if active and dt < 0.28 else 0)
        rect(d, x, yy, 40, 64, 9, "#FF85BC" if active else color)
        arrow(d, x, yy, key, DARK if j < i else "#90A1BD", 0.95)
    return img


def main():
    logging.disable(logging.INFO)
    trace = record()
    video = ROOT / "sk48.mp4"
    fps = 30
    cmd = ["ffmpeg", "-loglevel", "error", "-y"]
    raw = [
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-s",
        "1920x1080",
        "-pix_fmt",
        "rgb24",
        "-r",
        str(fps),
        "-i",
        "-",
    ]
    codec = [
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "16",
        "-movflags",
        "+faststart",
    ]
    with subprocess.Popen(
        cmd + raw + codec + [str(video)], stdin=subprocess.PIPE
    ) as proc:
        for frame in range(fps * SECONDS):
            proc.stdin.write(draw(frame / fps, *trace).tobytes())
    if proc.returncode:
        raise RuntimeError("Video encoding failed")
    filters = (
        "fps=15,scale=960:-1:flags=lanczos,split[a][b];"
        "[a]palettegen=stats_mode=diff[p];"
        "[b][p]paletteuse=dither=bayer:bayer_scale=3:diff_mode=rectangle"
    )
    subprocess.run(
        cmd
        + [
            "-i",
            str(video),
            "-filter_complex",
            filters,
            "-loop",
            "0",
            str(video.with_suffix(".gif")),
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
