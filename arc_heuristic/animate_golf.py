"""Render the golf.py search on ARC training puzzle 67e8384a as a silent MP4.

python3 -m arc_heuristic.animate_golf PATH/TO/data/training
Requires NumPy, Pillow, ffmpeg, and either macOS system fonts or DejaVu.
"""

import argparse
import json
import math
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import golf

ROOT = Path(__file__).parent
TASK = "67e8384a"
WIDTH, HEIGHT, FPS = 1920, 1080, 30
S = WIDTH / 1600
TIMES = (0, 4.5, 14.5, 18.5, 26.5, 32)
INK = "#101420"
WHITE = "#F7F6EC"
SOFT = "#B4BED1"
MINT = "#76F2C6"
RED = "#FF8879"
LINE = "#343D50"
COLORS = (
    "#242C40",
    "#467AFF",
    "#FF554E",
    "#36CC89",
    "#FFDA4D",
    "#98A3B8",
    "#E46CD7",
    "#FF914D",
    "#4DDBFC",
    "#AD415E",
)
STOPS = {
    8: "Stack copies diagonally",
    13: "Repeat the grid",
    63: "Double each cell",
    69: "Mirror right, then down",
}


def record(directory):
    """Use the solver's ordered candidates. Test labels go only to the scorer."""
    task = json.loads((directory / f"{TASK}.json").read_text())
    demos = [(np.array(e["input"]), np.array(e["output"])) for e in task["train"]]
    query = np.array(task["test"][0]["input"])
    samples = {}
    for i, candidate in enumerate(golf.Ft(demos), 1):
        fits = True
        for x, target in demos:
            output = candidate(x)
            if i in STOPS and i not in samples:
                samples[i] = output
            if not np.array_equal(output, target):
                fits = False
                break
        if fits:
            pred = candidate(query)
            if pred is not None:
                break
    else:
        raise ValueError("The solver did not find a rule")
    if i != 69 or samples.keys() != STOPS.keys() or len(demos) != 4:
        raise ValueError("Search changed. Review the selected frames.")
    for x, y in [*demos, (query, pred)]:
        if not np.array_equal(np.pad(x, ((0, 3), (0, 3)), mode="symmetric"), y):
            raise ValueError("Winning rule changed")
    # Re-run play() on the whole split to build the closing mosaic and score.
    gallery = []
    count = 0
    for file in sorted(directory.glob("*.json")):
        puzzle = json.loads(file.read_text())
        for k, t in enumerate(puzzle["test"]):
            guess = golf.play(puzzle["train"], t["input"])
            if guess != t["output"]:
                raise ValueError(f"Incorrect prediction on {file.stem}, query {k}")
            if file.stem == TASK and not np.array_equal(pred, guess):
                raise ValueError("Trace differs from play()")
            if k == 0:
                gallery.append(guess)
            count += 1
    if (len(gallery), count) != (400, 416):
        raise ValueError("Expected the ARC-AGI-1 training split")
    print(f"Verified {len(gallery)} puzzles and {count} grids", flush=True)
    return demos, query, samples, pred, gallery, count


def ease(x):
    x = min(1, max(0, x))
    return x * x * (3 - 2 * x)


def px(x):
    return round(S * x)


def box(*xy):
    return tuple(map(px, xy))


@lru_cache(None)
def font(size, face):
    name, index, fallback = {
        "bold": ("HelveticaNeue", 1, "DejaVuSans-Bold"),
        "body": ("HelveticaNeue", 0, "DejaVuSans"),
        "mono": ("Menlo", 0, "DejaVuSansMono"),
        "label": ("Menlo", 1, "DejaVuSansMono-Bold"),
    }[face]
    try:
        return ImageFont.truetype(
            f"/System/Library/Fonts/{name}.ttc", px(size), index=index
        )
    except OSError:
        return ImageFont.truetype(fallback + ".ttf", px(size))


def text(d, x, y, value, size=22, color=WHITE, face="label", anchor="mm"):
    d.text(box(x, y), value, fill=color, font=font(size, face), anchor=anchor)


def line(d, coords, color=LINE, width=2):
    d.line(box(*coords), fill=color, width=px(width), joint="curve")


def rect(d, x, y, w, h, color, r=0):
    if w > 0 and h > 0:
        d.rounded_rectangle(box(x, y, x + w, y + h), px(r), fill=color)


def arrow(d, x, y, vertical=False, color=SOFT):
    def stroke(*points):
        coords = []
        for a, b in points:
            coords.extend([x + b, y + a] if vertical else [x + a, y + b])
        line(d, coords, color, 3)

    stroke((-20, 0), (20, 0))
    stroke((9, -11), (20, 0), (9, 11))


def tile(d, x, y, step, value, scale=1):
    side = (step - max(2, step * 0.052)) * scale
    rect(d, x - side / 2, y - side / 2, side, side, COLORS[value], min(6, side * 0.08))


def grid(d, a, x, y, step, age=1, mismatch=None, scan=0):
    for (r, c), v in np.ndenumerate(a):
        cx, cy = x + (c + 0.5) * step, y + (r + 0.5) * step
        scale = ease((age - 0.033 * (r + c)) / 0.32)
        tile(d, cx, cy, step, v, scale)
        if mismatch is not None and mismatch[r, c] and scan > c + 0.5:
            radius = 12 * ease((scan - c - 0.5) * 3)
            if radius > 1:
                rect(d, cx - radius, cy - radius, 2 * radius, 2 * radius, INK, radius)
                s = radius * 0.43
                for sign in [-1, 1]:
                    line(d, (cx - s, cy - sign * s, cx + s, cy + sign * s), WHITE, 2.3)


def fold(d, a, x, y, pitch, progress, vertical):
    """Project a copy rotating around its shared edge with the original."""
    if progress <= 0:
        return
    angle = math.pi * progress
    if progress >= 1:
        dest = (x, y + 3 * pitch) if vertical else (x + 3 * pitch, y)
        grid(d, a, *dest, pitch)
        return
    for (row, col), value in np.ndenumerate(a):
        corners = []
        gap = max(1 / pitch, 0.026)
        for u, v in [(gap, gap), (1 - gap, gap), (1 - gap, 1 - gap), (gap, 1 - gap)]:
            i, j = row + v, col + u
            distance, along = (i, j) if vertical else (j, i)
            z = distance * math.sin(angle)
            across = 3 - distance * math.cos(angle) / (1 - 0.054 * z)
            mid = 3 if vertical else 1.5
            along = mid + (along - mid) / (1 - 0.054 * z)
            a1, a2 = (along, across) if vertical else (across, along)
            corners.append(box(x + a1 * pitch, y + a2 * pitch))
        d.polygon(corners, fill=COLORS[value], outline=INK)


def reflect(d, a, x, y, step, t, speed=1):
    for row in range(6):
        for col in range(6):
            tile(d, x + (col + 0.5) * step, y + (row + 0.5) * step, step, 0)
    grid(d, a[:3, :3], x, y, step, t * speed + 0.05)
    p, q = ease((t * speed - 0.56) / 0.84), ease((t * speed - 1.66) / 0.84)
    fold(d, a[:3, 3:], x, y, step, p, False)
    fold(d, a[3:, :], x, y, step, q, True)
    if 0 < p < 1:
        line(d, (x + 3 * step, y - 9, x + 3 * step, y + 3 * step + 9), WHITE, 2.5)
    if 0 < q < 1:
        line(d, (x - 9, y + 3 * step, x + 6 * step + 9, y + 3 * step), WHITE, 2.5)


def backdrop():
    image = Image.new("RGB", (WIDTH, HEIGHT), INK)
    d = ImageDraw.Draw(image)
    for x in range(0, 1600, 24):
        for y in range(108, 810, 24):
            rect(d, x, y, 1.3, 1.3, "#293044")
    for j, color in enumerate([MINT, COLORS[4], COLORS[1], MINT]):
        rect(d, 66 + j % 2 * 17, 36 + j // 2 * 17, 14, 14, color, 2)
    text(d, 114, 50, "golf.py", 27, WHITE, "label", "lm")
    text(d, 262, 50, "ARC-AGI-1", 22, SOFT, "mono", "lm")
    line(d, (240, 38, 240, 64), LINE)
    line(d, (66, 98, 1534, 98), LINE, 1)
    return image


def mosaic(gallery):
    unit = px(32)
    result = Image.new("RGB", (20 * unit, 20 * unit), INK)
    palette = (
        np.array([bytes.fromhex(c[1:]) for c in COLORS], dtype="S3")
        .view("uint8")
        .reshape(10, 3)
    )
    for i, entry in enumerate(gallery):
        thumb = Image.fromarray(palette[entry])
        factor = (unit - 4) / max(thumb.size)
        w, h = [max(1, round(v * factor)) for v in thumb.size]
        x, y = (i % 20) * unit, (i // 20) * unit
        result.paste(
            thumb.resize((w, h), Image.Resampling.NEAREST),
            (x + (unit - w) // 2, y + (unit - h) // 2),
        )
    return result


def examples(d, t, demos, solved):
    title = (
        "One rule fits all four examples."
        if solved
        else "How does a 3 × 3 grid become 6 × 6?"
    )
    text(d, 800, 171, title, 55, WHITE, "bold")
    for i, (a, b) in enumerate(demos):
        age = t - 0.16 * i
        x = 251 + 366 * i
        grid(d, a, x - 66, 259, 44, age + 0.36)
        arrow(d, x, 441, True, MINT if solved else SOFT)
        if solved:
            reflect(d, b, x - 126, 493, 42, age, 1.12)
        else:
            grid(d, b, x - 126, 493, 42, age - 0.32)
        done = solved and age > 2.25
        label = f"{i + 1:02}   MATCH" if done else f"EXAMPLE  {i + 1:02}"
        text(d, x, 791, label, 20, MINT if done else SOFT)


def search(d, t, demos, samples):
    src, target = demos[0]
    idx = min(3, int(t / 2.5))
    age = t - idx * 2.5
    keys = list(samples)
    key = keys[idx]
    a = samples[key]
    error = a != target
    n = int(error.sum())
    scan = 7 * ease((age - 0.54) / 0.78)
    text(d, 800, 174, STOPS[key], 55, WHITE, "bold")
    for x, title in [(280, "INPUT"), (800, "CANDIDATE"), (1320, "TARGET")]:
        text(d, x, 275, title, 21, SOFT)
    grid(d, src, 160, 394, 80)
    arrow(d, 510, 514)
    grid(d, a, 608, 322, 64, age + 0.09, error, scan)
    grid(d, target, 1128, 322, 64)
    if 0 < scan < 6:
        pos = 608 + 64 * scan
        line(d, (pos, 312, pos, 716), WHITE, 2.5)
    color = RED if n else MINT
    if age > 1.22:
        text(d, 1060, 507, "≠" if n else "=", 58, color)
        caption = f"{n} cells differ" if n else "All 36 cells match"
        text(d, 800, 766, caption, 32, color, "bold")
    else:
        text(d, 800, 766, "Checking example 01", 26, SOFT, "body")
    prev = keys[idx - 1] if idx else 0
    current = round(prev + (key - prev) * ease(age / 0.45))
    text(d, 69, 759, f"RULE  {current:02}", 23, MINT, "label", "lm")
    for i in range(69):
        rect(d, 71 + 5.7 * i, 786, 3.3, 12, MINT if i < current else LINE, 1)
    text(d, 1530, 769, "Selected attempts", 21, SOFT, "mono", "rm")


def test(d, t, query, pred):
    if t < 1.42:
        title = "Start with the new input."
    elif t < 3.42:
        title = "Mirror it to the right."
    elif t < 5.08:
        title = "Mirror both halves down."
    else:
        title = "Check the prediction." if t < 6.35 else "All 36 cells match."
    text(d, 800, 175, title, 55, MINT if t >= 6.35 else WHITE, "bold")
    text(d, 408, 283, "TEST INPUT", 22, SOFT)
    text(d, 1088, 283, "PREDICTION", 22, SOFT)
    grid(d, query, 246, 394, 108, t + 0.15)
    arrow(d, 709, 555, False, MINT)
    x, y, step = 854, 322, 78
    reflect(d, pred, x, y, step, t - 0.43, 0.55)
    if t >= 5.08:
        p = ease((t - 5.08) / 1.27)
        if p < 1:
            line(d, (x - 10, y + 468 * p, x + 478, y + 468 * p), MINT, 4)
        for r in range(min(6, int(p * 6))):
            cy = y + (r + 0.5) * step
            line(d, (1354, cy, 1361, cy + 7, 1377, cy - 10), MINT, 4)


def finale(image, d, t, sheet, total):
    n = round(400 * ease(t / 3))
    unit = sheet.width // 20
    rows, extra = divmod(n, 20)
    x, y = px(864), px(139)
    if rows:
        image.paste(sheet.crop((0, 0, sheet.width, rows * unit)), (x, y))
    if extra:
        image.paste(
            sheet.crop((0, rows * unit, extra * unit, (rows + 1) * unit)),
            (x, y + rows * unit),
        )
    text(d, 112, 272, "ARC-AGI-1   /   TRAINING SET", 23, MINT, "label", "lm")
    text(d, 100, 407, f"{n} / 400", 128, WHITE, "bold", "lm")
    text(d, 110, 520, "puzzles solved", 52, WHITE, "bold", "lm")
    if n == 400:
        text(
            d,
            112,
            626,
            f"{total} of {total} test grids matched exactly.",
            30,
            MINT,
            "body",
            "lm",
        )
    text(d, 112, 718, "Rules tuned on this training set.", 24, SOFT, "body", "lm")


def frame(t, trace, bg, sheet):
    demos, query, samples, pred, _, count = trace
    part = sum(t >= cut for cut in TIMES[1:-1])
    age = t - TIMES[part]
    image = bg.copy()
    d = ImageDraw.Draw(image)
    if part in (0, 2):
        examples(d, age, demos, part == 2)
    elif part == 1:
        search(d, age, demos, samples)
    elif part == 3:
        test(d, age, query, pred)
    else:
        finale(image, d, age, sheet, count)
    fade = min(
        ease(age / 0.22) if part else 1,
        ease((TIMES[part + 1] - t) / 0.22) if part < 4 else 1,
    )
    if fade < 1:
        image = Image.blend(bg, image, fade)
        d = ImageDraw.Draw(image)
    label = f"TRAINING   /   {TASK}" if part < 4 else "TRAINING   /   ALL PUZZLES"
    text(d, 1534, 51, label, 21, SOFT, "mono", "rm")
    for i, name in enumerate(
        ["Examples", "Rule search", "Validation", "Test input", "Full run"]
    ):
        x = 66 + i * 297
        color = MINT if part == i else SOFT
        rect(d, x, 828, 280, 3, LINE)
        rect(
            d,
            x,
            828,
            280 * min(1, max(0, (t - TIMES[i]) / (TIMES[i + 1] - TIMES[i]))),
            3,
            MINT,
        )
        text(
            d,
            x,
            865,
            f"0{i + 1}  {name}",
            19,
            color,
            "label" if part == i else "mono",
            "lm",
        )
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training_dir", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "golf.mp4")
    parser.add_argument(
        "--preview", type=Path, help="Write a contact sheet instead of video"
    )
    args = parser.parse_args()
    trace = record(args.training_dir)
    bg, sheet = backdrop(), mosaic(trace[4])
    if args.preview:
        contact = Image.new("RGB", (1440, 2025))
        for i, t in enumerate([3, 6.3, 8.7, 11.5, 13.8, 17.8, 20.6, 22.6, 25.4, 31]):
            image = frame(t, trace, bg, sheet)
            contact.paste(image.resize((720, 405)), (i % 2 * 720, i // 2 * 405))
        contact.save(args.preview)
        return
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{WIDTH}x{HEIGHT}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(args.output),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
        for i in range(TIMES[-1] * FPS):
            encoder.stdin.write(frame(i / FPS, trace, bg, sheet).tobytes())
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("Video encoding failed")


if __name__ == "__main__":
    main()
