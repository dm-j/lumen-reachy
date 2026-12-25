"""Focal length and delay from a `reachy_robot.camtest` folder. Runs on a development machine: needs numpy and Pillow.

    python tools/camera_fit.py logs/camera-YYYYmmdd-HHMMSS

Small head turns move the middle of the picture by focal_length * tan(angle). The shift is found by phase correlation of the central square.
The camera sits a few centimetres off the neck's axes, so things close by shift more than that: use a scene a metre or more away.
"""
from __future__ import annotations

import bisect
import io
import json
import math
import sys
from pathlib import Path

import numpy as np

SIDE = 640


def patch(source) -> np.ndarray:
    from PIL import Image

    img = Image.open(source).convert("L")
    w, h = img.size
    a = np.asarray(img.crop(((w - SIDE) // 2, (h - SIDE) // 2, (w + SIDE) // 2, (h + SIDE) // 2)), dtype=float)
    return (a - a.mean()) * np.outer(np.hanning(SIDE), np.hanning(SIDE))


def shift(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    """How far b is moved from a: (dx, dy, confidence 0..1)."""
    cross = np.fft.rfft2(b) * np.conj(np.fft.rfft2(a))
    corr = np.fft.irfft2(cross / (np.abs(cross) + 1e-9), s=a.shape)
    py, px = np.unravel_index(np.argmax(corr), corr.shape)

    def fine(m: float, c: float, p: float) -> float:
        d = m - 2 * c + p
        return 0.0 if d == 0 else max(-0.5, min(0.5, 0.5 * (m - p) / d))

    ny, nx = corr.shape
    dx = px + fine(corr[py, px - 1], corr[py, px], corr[py, (px + 1) % nx])
    dy = py + fine(corr[py - 1, px], corr[py, px], corr[(py + 1) % ny, px])
    return float((dx + nx / 2) % nx - nx / 2), float((dy + ny / 2) % ny - ny / 2), float(corr[py, px])


def angle(a, b) -> float:
    """Radians between the forward directions of two head rotations."""
    dot = sum(a[i][0] * b[i][0] for i in range(3))
    return math.acos(max(-1.0, min(1.0, dot)))


def pose_at(poses, t: float):
    """The noted pose nearest in time. `poses` is in time order."""
    i = bisect.bisect_left(poses, t, key=lambda p: p[0])
    near = poses[max(i - 1, 0):i + 1]
    return min(near, key=lambda p: abs(p[0] - t))[1]


def fit_focal(pairs) -> tuple[float, float]:
    """`pairs`: (angle radians, shift pixels). Returns the focal length and the typical relative disagreement."""
    f = [s / math.tan(a) for a, s in pairs]
    mid = float(np.median(f))
    return mid, float(np.median([abs(v - mid) for v in f]) / mid)


def main(folder: str) -> int:
    root = Path(folder)
    data = json.loads((root / "data.json").read_text())
    poses = data["poses"]
    images = {s["file"]: patch(io.BytesIO((root / s["file"]).read_bytes())) for s in data["shots"]}
    stills = [s for s in data["shots"] if s["kind"] == "still"]
    pairs = []
    for a, b in zip(stills, stills[1:]):
        turned = angle(pose_at(poses, a["t"]), pose_at(poses, b["t"]))
        dx, dy, sure = shift(images[a["file"]], images[b["file"]])
        print(f"{a['file']} -> {b['file']}: turned {math.degrees(turned):5.2f} deg, moved {math.hypot(dx, dy):6.1f} px (confidence {sure:.2f})")
        if turned > math.radians(2.0) and sure > 0.05:
            pairs.append((turned, math.hypot(dx, dy)))
    if len(pairs) < 3:
        print("not enough good pairs: is the scene still and detailed?")
        return 1
    focal, spread = fit_focal(pairs)
    print(f"\nfocal length {focal:.0f} px at this frame size (typical disagreement {spread:.0%}, {len(pairs)} pairs)")

    sweep = [s for s in data["shots"] if s["kind"] == "sweep"]
    moves = []
    for a, b in zip(sweep, sweep[1:]):
        dx, dy, sure = shift(images[a["file"]], images[b["file"]])
        if sure > 0.05:
            moves.append((a["t"], b["t"], math.atan(math.hypot(dx, dy) / focal)))
    if len(moves) >= 10:
        def miss(delay: float) -> float:
            return float(np.median([abs(angle(pose_at(poses, t0 - delay), pose_at(poses, t1 - delay)) - seen) for t0, t1, seen in moves]))

        best = min((d / 200 for d in range(0, 81)), key=miss)  # 0 to 400 ms in 5 ms steps
        print(f"delay from picture to 'taken' about {best * 1000:.0f} ms (misses by {math.degrees(miss(best)):.2f} deg there, "
              f"{math.degrees(miss(0.0)):.2f} at none; {len(moves)} moving pairs)")
    else:
        print("too few usable sweep pictures to estimate the delay")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
