"""How far the head is from the body at a given orientation, from a table made on a computer (tools/build_clearance.py). Pure Python.

Between grid points the answer is interpolated, less a fixed allowance, so it changes smoothly (the governor relies on that) and by no more than
`slope` metres per radian turned. That it never reads higher than the model is not a proof but a measurement: tools/check_clearance.py, 100,000 random
poses. The model is not the robot: keep a margin, and confirm on the hardware.
Covers head against upper body, rotation only (head translation is held at neutral in this design). Not the antennas.
"""
from __future__ import annotations

import json
import math
import zlib
from pathlib import Path


ALLOWANCE_M = 0.001  # taken off the interpolated value


class Clearance:
    def __init__(self, path: str | Path) -> None:
        head, _, body = Path(path).read_bytes().partition(b"\n")
        h = json.loads(head)
        if h.get("schema") != 1:
            raise ValueError("unsupported clearance table")
        self.header = h
        self.lo = tuple(h[a][0] for a in ("yaw", "pitch", "roll"))
        self.n = tuple(h[a][1] - h[a][0] + 1 for a in ("yaw", "pitch", "roll"))
        self.reach = h["reach_mm"] / 1000.0
        self._floor, self._unit = h["floor_mm"] / 1000.0, h["unit_mm"] / 1000.0
        self.slope = self.reach + self._unit * 180.0 / math.pi  # the head's reach, plus one rounding step per degree
        self._table = zlib.decompress(body)
        if len(self._table) != self.n[0] * self.n[1] * self.n[2]:
            raise ValueError("the clearance table is incomplete")

    def __call__(self, yaw: float, pitch: float, roll: float) -> float:
        """Metres, for angles in radians (yaw relative to the body). Outside the table: minus infinity, i.e. not allowed."""
        at = [math.degrees(a) - lo for a, lo in zip((yaw, pitch, roll), self.lo)]
        if not all(-1e-9 <= x <= n - 1 + 1e-9 for x, n in zip(at, self.n)):
            return -math.inf
        i, j, k = (min(max(int(x), 0), n - 2) for x, n in zip(at, self.n))
        u, v, w = (x - c for x, c in zip(at, (i, j, k)))
        value = 0.0
        for di, a in ((0, 1.0 - u), (1, u)):
            for dj, b in ((0, 1.0 - v), (1, v)):
                for dk, c in ((0, 1.0 - w), (1, w)):
                    value += a * b * c * self._table[((i + di) * self.n[1] + j + dj) * self.n[2] + k + dk]
        return self._floor + value * self._unit - ALLOWANCE_M
