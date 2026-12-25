"""Every movement the live robot makes, for working out how the mechanism behaves (docs/motion-characterisation.md).

One row per control tick while something is changing: for each axis, what was sent and what the motors report, in degrees. Joint angles only:
no sound, pictures or names.
"""
from __future__ import annotations

import csv
import math
from typing import Mapping

CHANGE_DEG = 0.05
TAIL_S = 1.0  # keep writing this long after the last change, to catch the motors settling


class MoveLog:
    def __init__(self, stream, profile: str) -> None:
        self.stream, self.profile = stream, profile
        self._writer = csv.writer(stream)
        self._axes: list[str] = []
        self._last: list[float] = []
        self._until = 0.0

    def record(self, now: float, sent: Mapping[str, float], present: Mapping[str, float]) -> None:
        if not self._axes:
            self._axes = sorted(n for n in sent if n in present)
            self._writer.writerow(["t", "profile"] + [f"{kind}_{n}" for n in self._axes for kind in ("sent", "present")])
        values = [math.degrees(v) for n in self._axes for v in (sent[n], present[n])]
        if not self._last or any(abs(a - b) > CHANGE_DEG for a, b in zip(values, self._last)):
            self._until, self._last = now + TAIL_S, values
        if now <= self._until:
            self._writer.writerow([f"{now:.3f}", self.profile] + [f"{v:.3f}" for v in values])
