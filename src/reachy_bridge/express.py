"""Play Pollen's recorded emotions THROUGH the governor, so the same limits and collision table apply as to everything else.

A recording is `{"time": [...], "set_target_data": [{"head": 4x4, "antennas": [right, left], "body_yaw": rad}]}`. The head's sliding and lifting
is dropped (only rotation is governed) and targets outside our limits are clamped. A recording faster than the axes allow is played more slowly,
up to twice as long, so that its shape survives. The body turns relative to where it was facing, and everything returns there afterwards.
The recordings' sound effects are not played (operator, 2026-12-25): they would get in the way of speaking and listening.
"""
from __future__ import annotations

import bisect
import json
import math
import random
import re
from pathlib import Path
from typing import Optional

AXES = ("head_yaw", "head_pitch", "head_roll", "body_yaw", "antenna_left", "antenna_right")
SLOWEST = 2.0
SETTLE_S = 3.0  # give up waiting to get back after this long


class Recording:
    def __init__(self, data: dict) -> None:
        t0 = data["time"][0]
        self.times = [t - t0 for t in data["time"]]
        self.frames = []
        for f in data["set_target_data"]:
            m, body = f["head"], float(f.get("body_yaw", 0.0))
            yaw = math.atan2(m[1][0], m[0][0]) - body
            right, left = (float(a) for a in f["antennas"])
            self.frames.append({"head_yaw": math.atan2(math.sin(yaw), math.cos(yaw)), "head_pitch": math.asin(max(-1.0, min(1.0, -m[2][0]))),
                                "head_roll": math.atan2(m[2][1], m[2][2]), "body_yaw": body, "antenna_left": left, "antenna_right": right})
        self.duration = self.times[-1]

    def at(self, t: float) -> dict[str, float]:
        i = bisect.bisect_right(self.times, t)
        if i <= 0 or i >= len(self.frames):
            return self.frames[0 if i <= 0 else -1]
        a, b = self.times[i - 1], self.times[i]
        k = (t - a) / (b - a) if b > a else 0.0
        return {n: self.frames[i - 1][n] * (1 - k) + self.frames[i][n] * k for n in AXES}

    def stretch(self, speed_limit) -> float:
        """How many times longer to take so that nearly all of it is within reach (`speed_limit(axis)` in rad/s)."""
        need = 1.0
        for name in AXES:
            speeds = sorted(abs(self.at(t + 0.1)[name] - self.at(t)[name]) / 0.1 for t in (i * 0.05 for i in range(int(self.duration / 0.05))))
            if speeds:
                need = max(need, speeds[int(0.95 * (len(speeds) - 1))] / speed_limit(name))
        return min(need, SLOWEST)


class Library:
    def __init__(self, folder: Path) -> None:
        self.folder = Path(folder)
        self.names = sorted(p.stem for p in self.folder.glob("*.json"))
        # What may be asked for: each recording, and its name without the number ("yes" for one of yes1, yes2...).
        self.offered = sorted(set(self.names) | {n.rstrip("0123456789") for n in self.names})

    @classmethod
    def installed(cls) -> Optional["Library"]:
        """Pollen's emotions as the robot downloaded them, or None."""
        root = Path.home() / ".cache/huggingface/hub/datasets--pollen-robotics--reachy-mini-emotions-library/snapshots"
        found = sorted(root.glob("*/"), key=lambda p: p.stat().st_mtime) if root.exists() else []
        return cls(found[-1]) if found else None

    def load(self, name: str) -> Optional[Recording]:
        """By exact name, or one at random of its numbered variants ("yes" finds "yes1")."""
        choices = [name] if name in self.names else [n for n in self.names if re.fullmatch(re.escape(name) + r"\d+", n)]
        if not choices:
            return None
        chosen = random.choice(choices)
        return Recording(json.loads((self.folder / f"{chosen}.json").read_text(encoding="utf-8")))


class Player:
    def __init__(self, governor, recording: Recording) -> None:
        self.governor, self.recording = governor, recording
        self.slow = recording.stretch(governor.speed_limit)
        self.base = {n: governor.positions[n] for n in AXES}
        self._start: Optional[float] = None

    def update(self, now: float) -> str:
        g = self.governor
        if g.tripped:
            return "stopped"
        self._start = now if self._start is None else self._start
        t = (now - self._start) / self.slow
        if t < self.recording.duration:
            frame = dict(self.recording.at(t))
            frame["body_yaw"] += self.base["body_yaw"]
            g.set_targets(frame, now)
            return "moving"
        g.set_targets(self.base, now)
        back = all(abs(g.positions[n] - self.base[n]) < math.radians(1.0) and abs(g.velocities[n]) < math.radians(3.0) for n in AXES)
        return "done" if back or (t - self.recording.duration) * self.slow > SETTLE_S else "moving"
