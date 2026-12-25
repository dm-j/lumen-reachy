"""The one place that talks to the motors: reads the present pose, decides whether it is safe to start from, and sends the governor's output.

Nothing is sent until the governor's pose differs from where the robot already is, so an idle robot receives no commands at all.
It never enables or disables motors and never calls the daemon's own moves.
"""
from __future__ import annotations

import json
import math
import urllib.request
from dataclasses import dataclass
from typing import Callable, Mapping, Optional

from reachy_governor.aim import sdk_command
from reachy_governor.limits import Profile
from reachy_world.geometry import head_rotation

MAX_TRANSLATION_M = 0.010  # the soft motors rest about 6 mm off after waking (seen 2026-12-25); the first command closes the gap
CHANGE_RAD = 1e-4
DIVERGE_RAD = math.radians(30.0)  # commanded and present this far apart...
DIVERGE_S = 0.6  # ...for this long: something is in the way, or something else is driving


TRIM_MAX_RAD = math.radians(10.0)
TRIM_RATE_RAD_S = math.radians(10.0)
TRIM_GAIN = 4.0  # the nudge slows as it gets close: rate = gain x shortfall, up to the rate above
TRIM_DEADBAND_RAD = math.radians(0.5)


class Trim:
    """The body motor pushes only in proportion to how far it has to go, so friction and the cable leave it short of the goal.

    While the command is at rest, this adds a little past the goal until the robot reports it is there: bounded and slow enough to be harmless.
    While a move is in progress the addition is let go again (it was for the other place). `frozen` (stopped): it does not change.
    """

    def __init__(self) -> None:
        self.value = 0.0
        self._then: Optional[float] = None

    def update(self, now: float, goal: float, present: float, resting: bool, frozen: bool = False) -> float:
        dt = 0.0 if self._then is None else min(max(now - self._then, 0.0), 0.1)
        self._then = now
        if frozen:
            return self.value
        if not resting:
            self.value -= math.copysign(min(abs(self.value), TRIM_RATE_RAD_S * dt), self.value)
            return self.value
        short = _wrap(goal - present)
        if abs(short) > TRIM_DEADBAND_RAD:
            rate = max(-TRIM_RATE_RAD_S, min(TRIM_RATE_RAD_S, TRIM_GAIN * short))
            self.value = max(-TRIM_MAX_RAD, min(TRIM_MAX_RAD, self.value + rate * dt))
        return self.value


class NotReady(RuntimeError):
    pass


@dataclass(frozen=True)
class Present:
    positions: Mapping[str, float]  # governor axes, radians
    translation_m: float  # how far the head is from neutral


def read_present(mini) -> Present:
    pose = mini.get_current_head_pose()
    head_joints, antennas = mini.get_current_joint_positions()
    body = float(head_joints[0])
    yaw = math.atan2(pose[1][0], pose[0][0])
    pitch = math.asin(max(-1.0, min(1.0, -float(pose[2][0]))))
    roll = math.atan2(pose[2][1], pose[2][2])
    right, left = (float(a) for a in antennas)
    positions = {"head_yaw": _wrap(yaw - body), "head_pitch": pitch, "head_roll": roll, "body_yaw": body,
                 "antenna_left": left, "antenna_right": right}
    return Present(positions, math.sqrt(sum(float(pose[i][3]) ** 2 for i in range(3))))


def _wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def check_start(present: Present, profile: Profile) -> None:
    """Refuse to take over a robot that is not already inside the limits (asleep, for instance): moving it in would be an unchecked move."""
    bad = [f"{n} at {math.degrees(present.positions[n]):.0f} deg" for n, a in profile.limits.items()
           if not a.lo <= present.positions[n] <= a.hi]
    if present.translation_m > MAX_TRANSLATION_M:
        bad.append(f"head {present.translation_m * 1000:.0f} mm from neutral")
    if not bad and not profile.workspace_ok(present.positions):
        bad.append("head tilted past the workspace limit")
    if bad:
        raise NotReady("not in a starting posture: " + ", ".join(bad))


def daemon_status(url: str = "http://127.0.0.1:8000/api/daemon/status", timeout: float = 1.0) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.load(r)


def motor_problem(status: Mapping) -> Optional[str]:
    """Why the motors cannot be driven, from the daemon's status, or None."""
    backend = status.get("backend_status") or {}
    if status.get("state") != "running":
        return f"daemon is {status.get('state')}"
    if backend.get("error") or status.get("error"):
        return "the daemon reports a hardware error"
    mode = backend.get("motor_control_mode")
    return None if mode == "enabled" else f"motors are {mode}"


def _matrix(rows):
    import numpy

    return numpy.array(rows, dtype=float)


class MotorLink:
    def __init__(self, mini, present: Present, matrix: Callable = _matrix) -> None:
        self.mini, self._matrix = mini, matrix
        self._sent = dict(present.positions)
        self._apart_since: Optional[float] = None
        self.sends = 0

    def send(self, positions: Mapping[str, float]) -> None:
        if all(abs(positions[n] - self._sent[n]) < CHANGE_RAD for n in self._sent):
            return
        roll, pitch, yaw, body = sdk_command(positions)
        r = head_rotation(*(math.degrees(v) for v in (yaw, pitch, roll)))
        head = self._matrix([[*r[0], 0.0], [*r[1], 0.0], [*r[2], 0.0], [0.0, 0.0, 0.0, 1.0]])
        self.mini.set_target(head=head, antennas=[positions["antenna_right"], positions["antenna_left"]], body_yaw=body)
        self._sent = dict(positions)
        self.sends += 1

    def diverged(self, now: float) -> Optional[str]:
        """Whether the robot has not been following for a while. Only meaningful once something has been sent."""
        if not self.sends:
            return None
        here = read_present(self.mini).positions
        worst = max(("head_yaw", "head_pitch", "head_roll", "body_yaw"), key=lambda n: abs(_wrap(here[n] - self._sent[n])))
        if abs(_wrap(here[worst] - self._sent[worst])) <= DIVERGE_RAD:
            self._apart_since = None
            return None
        self._apart_since = self._apart_since if self._apart_since is not None else now
        return f"{worst} is not following" if now - self._apart_since >= DIVERGE_S else None
