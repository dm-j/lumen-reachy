""""Look there": from a bearing to a safe posture, the way to it, and an honest answer about what was achieved.

The target need not be centred, only in view: the camera sees much wider than the head need turn. Turning the body costs no clearance (the body and
head turn together), so large turns go to the body and the head's own turn stays small. Nothing here moves a motor: it sets governor targets.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Optional

from reachy_world.geometry import Camera, bearing_to_pixel, head_rotation
from reachy_world.memory import angle_between

from .clearance import Clearance
from .governor import Governor

GLANCE_DEG = 20.0  # turns this small are the head's alone
CENTRED_DEG = 3.0
EDGE = 0.08  # of the picture: nearer the edge than this does not count as in view
SPARE_M = 0.001  # plan this much further out than the governor will allow, so the plan can be reached
_AXES = ("body_yaw", "head_yaw", "head_pitch", "head_roll")


@dataclass(frozen=True)
class Plan:
    pose: Mapping[str, float]  # radians
    verdict: str  # "centred" | "in_view" | "out_of_reach"


def _wrap(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0


def _clip(x: float, lo: float, hi: float) -> float:
    return min(max(x, lo), hi)


def judge(camera: Camera, body_yaw: float, head_yaw: float, pitch: float, az: float, el: float) -> str:
    """What a posture (degrees) achieves for a bearing."""
    yaw = body_yaw + head_yaw
    if angle_between(yaw, -pitch, az, el) <= CENTRED_DEG:
        return "centred"
    at = bearing_to_pixel(camera, head_rotation(yaw, pitch), az, el)
    if at and all(EDGE * size <= x <= (1 - EDGE) * size for x, size in zip(at, (camera.width, camera.height))):
        return "in_view"
    return "out_of_reach"


def plan(governor: Governor, table: Clearance, camera: Camera, az: float, el: float, margin_m: float = 0.003) -> Plan:
    """The posture to aim for. `az`, `el`: degrees from the base (az positive left, el positive up)."""
    az = _wrap(az)
    lim = {n: tuple(map(math.degrees, governor.usable(n))) for n in _AXES}
    body_now = math.degrees(governor.positions["body_yaw"])
    body = body_now if abs(_wrap(az - body_now)) <= GLANCE_DEG else _clip(az, *lim["body_yaw"])
    head = _clip(_wrap(az - body), *lim["head_yaw"])
    pitch = _clip(-el, *lim["head_pitch"])

    def safe(h: float, p: float) -> bool:
        return table(math.radians(h), math.radians(p), 0.0) >= margin_m + SPARE_M

    if not safe(head, pitch):
        body = _clip(az, *lim["body_yaw"])  # let the body do all the turning it can: the head is freest when straight
        rest = _clip(_wrap(az - body), *lim["head_yaw"])
        yaws = [rest * i / 36 for i in range(37)]
        pitches = [pitch * i / 36 for i in range(37)]
        choices = [(angle_between(body + h, -p, az, el), abs(h), h, p) for h in yaws for p in pitches if safe(h, p)]
        _, _, head, pitch = min(choices) if choices else (0, 0, 0.0, 0.0)
    pose = {n: math.radians(v) for n, v in zip(_AXES, (body, head, pitch, 0.0))}
    return Plan(pose, judge(camera, body, head, pitch, az, el))


class LookHere:
    """Carries out one plan. Call `update(now)` before each `governor.step(now)` until it returns something other than "moving".

    Ends as "centred", "in_view", "out_of_reach" (judged from where the head really ended up) or "stopped" (trip or hold from outside).
    If the direct way is blocked, it levels the head, turns, and tips again, once.
    """

    def __init__(self, governor: Governor, table: Clearance, camera: Camera, az: float, el: float) -> None:
        self.governor, self.camera, self.az, self.el = governor, camera, _wrap(az), el
        self.plan = plan(governor, table, camera, az, el)
        self._way = [dict(self.plan.pose)]
        self.detoured = False
        self.done: Optional[str] = None
        self._mark: Optional[tuple[float, dict]] = None

    def update(self, now: float) -> str:
        if self.done:
            return self.done
        g = self.governor
        if g.tripped:
            self.done = "stopped"
            return self.done
        goal, here = self._way[0], g.positions
        g.set_targets(goal, now)
        still = all(abs(g.velocities[n]) < math.radians(2.0) for n in _AXES)
        if still and all(abs(here[n] - goal[n]) < math.radians(0.5) for n in _AXES):
            self._way.pop(0)
            self._mark = None
            return "moving" if self._way else self._finish()
        if self._mark is None:
            self._mark = (now, here)
        elif now - self._mark[0] >= 0.4:
            moved = max(abs(here[n] - self._mark[1][n]) for n in _AXES)
            self._mark = (now, here)
            if moved < math.radians(0.3):  # blocked: not arriving and not moving
                if self.detoured:
                    return self._finish()
                self.detoured = True
                final = dict(self.plan.pose)
                self._way = [{**final, "head_yaw": here["head_yaw"], "head_pitch": 0.0}, {**final, "head_pitch": 0.0}, final]
        return "moving"

    def _finish(self) -> str:
        at = {n: math.degrees(self.governor.positions[n]) for n in _AXES}
        self.done = judge(self.camera, at["body_yaw"], at["head_yaw"], at["head_pitch"], self.az, self.el)
        return self.done


def sdk_command(positions: Mapping[str, float]) -> tuple[float, float, float, float]:
    """(roll, pitch, yaw from the BASE, body yaw), radians, for `set_target` with automatic_body_yaw off."""
    return (positions["head_roll"], positions["head_pitch"], positions["body_yaw"] + positions["head_yaw"], positions["body_yaw"])
