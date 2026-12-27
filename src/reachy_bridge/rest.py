"""The resting posture and getting in and out of it, through the governor like any other movement.

The angles are Pollen's sleep pose (head tipped down 24 degrees, antennas folded back), held inside our limits. Pollen's also lowers the head;
we do not move it that way, so this is a bowed head, motors on.
"""
from __future__ import annotations

import math

from reachy_governor.clearance import Clearance
from reachy_governor.governor import Governor

PITCH_DEG, ANTENNA_DEG = 24.0, 150.0
CLEAR_M = 0.002
PATIENCE_S = 8.0

UPRIGHT = {"head_pitch": 0.0, "head_roll": 0.0, "head_yaw": 0.0, "body_yaw": 0.0, "antenna_left": 0.0, "antenna_right": 0.0}


def asleep(table: Clearance, governor: Governor) -> dict[str, float]:
    pitch = 0.0
    while pitch < PITCH_DEG and table(0.0, math.radians(pitch + 1.0), 0.0) >= CLEAR_M:
        pitch += 1.0
    back = lambda n: min(math.radians(ANTENNA_DEG), governor.usable(n)[1])  # as far as its stopping room allows
    return {**UPRIGHT, "head_pitch": math.radians(pitch), "antenna_left": back("antenna_left"), "antenna_right": -back("antenna_right")}


# Pollen's wake-up move (reachy_mini `wake_up`): up to neutral with the antennas 10 degrees out, a 20 degree tilt of the head, and back.
# Theirs is quicker and makes a sound; ours goes at the governor's speeds and is silent (sound effects are off).
AWAKE = {**UPRIGHT, "antenna_left": math.radians(10.0), "antenna_right": math.radians(-10.0)}
WAKE_UP = (AWAKE, {**AWAKE, "head_roll": math.radians(20.0)}, AWAKE)


class Posture:
    """Call `update(now)` until it returns something other than "moving": "done", "out_of_reach" or "stopped".

    Goes through each pose in turn. Before a pose with the head forward, a tipped head is straightened where it is: tipped and turned
    together can cut too close.
    """

    def __init__(self, governor: Governor, goal: dict[str, float], *after: dict[str, float]) -> None:
        here = governor.positions
        level = {**goal, "head_pitch": 0.0, "head_roll": 0.0, "head_yaw": here["head_yaw"], "body_yaw": here["body_yaw"]}
        turning = any(abs(here[n] - goal[n]) > math.radians(3.0) for n in ("head_yaw", "body_yaw"))
        self.governor, self._way, self.done = governor, [level, {**goal, "head_pitch": 0.0}, goal] if turning else [goal], None
        self._way += after
        self._since = None

    def update(self, now: float) -> str:
        if self.done:
            return self.done
        g = self.governor
        if g.tripped:
            self.done = "stopped"
            return self.done
        goal = self._way[0]
        g.set_targets(goal, now)
        self._since = now if self._since is None else self._since
        if all(abs(g.positions[n] - v) < math.radians(1.0) and abs(g.velocities[n]) < math.radians(2.0) for n, v in goal.items() if n in g.positions):
            self._way.pop(0)
            self._since = None
            if not self._way:
                self.done = "done"
        elif now - self._since > PATIENCE_S:
            self.done = "out_of_reach"
        return self.done or "moving"
