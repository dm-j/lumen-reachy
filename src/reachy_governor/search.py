""""Where is it?": look where we are, then where it was last seen, then sweep from one end to the other, then back tipped down.

1. Is it in view now? 2. Else bring its last known bearing into view. 3. Else go to whichever end of the range is nearer and traverse to the other with
the head level. The body carries the sweep with the head straight ahead; the head turns only at the two ends, to see further round.
4. Then sweep back the other way, tipped down, for what is low. The head cannot tip down while turned, so this pass is the body's alone and reaches
less far round.

"stop" (the default) ends at the first confirmed sighting, looking at it. "all" completes both sweeps and reports every match.
A sighting is confirmed by two frames, so one flicker of the detector finds nothing. Frames must keep coming: without them the search is blind and stops.

Feed it with `observe()` (each detector result, with the head pose AT CAPTURE) and call `update(now)` before each `governor.step(now)` until it
returns something other than "searching". It sets governor targets and nothing else.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

from reachy_world.geometry import Camera
from reachy_world.memory import Sighting, World

from .aim import LookHere
from .clearance import Clearance
from .governor import Governor

CONFIRM = 2  # frames
LOOK_S = 1.0  # how long a still view is given to show the thing
BLIND_S = 2.0
SWEEP_FRACTION = 0.8  # of the body's top speed, so the body keeps up with the set point
SWEEP_MAX_DEG_S = 25.0  # faster than this the pictures smear, whatever the motors may do
LEAD_DEG = 6.0  # the set point never runs further ahead of the head than this
_AXES = ("body_yaw", "head_yaw", "head_pitch", "head_roll")


@dataclass(frozen=True)
class Match:
    entry: int
    description: str
    az: float
    el: float
    seen_now: bool  # False: only remembered, not seen again during this search


@dataclass(frozen=True)
class Report:
    status: str  # "found" | "swept" | "not_found" | "stopped" | "blind"
    matches: tuple[Match, ...]


class Search:
    def __init__(self, governor: Governor, table: Clearance, camera: Camera, world: World, what: str, now: float, find_all: bool = False,
                 margin_m: float = 0.003) -> None:
        self.governor, self.table, self.camera, self.world, self.what, self.find_all = governor, table, camera, world, what, find_all
        lim = {n: math.degrees(governor.usable(n)[1]) for n in ("body_yaw", "head_yaw")}
        head = 0.0  # furthest level turn of the head that keeps its distance
        while head + 1.0 <= lim["head_yaw"] and table(math.radians(head + 1.0), 0.0, 0.0) >= margin_m + 0.001:
            head += 1.0
        self.body_max, self.extent = lim["body_yaw"], lim["body_yaw"] + head
        down = 0.0  # furthest the head tips down, straight ahead, and keeps its distance
        while down + 1.0 <= math.degrees(governor.usable("head_pitch")[1]) and table(0.0, math.radians(down + 1.0), 0.0) >= margin_m + 0.001:
            down += 1.0
        self.down = down
        self._pitch = 0.0  # of the pass in progress
        self._reach = self.extent
        self.phase = "here"
        self._known = world.find(what, now)  # kept: looking and not finding it can erase it from memory, and the answer should still say where it was
        self.report: Optional[Report] = None
        self._hits: dict[int, int] = {}  # entry id -> frames it was seen in during this search
        self._doubted: set[int] = set()  # candidates that did not survive a second look
        self._since = now  # frames captured before this do not count for the present phase
        self._until = now + LOOK_S
        self._last_frame = now
        self._look: Optional[LookHere] = None
        self._candidate: Optional[int] = None
        self._resume = ""
        self._gaze = self._end = 0.0
        self._then = now
        self._held = {n: governor.positions[n] for n in _AXES}

    # -- what the camera saw ----------------------------------------------------------------------------------------------------------------
    def observe(self, sightings: Sequence[Sighting], head, captured: float, sharp: bool = True) -> None:
        self._last_frame = max(self._last_frame, captured)
        ids = self.world.see(sightings, head, captured, sharp)
        wanted = {e.id for e in self.world.find(self.what, captured)}
        for eid in set(ids) & wanted:
            self._hits[eid] = self._hits.get(eid, 0) + 1

    def _confirmed(self) -> list[int]:
        return [eid for eid, n in self._hits.items() if n >= CONFIRM and eid in self.world.entries]

    # -- moving -----------------------------------------------------------------------------------------------------------------------------
    def _targets(self, gaze: float) -> dict[str, float]:
        body = min(max(gaze, -self.body_max), self.body_max)
        head = gaze - body
        # Tip only once the head is (nearly) straight: turning and tipping together can cut too close.
        straight = abs(math.degrees(self.governor.positions["head_yaw"]) - head) < 3.0
        return {n: math.radians(v) for n, v in zip(_AXES, (body, head, self._pitch if straight else 0.0, 0.0))}

    def _gaze_now(self) -> float:
        p = self.governor.positions
        return math.degrees(p["body_yaw"] + p["head_yaw"])

    def _start_sweep(self, now: float) -> None:
        here = self._gaze_now()
        start = self._reach if abs(self._reach - here) <= abs(-self._reach - here) else -self._reach  # the nearer end
        self._gaze, self._end = start, -start
        self.phase, self._until, self._then = "to_end", now + 30.0, now

    def _finish(self, status: str, now: float) -> str:
        seen = self._confirmed()
        entries = self.world.find(self.what, now)
        keep = [e for e in entries if e.id in seen]
        if status in ("swept", "not_found"):
            status = "swept" if keep else "not_found"
            keep += [e for e in {e.id: e for e in self._known + entries}.values() if e.id not in seen]  # not seen again: say so
        self.report = Report(status, tuple(Match(e.id, self.world.describe(e, now), e.az, e.el, e.id in seen) for e in keep))
        self.phase = "done"
        self._held = {n: self.governor.positions[n] for n in _AXES}
        return status

    def _check(self, eid: int, now: float) -> None:
        """Stop and look properly at a candidate before believing it."""
        e = self.world.entries[eid]
        self._candidate, self._resume = eid, self.phase
        self._hits[eid] = 0
        self._look = LookHere(self.governor, self.table, self.camera, e.az, e.el)
        self.phase = "checking"
        self._until = now + 20.0

    def update(self, now: float) -> str:
        if self.report:
            return self.report.status
        g = self.governor
        if g.tripped:
            return self._finish("stopped", now)
        if now - self._last_frame > BLIND_S:
            g.hold()
            return self._finish("blind", now)
        dt, self._then = now - self._then, now

        if not self.find_all:
            seen = self._confirmed()
            if seen and self.phase in ("here", "there"):  # looking still: that is enough
                return self._finish("found", now)
            fresh = [eid for eid, n in self._hits.items() if n and eid not in self._doubted and eid in self.world.entries]
            if fresh and self.phase in ("to_end", "sweep"):  # moving: one glimpse is worth stopping for
                self._check(fresh[0], now)

        if self.phase == "here":
            g.set_targets(self._held, now)
            if now >= self._until:
                known = self.world.find(self.what, now)
                if known:
                    self._look = LookHere(g, self.table, self.camera, known[0].az, known[0].el)
                    self.phase, self._until = "there", now + 30.0
                else:
                    self._start_sweep(now)
        elif self.phase == "there":
            if self._look.update(now) != "moving":
                if self._since < 0:  # already arrived: waiting for the picture
                    if now >= self._until:
                        self._start_sweep(now)
                else:
                    self._since, self._until = -1.0, now + LOOK_S
        elif self.phase == "checking":
            if self._hits.get(self._candidate, 0) >= CONFIRM:
                return self._finish("found", now)
            if self._look.done is None:
                if self._look.update(now) != "moving":
                    self._until = now + LOOK_S
            else:
                g.set_targets(self._look.plan.pose, now)
                if now >= self._until:  # a flicker: carry on where the sweep left off
                    self._doubted.add(self._candidate)
                    self._hits.pop(self._candidate, None)
                    self.phase = self._resume  # the set point is where it was
                    self._until = now + 30.0
        elif self.phase == "to_end":
            want = self._targets(self._gaze)
            g.set_targets(want, now)
            p = g.positions
            there = all(abs(p[n] - want[n]) < math.radians(1.5) for n in _AXES) and abs(math.degrees(p["head_pitch"]) - self._pitch) < 1.5
            if there or now >= self._until:
                self.phase = "sweep"
        elif self.phase == "sweep":
            rate = min(SWEEP_MAX_DEG_S, SWEEP_FRACTION * math.degrees(g.speed_limit("body_yaw")))
            step = math.copysign(rate * min(max(dt, 0.0), 0.1), self._end - self._gaze)
            if abs(self._gaze + step - self._gaze_now()) <= LEAD_DEG or abs(self._gaze - self._gaze_now()) > 90.0:
                self._gaze = min(max(self._gaze + step, -self._reach), self._reach)
            g.set_targets(self._targets(self._gaze), now)
            if abs(self._gaze - self._end) < 1e-6 and abs(self._gaze_now() - self._end) < 2.0:
                self.phase, self._until = "last", now + LOOK_S
        elif self.phase == "last":
            g.set_targets(self._targets(self._gaze), now)
            if now >= self._until:
                if self._pitch == 0.0 and self.down > 0.0:  # second pass: back the other way, tipped down, the head straight
                    self._pitch, self._reach = self.down, self.body_max
                    self._start_sweep(now)
                else:
                    return self._finish("swept", now)
        return "searching"
