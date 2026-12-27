""""Where is it?": look where we are, then where it was last seen, then step from one end to the other, then back tipped down.

1. Is it in view now? 2. Else turn to its last known bearing and look. 3. Else step along the range from whichever end is nearer, the head level.
The body carries the turns with the head straight; the head turns only at the two ends, to see further round. 4. Then step back the other way,
tipped down, for what is low. The head cannot tip down while turned, so this pass is the body's alone and reaches less far round.

STEP AND STARE (operator, 2026-12-25): move to a station, hold still, take pictures, move on. A moving camera smears, and the robot does not wait
for recognition: answers arrive later, each with the pose it was taken at. "stop" (the default) then turns back to the thing; "all" finishes both
passes and reports every match. A sighting is confirmed by two pictures, so one flicker of the detector finds nothing.

The caller carries the camera: when `request` is a number, take that picture as soon as the view is still, then call `taken(n)`; give the answer to
`observe(..., shot=n)` when it comes, or `lost(n)` if it will not. Call `update(now)` before each `governor.step(now)` until it returns something
other than "searching". It sets governor targets and nothing else.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

from reachy_world.geometry import Camera, pixel_to_bearing
from reachy_world.memory import EVERYTHING, PEOPLE, Sighting, World

from .aim import LookHere
from .clearance import Clearance
from .governor import Governor

CONFIRM = 2  # pictures
SHOTS = 2  # at each station
SHOTS_AT_LAST_PLACE = 3  # enough misses for memory to stop believing it is there
STATION_DEG = 55.0  # no further apart than this: the view is about 70 degrees wide
DOWN_CLEARANCE_M = 0.006  # tipping down needs more room: the real head sags a few degrees further than told (2026-12-25)
UP_DEG = 20.0  # for another look at someone whose head the picture cut off
CUT = 0.02  # of the picture: a box starting this near the top is cut off
HIGHER_LOOKS = 2  # in one search
MOST = 10  # things listed by "find everything"
PICTURE_S = 3.0  # a picture not taken in this long: blind
ANSWER_S = 4.0  # an answer not back in this long: blind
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
        self.everything = what.strip().lower() in EVERYTHING
        find_all = find_all or self.everything
        self.governor, self.table, self.camera, self.world, self.what, self.find_all = governor, table, camera, world, what, find_all
        self.person: Callable[[], bool] = lambda: what.strip().lower() in PEOPLE  # is it someone whose face matters?
        self._higher: list[tuple[float, float]] = []  # stations to take before the next ordinary one
        self._looked_higher: list[float] = []
        self.up = 0.0  # furthest the head tips up, straight ahead, and keeps its distance
        while self.up < UP_DEG and table(0.0, math.radians(-self.up - 1.0), 0.0) >= DOWN_CLEARANCE_M:
            self.up += 1.0
        lim = {n: math.degrees(governor.usable(n)[1]) for n in ("body_yaw", "head_yaw")}
        head = 0.0  # furthest level turn of the head that keeps its distance
        while head + 1.0 <= lim["head_yaw"] and table(math.radians(head + 1.0), 0.0, 0.0) >= margin_m + 0.001:
            head += 1.0
        self.body_max, self.extent = lim["body_yaw"], lim["body_yaw"] + head
        down = 0.0  # furthest the head tips down, straight ahead, and keeps its distance
        while down + 1.0 <= math.degrees(governor.usable("head_pitch")[1]) and table(0.0, math.radians(down + 1.0), 0.0) >= DOWN_CLEARANCE_M:
            down += 1.0
        self.down = down
        self.phase = "here"
        world.wanted = what.strip().lower()
        self.request: Optional[int] = None  # the picture wanted now
        self.report: Optional[Report] = None
        self._known = world.find(what, now)  # kept: looking and not finding it can erase it from memory, and the answer should still say where it was
        self._hits: dict[int, int] = {}  # entry id -> pictures it was seen in during this search
        self._shot = 0
        self._left = SHOTS  # pictures still to take where we are
        self._asked_at = now
        self._unanswered: dict[int, float] = {}  # shot -> when it was taken
        self._stations: list[tuple[float, float]] = []  # (gaze, pitch) still to visit, in degrees
        self._pitch = 0.0  # of the station in hand
        self._gaze = 0.0
        self._second_pass = False
        self._look: Optional[LookHere] = None
        self._until = now + 30.0
        self._held = {n: governor.positions[n] for n in _AXES}

    # -- the camera -------------------------------------------------------------------------------------------------------------------------
    def taken(self, shot: int, now: float) -> None:
        if shot == self.request:
            self.request = None
            self._unanswered[shot] = now
            self._left -= 1

    def lost(self, shot: int) -> None:
        self._unanswered.pop(shot, None)

    def observe(self, sightings: Sequence[Sighting], head, captured: float, sharp: bool = True, shot: Optional[int] = None,
                can_see: Optional[frozenset] = None) -> list[int]:
        self._unanswered.pop(shot, None)
        ids = self.world.see(sightings, head, captured, sharp, can_see)
        wanted = {e.id for e in self.world.find(self.what, captured)}
        for eid in set(ids) & wanted:
            self._hits[eid] = self._hits.get(eid, 0) + 1
        self._cut_off(sightings, head)
        return ids

    def _cut_off(self, sightings: Sequence[Sighting], head) -> None:
        """Looking for someone, and a picture has a person with the top cut off and nobody it could name: look higher there."""
        want = self.what.strip().lower()
        if self.report or not self.up or not self.person() or any(want in (s.name or "").lower().split() + [(s.name or "").lower()] for s in sightings):
            return
        for s in sightings:
            if s.label in PEOPLE and s.box[1] <= CUT and len(self._looked_higher) < HIGHER_LOOKS:
                az, _ = pixel_to_bearing(self.camera, head, (s.box[0] + s.box[2]) / 2 * self.camera.width, self.camera.height / 2)
                gaze = min(max(az, -self.body_max), self.body_max)  # the body alone turns there: the head only tips straight ahead
                if all(abs(gaze - a) > STATION_DEG / 2 for a in self._looked_higher):
                    self._looked_higher.append(gaze)
                    self._higher.append((gaze, -self.up))

    def _confirmed(self) -> list[int]:
        return [eid for eid, n in self._hits.items() if n >= CONFIRM and eid in self.world.entries]

    def _ask(self, now: float) -> bool:
        """Keep a picture requested until this place has had its share. True once they have all been taken."""
        if self._left <= 0:
            return True
        if self.request is None:
            self._shot += 1
            self.request, self._asked_at = self._shot, now
        return False

    # -- moving -----------------------------------------------------------------------------------------------------------------------------
    def _targets(self) -> dict[str, float]:
        body = min(max(self._gaze, -self.body_max), self.body_max)
        head = self._gaze - body
        # Tip only once the head is (nearly) straight: turning and tipping together can cut too close.
        straight = abs(math.degrees(self.governor.positions["head_yaw"]) - head) < 3.0
        return {n: math.radians(v) for n, v in zip(_AXES, (body, head, self._pitch if straight else 0.0, 0.0))}

    def _arrived(self, want: dict) -> bool:
        g = self.governor
        return (all(abs(g.positions[n] - want[n]) < math.radians(1.0) and abs(g.velocities[n]) < math.radians(2.0) for n in _AXES)
                and abs(math.degrees(g.positions["head_pitch"]) - self._pitch) < 1.0)

    def _plan(self, reach: float, pitch: float) -> list[tuple[float, float]]:
        here = math.degrees(self.governor.positions["body_yaw"] + self.governor.positions["head_yaw"])
        start = reach if abs(reach - here) <= abs(-reach - here) else -reach  # the nearer end
        steps = max(1, math.ceil(2 * reach / STATION_DEG))
        return [(start - 2 * start * i / steps, pitch) for i in range(steps + 1)]

    def _next_station(self, now: float) -> None:
        if self._higher:
            self._gaze, self._pitch = self._higher.pop(0)
            self.phase, self._left, self._until = "moving", SHOTS, now + 30.0
            return
        if not self._stations and not self._second_pass and self.down > 0.0:
            self._second_pass = True
            self._stations = self._plan(self.body_max, self.down)
        if not self._stations:
            self.phase, self.request = "waiting", None
            return
        self._gaze, self._pitch = self._stations.pop(0)
        self.phase, self._left, self._until = "moving", SHOTS, now + 30.0

    # -- the end ----------------------------------------------------------------------------------------------------------------------------
    def _finish(self, status: str, now: float) -> str:
        seen = self._confirmed()
        entries = self.world.find(self.what, now)
        keep = [e for e in entries if e.id in seen]
        if self.everything and status in ("swept", "not_found"):  # one of each kind seen just now, the surest first
            best: dict[str, object] = {}
            for e in sorted(keep, key=lambda e: -e.score):
                best.setdefault(e.name or e.label, e)
            keep = list(best.values())[:MOST]
            status = "swept" if keep else "not_found"
        elif status in ("swept", "not_found"):
            status = "swept" if keep else "not_found"
            keep += [e for e in {e.id: e for e in self._known + entries}.values() if e.id not in seen]  # not seen again: say so
        self.report = Report(status, tuple(Match(e.id, self.world.describe(e, now), e.az, e.el, e.id in seen) for e in keep))
        self.phase, self.request = "done", None
        self._held = {n: self.governor.positions[n] for n in _AXES}
        return status

    def update(self, now: float) -> str:
        if self.report:
            return self.report.status
        g = self.governor
        if g.tripped:
            return self._finish("stopped", now)
        if (self.request is not None and now - self._asked_at > PICTURE_S) or any(now - t > ANSWER_S for t in self._unanswered.values()):
            g.hold()
            return self._finish("blind", now)

        if not self.find_all and self.phase not in ("turning_to_it",):
            seen = self._confirmed()
            if seen:
                if self.phase in ("here", "there"):  # still looking at where it was seen
                    return self._finish("found", now)
                e = self.world.entries[seen[0]]
                self._look = LookHere(g, self.table, self.camera, e.az, e.el)
                self.phase, self.request, self._until = "turning_to_it", None, now + 30.0

        if self.phase == "here":
            g.set_targets(self._held, now)
            if self._ask(now) and not self._unanswered:
                known = self.world.find(self.what, now)
                if known:
                    self._look = LookHere(g, self.table, self.camera, known[0].az, known[0].el)
                    self.phase, self._left, self._until = "going", SHOTS_AT_LAST_PLACE, now + 30.0
                else:
                    self._stations = self._plan(self.extent, 0.0)
                    self._next_station(now)
        elif self.phase == "going":
            if self._look.update(now) != "moving" or now >= self._until:
                self.phase = "there"
        elif self.phase == "there":
            g.set_targets(self._look.plan.pose, now)
            if self._ask(now) and not self._unanswered:
                self._stations = self._plan(self.extent, 0.0)
                self._next_station(now)
        elif self.phase == "moving":
            want = self._targets()
            g.set_targets(want, now)
            if self._arrived(want) or now >= self._until:
                self.phase = "staring"
        elif self.phase == "staring":
            g.set_targets(self._targets(), now)
            if self._ask(now):
                self._next_station(now)  # the answers can follow
        elif self.phase == "waiting":
            g.set_targets(self._targets(), now)
            if self._higher:
                self._next_station(now)
            elif not self._unanswered:
                return self._finish("swept", now)
        elif self.phase == "turning_to_it":
            if self._look.update(now) != "moving" or now >= self._until:
                return self._finish("found", now)
        return "searching"
