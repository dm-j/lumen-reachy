"""The primary anchor: the person the robot keeps looking at, until told otherwise.

It follows by place, not by face: of the people in a picture, the one nearest to where the anchor last was. So it needs no kept pictures, and
it cannot tell two people apart who cross. Out of sight, it waits facing the last bearing; after LOST_S it takes a sole person in view.
"""
from __future__ import annotations

from typing import Optional, Sequence

from reachy_governor.aim import LookHere
from reachy_governor.clearance import Clearance
from reachy_governor.governor import Governor
from reachy_world.geometry import Camera, pixel_to_bearing
from reachy_world.memory import PEOPLE, Sighting, angle_between

GATE_DEG = 25.0  # further than this from where they were, between one picture and the next, is someone else
DEADBAND_DEG = 5.0  # smaller moves are a jumping box or a shifting seat: the head stays put
LOST_S = 3.0
FACE_AT = 0.2  # of the way down a person's box: look at the face, not the belly
CUT, RAISE_DEG = 0.02, 10.0
FRONT = ("forward", "ahead", "straight ahead", "front", "neutral", "nobody", "no one")  # "look at ..." these: let go


class Anchor:
    def __init__(self, camera: Camera, name: Optional[str], az: float, el: float, now: float) -> None:
        self.camera, self.name, self.az, self.el, self.seen = camera, name, az, el, now
        self._look: Optional[LookHere] = None

    def see(self, sightings: Sequence[Sighting], head, captured: float) -> None:
        w, h = self.camera.width, self.camera.height
        people = []
        for s in sightings:
            if s.label not in PEOPLE or (s.name and self.name and s.name != self.name):
                continue
            x0, y0, x1, y1 = s.box
            az, el = pixel_to_bearing(self.camera, head, (x0 + x1) / 2 * w, (y0 + FACE_AT * (y1 - y0)) * h)
            named = bool(s.name) and s.name == self.name
            if y0 <= CUT:  # the picture cuts their head off: they reach higher than the box says
                el += RAISE_DEG
            people.append((not named, angle_between(az, el, self.az, self.el), az, el, named))
        if not people:
            return
        stranger, distance, az, el, named = min(people)
        alone = len(people) == 1 and captured - self.seen > LOST_S
        if named or distance <= GATE_DEG or alone:
            self.az, self.el, self.seen = az, el, captured

    def interrupt(self) -> None:
        """Something else has had the head: plan the way back afresh."""
        self._look = None

    def update(self, governor: Governor, table: Clearance, now: float) -> None:
        look = self._look
        if look is None or angle_between(look.az, look.el, self.az, self.el) > DEADBAND_DEG:
            look = self._look = LookHere(governor, table, self.camera, self.az, self.el)
        look.update(now)
