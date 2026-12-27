"""A memory of what was seen in which direction, and how far to believe it is still there.

* Out of view, nothing counts against a thing; belief only fades with age, at a rate set by what it is.
* In view and detected, it is refreshed and moved to where it is seen now.
* In view and not detected, in several sharp frames, belief plummets (to a fifth each time). A blurred frame or a thing at the picture's edge proves nothing.

It cannot tell "gone" from "hidden behind someone" (no depth), and does not yet notice that the robot itself was moved.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Mapping, Optional, Sequence

from .geometry import Camera, bearing_to_pixel, pixel_to_bearing

Box = tuple[float, float, float, float]  # x0, y0, x1, y1, normalised 0..1, y down

_ALIKE = (("chair", "armchair", "office chair", "swivel chair"), ("cup", "mug", "coffee cup"), ("couch", "sofa"),
          ("monitor", "computer monitor", "screen", "television", "tv"), ("table", "desk", "dining table"),
          ("phone", "mobile phone", "smartphone", "cell phone"))
PEOPLE = ("person", "man", "woman", "boy", "girl", "child")
_GROUP = {label: group[0] for group in (*_ALIKE, PEOPLE) for label in group}
EVERYTHING = ("everything", "anything", "all", "things")  # "find everything": whatever there is


@dataclass(frozen=True)
class Sighting:
    """One detection in one frame."""
    label: str
    confidence: float
    box: Box
    name: Optional[str] = None
    asked: bool = False  # one of the detector's custom labels: somebody asked for it by name


@dataclass
class Entry:
    id: int
    label: str
    az: float
    el: float
    width: float  # degrees
    height: float
    belief: float  # at last_seen (or lowered since by looking and not finding it)
    first_seen: float
    last_seen: float
    name: Optional[str] = None
    sightings: int = 1
    misses: int = 0
    score: float = 0.0  # the best the detector has given it
    latest: float = 0.0  # what it gave it last


@dataclass(frozen=True)
class WorldConfig:
    half_life_s: Mapping[str, float] = field(default_factory=lambda: {
        "person": 15.0, "face": 15.0, "cup": 600.0, "phone": 600.0,
        "chair": 6 * 3600.0, "table": 24 * 3600.0, "couch": 24 * 3600.0, "monitor": 24 * 3600.0})
    default_half_life_s: float = 1800.0
    min_confidence: float = 0.55  # to start an entry nobody asked for: below this the detector names all sorts of things that are not there
    min_wanted_confidence: float = 0.35  # to start an entry for what is being looked for (`World.wanted`)
    match_gate_deg: float = 7.0  # covers the camera's offset from the head's centre and a box that jumps
    edge_margin: float = 0.08  # of the picture: nothing this close to its edge is held to be missing
    misses_before_doubt: int = 3
    doubt_factor: float = 0.2  # plummets (operator): plainly visible and not there is strong evidence; seeing it again restores it
    forget_below: float = 0.05


def can_name(labels: Optional[frozenset], label: str) -> bool:
    """Could a recogniser that knows only `labels` have reported this? None means it knows about anything."""
    return labels is None or _GROUP.get(label, label) in {_GROUP.get(known, known) for known in labels}


def angle_between(az1: float, el1: float, az2: float, el2: float) -> float:
    a1, e1, a2, e2 = map(math.radians, (az1, el1, az2, el2))
    cos = math.sin(e1) * math.sin(e2) + math.cos(e1) * math.cos(e2) * math.cos(a1 - a2)
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))


def _ago(seconds: float) -> str:
    if seconds < 5:
        return "just now"
    for size, unit in ((3600, "hour"), (60, "minute"), (1, "second")):
        if seconds >= size:
            n = int(seconds // size)
            return f"{n} {unit}{'s' if n != 1 else ''} ago"
    return "just now"


class World:
    def __init__(self, camera: Camera, config: WorldConfig = WorldConfig()) -> None:
        self.camera, self.config = camera, config
        self.wanted = ""  # what is being looked for, lower case
        self.entries: dict[int, Entry] = {}
        self.gone: dict[tuple, Entry] = {}  # forgotten, by (label, name)
        self._next = 1
        self._radius = camera.max_radius()

    # -- seeing -------------------------------------------------------------------------------------------------------------------------
    def _place(self, head, s: Sighting) -> tuple[float, float, float, float]:
        w, h = self.camera.width, self.camera.height
        x0, y0, x1, y1 = s.box[0] * w, s.box[1] * h, s.box[2] * w, s.box[3] * h
        xm, ym = (x0 + x1) / 2, (y0 + y1) / 2
        az, el = pixel_to_bearing(self.camera, head, xm, ym)
        wide = angle_between(*pixel_to_bearing(self.camera, head, x0, ym), *pixel_to_bearing(self.camera, head, x1, ym))
        high = angle_between(*pixel_to_bearing(self.camera, head, xm, y0), *pixel_to_bearing(self.camera, head, xm, y1))
        return az, el, wide, high

    def _same_kind(self, e: Entry, s: Sighting) -> bool:
        if e.name and s.name:
            return e.name == s.name
        return _GROUP.get(e.label, e.label) == _GROUP.get(s.label, s.label)

    def see(self, sightings: Sequence[Sighting], head, now: float, sharp: bool = True, can_see: Optional[frozenset] = None) -> list[int]:
        """Take in one frame, with the head pose at its capture. Returns the entry id for each sighting (0: too unsure to remember)."""
        placed = [self._place(head, s) for s in sightings]
        pairs = []
        for i, (s, (az, el, wide, high)) in enumerate(zip(sightings, placed)):
            for e in self.entries.values():
                distance = angle_between(az, el, e.az, e.el)
                gate = max(self.config.match_gate_deg, 0.35 * min(max(wide, high), max(e.width, e.height)))
                if self._same_kind(e, s) and (distance <= gate or (s.name and e.name == s.name)):
                    pairs.append((distance, i, e.id))
        ids = [0] * len(sightings)
        used: set[int] = set()
        for _, i, eid in sorted(pairs):
            if ids[i] or eid in used:
                continue
            ids[i] = eid
            used.add(eid)
            e, s = self.entries[eid], sightings[i]
            e.az, e.el, e.width, e.height = placed[i]
            e.belief = min(1.0, max(self.belief(e, now), s.confidence) + 0.1)
            e.last_seen, e.sightings, e.misses = now, e.sightings + 1, 0
            e.score, e.latest = max(e.score, s.confidence), s.confidence
            e.name = s.name or e.name
        for i, s in enumerate(sightings):
            if not ids[i] and s.confidence >= self._needed(s):
                az, el, wide, high = placed[i]
                e = Entry(self._next, _GROUP.get(s.label, s.label), az, el, wide, high, s.confidence, now, now, s.name, score=s.confidence, latest=s.confidence)
                self.entries[e.id] = e
                ids[i], self._next = e.id, self._next + 1
                used.add(e.id)
        if sharp:
            for e in self.entries.values():
                if e.id not in used and can_name(can_see, e.label) and self.expected(e, head):
                    e.misses += 1
                    if e.misses >= self.config.misses_before_doubt:
                        e.belief, e.misses = e.belief * self.config.doubt_factor, 0
        self.forget(now)
        return ids

    # -- remembering ----------------------------------------------------------------------------------------------------------------------
    def expected(self, e: Entry, head) -> bool:
        """Should this be plainly visible at this pose? Only then does not seeing it mean anything."""
        at = bearing_to_pixel(self.camera, head, e.az, e.el, self._radius)
        if at is None:
            return False
        mx, my = self.config.edge_margin * self.camera.width, self.config.edge_margin * self.camera.height
        return mx <= at[0] <= self.camera.width - mx and my <= at[1] <= self.camera.height - my

    def belief(self, e: Entry, now: float) -> float:
        half = self.config.half_life_s.get(e.label, self.config.default_half_life_s)
        return e.belief * 0.5 ** (max(0.0, now - e.last_seen) / half)

    def forget(self, now: float) -> None:
        for eid in [eid for eid, e in self.entries.items() if self.belief(e, now) < self.config.forget_below]:
            e = self.entries.pop(eid)
            self.gone[(e.label, e.name)] = e  # no longer believed, but we still know where it was

    def _needed(self, s: Sighting) -> float:
        want = self.wanted
        asked = s.asked or want and want not in EVERYTHING and (_GROUP.get(want, want) == _GROUP.get(s.label, s.label) or want in (s.name or "").lower().split() + [(s.name or "").lower()])
        return self.config.min_wanted_confidence if asked else self.config.min_confidence

    def recall(self, what: str, now: float) -> list[Entry]:
        """`find`, or else what was once seen and has since been given up on: for pointing at where it last was."""
        return self.find(what, now) or sorted(self._matching(what, self.gone.values()), key=lambda e: -e.last_seen)

    def _matching(self, what: str, entries) -> list[Entry]:
        want = what.strip().lower()
        if want in EVERYTHING:
            return list(entries)
        return [e for e in entries if _GROUP.get(want, want) == _GROUP.get(e.label, e.label) or (e.name or "").lower() == want
                or e.label.endswith(" " + want)]  # "plant" finds a "potted plant"

    def find(self, what: str, now: float) -> list[Entry]:
        """Entries with this label (or one alike) or this person's name, most believed first."""
        return sorted(self._matching(what, self.entries.values()), key=lambda e: -self.belief(e, now))

    def describe(self, e: Entry, now: float) -> str:
        """For the model: from the robot's point of view, with how old and how sure."""
        side = "ahead of me" if abs(e.az) < 10 else f"on my {'left' if e.az > 0 else 'right'}"
        height = "" if abs(e.el) < 10 else (", up" if e.el > 0 else ", down")
        belief = self.belief(e, now)
        sure = "" if belief >= 0.6 else (", may have moved" if belief >= 0.3 else ", very unsure")
        return f"{e.name or e.label}, {side}{height}, seen {_ago(now - e.last_seen)}{sure}"

    @staticmethod
    def aim(e: Entry) -> tuple[float, float]:
        """Rough head (yaw, pitch) degrees to bring it into view; a fresh frame refines. Limits are the governor's business."""
        return e.az, -e.el
