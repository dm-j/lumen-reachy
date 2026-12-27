"""The camera as the body sees it: ask for a picture, or let it look around by itself; answers come back later.

`poll(head, now)` returns what has happened since the last call: ("taken", n), ("frame", Frame), ("lost", n). `InstantEyes` wraps a plain
function of the pose, for the simulator and the tests; the robot's own is `reachy_robot.eyes.Eyes`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Sequence

from reachy_world.memory import Sighting


@dataclass(frozen=True)
class Frame:
    sightings: Sequence[Sighting]
    head: object  # rotation at capture
    captured: float
    sharp: bool = True
    shot: Optional[int] = None  # the picture that was asked for, if it was
    jpeg: Optional[bytes] = None  # kept in memory, for showing what was seen
    can_see: Optional[frozenset] = None  # the only labels whoever recognised it knows; None: a vocabulary as good as open


class InstantEyes:
    """A picture is taken the moment it is asked for; the answer comes `delay` later. `see` returning None is a camera that gives nothing."""

    def __init__(self, see: Callable, delay: float = 0.15, fps: float = 8.0) -> None:
        self.see, self.delay, self.every = see, delay, 1.0 / fps
        self._wanted: Optional[int] = None
        self._due: list[tuple[float, Frame]] = []
        self._next = 0.0
        self.looking_around = True

    def shoot(self, shot: int) -> None:
        self._wanted = shot

    def look_around(self, on: bool) -> None:
        self.looking_around = on

    def poll(self, head, now: float) -> list[tuple]:
        out: list[tuple] = []
        shot = self._wanted
        if shot is None and self.looking_around and now >= self._next:
            self._next = now + self.every
        elif shot is None:
            shot = False  # nothing to take
        if shot is not False:
            found = self.see(head, now)
            if found is not None:
                self._due.append((now + self.delay, Frame(found, head, now, True, shot)))
                if shot is not None:
                    out.append(("taken", shot))
                    self._wanted = None
        while self._due and self._due[0][0] <= now:
            out.append(("frame", self._due.pop(0)[1]))
        return out
