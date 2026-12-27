"""The Body behind the bridge: governor, search, look-here and world memory, driven by one `step(now)` at the control rate.

What sees is a function `see(head, now) -> sightings or None` (the simulator's, or later the robot's detector). No sockets, no motors: `step`
returns the pose to command. No noise stop yet: that is the robot's audio thread calling `governor.trip`.
"""
from __future__ import annotations

import base64
import math
import threading
from typing import Callable, Optional, Sequence

from reachy_governor.aim import LookHere
from reachy_governor.clearance import Clearance
from reachy_governor.governor import Governor
from reachy_governor.search import Search
from reachy_world.geometry import Camera, bearing_to_pixel, head_rotation
from reachy_world.memory import PEOPLE, Sighting, World, can_name

from .express import Library, Player
from .follow import FRONT, Anchor
from .rest import WAKE_UP, Posture, asleep
from .eyes import InstantEyes

See = Callable[[object, float], Optional[Sequence[Sighting]]]
FRESH_WAIT_S = 4.0  # for a picture after turning to something
ANALYSIS_WAIT_S = 1.5  # for the detector to say where the thing is, before the picture goes without that
PICTURE_STALE_S = 10.0  # an older view is not "what I see now"
ONLY_OWN = ("only my own recognition was available, which knows common household things and the faces of people I have been given, so this is not proof "
            "that it is not here: look through the robot yourself (robot:<direction>)")
IDLE_REST_S = 600.0  # this long with nothing asked of it, and it goes to rest by itself (operator, 2026-12-26)
HOME_AFTER_S = 3.0  # after looking at something, long enough to see it; then back to the anchor, or to the front


def _box(box) -> str:
    return ",".join(f"{v:.2f}" for v in box)


class RobotBody:
    def __init__(self, governor: Governor, table: Clearance, camera: Camera, see: See, say: Callable[[str], None], fps: float = 8.0) -> None:
        self.governor, self.table, self.camera, self._say = governor, table, camera, say
        # `see` is either eyes (with shoot and poll) or a plain function of the pose.
        self.sight = see if hasattr(see, "shoot") else InstantEyes(see, fps=fps)
        self._asked: Optional[int] = None
        self.world = World(camera)
        self.ready, self.why = True, ""
        self.now = 0.0
        self._home_at: Optional[float] = None
        self.anchor: Optional[Anchor] = None  # the person being followed
        self._to_anchor = False  # the running task is a look at the anchor itself: no wait afterwards
        self._limited: Optional[frozenset] = None  # what the latest recognised picture could have named; None: anything
        self.library: Optional[Library] = None
        self._woke = False
        self._commanded: Optional[float] = None  # when something was last asked of it
        self.resting = False  # head down, camera not looking; the next thing asked of it wakes it
        self._then: Optional[tuple] = None  # (kind, id, what, call): what it is waking up for
        self._silent: Optional[str] = None  # the id of a turn whose answer is a picture: no separate report
        self._show: Optional[dict] = None  # a picture owed once the robot has turned
        self._view: Optional[tuple[bytes, float]] = None  # the latest picture, and when it was taken
        self._seen_in: dict[int, tuple[bytes, tuple, float]] = {}  # entry id -> the picture it was last seen in, its box, when
        self._done: list[dict] = []
        self._task: Optional[tuple[str, str, str, object]] = None  # (kind, id, what, Search or LookHere)

    def head(self):
        p = self.governor.positions
        return head_rotation(*(math.degrees(x) for x in (p["body_yaw"] + p["head_yaw"], p["head_pitch"], p["head_roll"])))

    # -- the loop ---------------------------------------------------------------------------------------------------------------------------
    def step(self, now: float) -> dict[str, float]:
        self.now = now
        if self._commanded is None:
            self._commanded = now
        elif now - self._commanded >= IDLE_REST_S and not (self.resting or self._task or self.governor.tripped):
            self.rest(None)
        search = self._task[3] if self._task and self._task[0] == "find" else None
        for event, value in self.sight.poll(self.head(), now):
            if self.resting and event in ("raw", "frame"):
                continue  # eyes closed: one already on its way is dropped
            if event == "raw":
                self._raw_frame(value)
                continue
            if event == "frame":
                if self.anchor:
                    self.anchor.see(value.sightings, value.head, value.captured)
                if search:
                    ids = search.observe(value.sightings, value.head, value.captured, value.sharp, value.shot, value.can_see)
                    self._limited = value.can_see
                else:
                    ids = self.world.see(value.sightings, value.head, value.captured, value.sharp, value.can_see)
                self._keep(value, ids)
                self._show_frame(value, ids)
            elif search and event == "taken":
                search.taken(value, now)
            elif search and event == "lost":
                search.lost(value)
        if self._task:
            kind, id_, what, run = self._task
            status = run.update(now)
            if status not in ("searching", "moving"):
                if kind == "find":
                    report = run.report
                    matches = [{"text": m.description, "az": round(m.az), "el": round(m.el), "seen_now": m.seen_now} for m in report.matches]
                    if report.status == "not_found" and not can_name(self._limited, what.strip().lower()) and not self._is_person(what):
                        matches.append({"text": ONLY_OWN, "az": 0, "el": 0, "seen_now": True})
                    if report.status == "found" and not run.find_all and self._follow(what):
                        self._to_anchor, matches[0]["text"] = True, matches[0]["text"] + " (now following them; look at robot:forward to stop)"
                    self._done.append({"t": "find_done", "id": id_, "what": what, "result": report.status, "matches": matches})
                elif kind == "rest" and id_ is not None:
                    self._done.append({"t": "rest_done", "id": id_, "result": status})
                elif kind == "point":
                    if self._show and self._show["id"] == id_:  # answered with a picture instead
                        self._show.update(arrived=now, text=f"turned to {what}: {status}")
                    else:
                        self._done.append({"t": "point_done", "id": id_, "result": status, "text": what})
                self._task = None
                if kind == "wake":
                    then, self._then = self._then, None
                    self._woke = then[0] == "picture"
                    then[3]()
                if kind in ("rest", "wake"):
                    pass
                elif self.anchor and (kind == "express" or self._to_anchor):
                    self._home_at = None  # straight on to the anchor: this was not a glance elsewhere
                elif status != "stopped" and kind != "express":  # an expression returns to where it began by itself
                    self._home_at = now + HOME_AFTER_S
        if self._show and self._show["arrived"] is not None:
            if self._show.get("raw") and now - self._show["arrived"] > ANALYSIS_WAIT_S:
                self._show_unrecognised()
            elif now - self._show["arrived"] > FRESH_WAIT_S:
                show, self._show = self._show, None
                self._show_remembered(show["id"], show["entry"], "no new picture came")
            elif self._home_at is not None:
                self._home_at = max(self._home_at, now + 0.5)  # stay until the picture is taken
        if self.anchor:
            self._follow_step(now)
        else:
            self._go_home(now)
        search = self._task[3] if self._task and self._task[0] == "find" else None
        self.sight.look_around(search is None and not self.performing and not self.resting)  # a search takes its own pictures, when the view is still
        if search and search.request is not None and search.request != self._asked:
            self._asked = search.request
            self.sight.shoot(search.request)
        return self.governor.step(now)

    def _is_person(self, what: str) -> bool:
        known = self.world.recall(what, self.now)
        return what.strip().lower() in PEOPLE or bool(known) and known[0].label == "person"

    def _keep(self, frame, ids: list[int]) -> None:
        """Hold on to the pictures, in memory only, for as long as what is in them is remembered."""
        if frame.jpeg is None:
            return
        self._newest(frame)
        for eid, s in zip(ids, frame.sightings):
            if eid:
                self._seen_in[eid] = (frame.jpeg, s.box, frame.captured)
        known = self.world.entries.keys() | {e.id for e in self.world.gone.values()}
        for eid in [eid for eid in self._seen_in if eid not in known]:
            del self._seen_in[eid]

    def _newest(self, frame) -> None:
        if not self._view or frame.captured >= self._view[1]:
            self._view = (frame.jpeg, frame.captured)

    def _raw_frame(self, frame) -> None:
        """A picture not yet recognised: enough to show, though not to say what is in it."""
        self._newest(frame)
        show = self._show
        if show and show["arrived"] is not None and frame.sharp and frame.captured >= show["arrived"]:
            show["raw"] = frame

    def _show_unrecognised(self) -> None:
        show, self._show = self._show, None
        text, entry, frame = show["text"], show["entry"], show["raw"]
        if entry is not None:
            text += ". Recognition has not answered, so I cannot point it out"
            at = bearing_to_pixel(self.camera, frame.head, entry.az, entry.el, self.camera.max_radius())
            if at:
                text += f"; where it was is around {at[0] / self.camera.width:.2f},{at[1] / self.camera.height:.2f} of this picture"
        self._send_picture(show["id"], text, frame.jpeg)
        if not self.anchor:
            self._home_at = self.now + HOME_AFTER_S

    def picture(self, id_: str, what: Optional[str], az: Optional[float] = None, el: Optional[float] = None) -> None:
        """Show what the robot sees. Asked about a thing or a direction, it turns there first and sends a picture taken once it has."""
        self._commanded = self.now
        woke, self._woke = self._woke, False
        if self.resting and not self.governor.tripped:
            self._wake("picture", id_, what or "", lambda: self.picture(id_, what, az, el))
            return
        self._end_show("superseded by a newer request")
        if what is None and az is None:
            if woke:  # there is no picture yet: the next one is the answer
                self._show = {"id": id_, "entry": None, "arrived": self.now, "text": "what I can see now"}
                return
            if self._view and self.now - self._view[1] <= PICTURE_STALE_S:
                self._send_picture(id_, "what I can see now", self._view[0])
            else:
                self._done.append({"t": "picture", "id": id_, "result": "failed", "text": "there is no recent picture"})
            return
        entry = None
        if what is not None and what.strip().lower() not in FRONT:
            known = self.world.recall(what, self.now)
            if not known:
                self._done.append({"t": "picture", "id": id_, "result": "failed", "text": f"nothing called {what} is remembered"})
                return
            entry = known[0]
        if self.governor.tripped:  # it cannot turn: what it saw before is better than nothing
            self._show_remembered(id_, entry, "I am stopped and cannot turn")
            return
        self.point(id_, what, az, el)
        self._silent = id_  # this turn is answered with the picture, never with point_done
        self._show = {"id": id_, "entry": entry, "arrived": None, "text": ""}

    def _send_picture(self, id_: str, text: str, jpeg: bytes) -> None:
        self._done.append({"t": "picture", "id": id_, "result": "ok", "text": text, "data": base64.b64encode(jpeg).decode()})

    def _show_remembered(self, id_: str, entry, why: str) -> None:
        if entry is not None and entry.id in self._seen_in:
            jpeg, box, captured = self._seen_in[entry.id]
            self._send_picture(id_, f"{why}; this is from {self.now - captured:.0f} s ago. It is at box {_box(box)} of this picture", jpeg)
        else:
            self._done.append({"t": "picture", "id": id_, "result": "failed", "text": why})

    def _end_show(self, why: str) -> None:
        if self._show:
            self._done.append({"t": "picture", "id": self._show["id"], "result": "failed", "text": why})
            self._show = None

    def _show_frame(self, frame, ids: list[int]) -> None:
        """The first sharp picture taken after arriving is the answer."""
        show = self._show
        if not show or show["arrived"] is None or frame.jpeg is None or not frame.sharp or frame.captured < show["arrived"]:
            return
        text, entry = show["text"], show["entry"]
        if entry is not None:
            seen = [s.box for eid, s in zip(ids, frame.sightings) if eid == entry.id]
            if seen:
                text += f". It is at box {_box(seen[0])} of this picture"
            else:
                at = bearing_to_pixel(self.camera, frame.head, entry.az, entry.el, self.camera.max_radius())
                text += ". I do not recognise it there now"
                if at:
                    text += f"; where it was is around {at[0] / self.camera.width:.2f},{at[1] / self.camera.height:.2f} of this picture"
        self._show = None
        self._send_picture(show["id"], text, frame.jpeg)
        if not self.anchor:
            self._home_at = self.now + HOME_AFTER_S

    def labels(self, id_: str, add: list, remove: list) -> None:
        """Ask the detector to change its custom labels. Off the control loop: the answer follows from poll()."""
        self._commanded = self.now
        detector = getattr(self.sight, "detector", None)

        def ask() -> None:
            try:
                if detector is None:
                    raise ValueError("there is no detector here")
                got = detector.labels(add, remove)
                done = {"result": "ok", "labels": got["labels"], "building": got["building"], "error": got["error"]}
            except Exception as e:
                reason = e.read().decode("utf-8", "replace") if hasattr(e, "read") else str(e)
                done = {"result": "failed", "labels": [], "building": False, "error": reason[:200]}
            self._done.append({"t": "labels_done", "id": id_, **done})

        threading.Thread(target=ask, daemon=True).start()

    def _follow(self, what: str) -> bool:
        """Make this the anchor, if it is a person."""
        known = self.world.recall(what, self.now)
        if not known or known[0].label != "person":
            return False
        e = known[0]
        self.anchor = Anchor(self.camera, e.name, e.az, e.el, self.now)
        return True

    def _follow_step(self, now: float) -> None:
        """When nothing else has the head, and whatever was looked at has had its moment: back to the anchor."""
        if self.governor.tripped:
            self.anchor = None
            return
        if self._task or (self._home_at is not None and now < self._home_at):
            self.anchor.interrupt()
            return
        self._home_at = None
        self.anchor.update(self.governor, self.table, now)

    def _go_home(self, now: float) -> None:
        """Back to facing front, head level. The head is straightened before it turns: tipped and turned together can cut too close."""
        g = self.governor
        if self._home_at is None or now < self._home_at:
            return
        if g.tripped or self._task:
            self._home_at = None
            return
        tipped = any(abs(g.positions[n]) > math.radians(3.0) for n in ("head_pitch", "head_roll"))
        goal = {"head_pitch": 0.0, "head_roll": 0.0,
                "head_yaw": g.positions["head_yaw"] if tipped else 0.0, "body_yaw": g.positions["body_yaw"] if tipped else 0.0}
        g.set_targets(goal, now)
        if not tipped and all(abs(g.positions[n]) < math.radians(0.3) and abs(g.velocities[n]) < math.radians(1.0) for n in goal):
            self._home_at = None

    def poll(self) -> list[dict]:
        done, self._done = self._done, []
        return done

    def _end(self, result: str) -> None:
        """Drop what is running and say so. It must be dropped: a running task sets targets again and would move after a stop or hold."""
        if result == "stopped" or (self._task and self._show and self._task[1] == self._show["id"]):
            self._end_show(result)
        self._to_anchor = False
        self._home_at = None  # nor go home afterwards
        if result == "stopped":
            self.anchor = None
        if not self._task:
            return
        kind, id_, what, _ = self._task
        if kind == "wake":  # what it was waking up for is what gets the answer
            kind, id_, what, _ = self._then
            self._then = None
            if kind == "picture":
                self._done.append({"t": "picture", "id": id_, "result": "failed", "text": result})
        if kind == "rest" and id_ is not None:
            self._done.append({"t": "rest_done", "id": id_, "result": result})
        elif kind == "find":
            self._done.append({"t": "find_done", "id": id_, "what": what, "result": result, "matches": []})
        elif kind == "point" and id_ != self._silent:
            self._done.append({"t": "point_done", "id": id_, "result": result, "text": what})
        self._task = None

    # -- intents ----------------------------------------------------------------------------------------------------------------------------
    def rest(self, id_: Optional[str]) -> None:  # None: by itself, so there is nobody to tell
        """Head down, antennas back, and stop looking. The pictures held are dropped: eyes closed."""
        self._commanded = self.now
        self._end("superseded")
        self._end_show("superseded")
        self.anchor, self._home_at, self._view = None, None, None
        self.resting = True
        self._task = ("rest", id_, "", Posture(self.governor, asleep(self.table, self.governor)))

    def _wake(self, kind: str, id_: str, what: str, call) -> None:
        """Wake up first (Pollen's move), then do what was asked."""
        self._end("superseded")
        self.resting = False
        self._then = (kind, id_, what, call)
        self._task = ("wake", id_, what, Posture(self.governor, *WAKE_UP))

    def find(self, id_: str, what: str, find_all: bool) -> None:
        self._commanded = self.now
        if self.resting and not self.governor.tripped:
            self._wake("find", id_, what, lambda: self.find(id_, what, find_all))
            return
        self._end("superseded")
        self._asked = None
        search = Search(self.governor, self.table, self.camera, self.world, what, self.now, find_all)
        search.person = lambda: self._is_person(what)
        self._task = ("find", id_, what, search)

    def point(self, id_: str, what: Optional[str], az: Optional[float], el: Optional[float]) -> None:
        self._commanded = self.now
        if self.resting and not self.governor.tripped:
            self._wake("point", id_, what or "", lambda: self.point(id_, what, az, el))
            return
        self._end("superseded")
        text = what or f"{az:.0f} across, {el:.0f} up"
        front = what.strip().lower() in FRONT if what is not None else az == 0 and el == 0
        if front:  # let go of whoever is being followed
            self.anchor, what, az, el, text = None, None, 0.0, 0.0, "straight ahead"
        if what is not None:
            known = self.world.recall(what, self.now)
            if not known:
                self._done.append({"t": "point_done", "id": id_, "result": "unknown", "text": f"nothing called {what} is remembered"})
                return
            az, el, text = known[0].az, known[0].el, self.world.describe(known[0], self.now)
            self._to_anchor = self._follow(what)
            if self._to_anchor:
                text += " (now following them; look at robot:forward to stop)"
        self._task = ("point", id_, text, LookHere(self.governor, self.table, self.camera, az, el))

    def halt(self) -> None:
        self.governor.trip("host_stop")
        self._end("stopped")

    def hold(self) -> None:
        self.governor.hold()
        self._end("stopped")

    def release_hold(self) -> None:
        pass  # the governor resumes with the next target

    def reset(self) -> bool:
        try:
            self.governor.reset_trip()
        except ValueError:
            return False
        return True

    def say(self, text: str, voice: Optional[str], interrupt: bool) -> bool:
        self._say(text)
        return True

    def look(self, track_id: int, capture: bool) -> str:
        return "unknown_track"  # tracks come with the real detector

    @property
    def performing(self) -> bool:
        return bool(self._task) and self._task[0] == "express"

    def expression(self, name: str) -> bool:
        self._commanded = self.now
        recording = self.library.load(name) if self.library else None
        if recording is None or self.governor.tripped:
            return False
        if self.resting:
            self._wake("express", "", name, lambda: self.expression(name))
            return True
        self._end("superseded")
        player = Player(self.governor, recording)
        self._task = ("express", "", name, player)
        return True

    def attend(self, mode: str) -> None:
        pass  # attention is not wired in yet

    def get_frame(self, kind: str, track_id: Optional[int], max_px: int) -> bool:
        return False  # no pictures until there is a camera

    def set_mute(self, mic: Optional[bool], speaker: Optional[bool]) -> None:
        pass

    def status(self) -> dict:
        g = self.governor
        busy = self._task[0] if self._task else None
        return {"mode": "tripped" if g.tripped else (busy or ("resting" if self.resting else "following" if self.anchor else "idle")), "guard_events": g.guard_events, "rejected": g.rejected,
                "noise_stop": "absent", "remembered": len(self.world.entries)}

    def caps(self) -> dict:
        return {"voices": [], "expressions": self.library.offered if self.library else [], "audio": [], "signals": [], "max_frame_px": 0, "intents": ["say", "find", "point", "stop", "labels", "picture", "rest"]}
