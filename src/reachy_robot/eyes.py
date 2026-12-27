"""The camera and the detector: frames go out to the detector, sightings come back stamped with the head pose at the moment of capture.

`grab_step()` takes a picture and `detect_step()` recognises one; `run()` does both on their own threads and `poll()` hands the results to the
control loop. A picture that is asked for (a search) waits until the head is still.
Frames are sent in search mode (nothing saved, no faces) unless a named person is being looked for and a person is in view.
The network detector is used while it answers quickly. When it does not, the robot's own recognition (`onboard`) stands in.
"""
from __future__ import annotations

import json
import math
import queue
import threading
import time
import urllib.parse
import urllib.request
from typing import Callable, Optional, Sequence

from reachy_bridge.eyes import Frame
from reachy_world.geometry import Camera, PoseHistory
from reachy_world.memory import PEOPLE, Sighting

from .onboard import LABELS

CAMERA_DELAY_S = 0.14  # from a frame being returned back to when it was seen: measured 2026-12-25 (tools/camera_fit.py)
SLOW_S, RETRY_S = 0.9, 10.0  # a network answer slower than this, or none: use our own for this long, then try again
OWN_EVERY_S = 0.35  # our own recognition of pictures nobody asked for: no more often, to leave the processor to the motion
SMEAR_DEG = 1.5  # the head turning more than this in 50 ms: the picture is not to be trusted for "it is not there"
STILL_S, STILL_DEG = 0.15, 0.7  # a picture that was asked for waits until the head has moved less than this for this long
STILL_PATIENCE_S = 1.5  # then it is taken anyway and marked as smeared


def jpeg_size(data: bytes) -> tuple[int, int]:
    """(width, height) from a JPEG's frame header."""
    i = 2
    while i + 9 < len(data) and data[i] == 0xFF:
        marker, length = data[i + 1], int.from_bytes(data[i + 2 : i + 4], "big")
        if 0xC0 <= marker <= 0xC3:
            return int.from_bytes(data[i + 7 : i + 9], "big"), int.from_bytes(data[i + 5 : i + 7], "big")
        i += 2 + length
    raise ValueError("not a JPEG with a readable size")


class Detector:
    def __init__(self, url: str, timeout: float = 3.0) -> None:
        self.url, self.timeout = url.rstrip("/"), timeout

    def _call(self, path: str, body: Optional[bytes] = None) -> dict:
        with urllib.request.urlopen(urllib.request.Request(self.url + path, data=body), timeout=self.timeout) as r:
            return json.load(r)

    def detect(self, jpeg: bytes, keep: bool) -> list[dict]:
        return self._call("/detect?" + urllib.parse.urlencode({"keep": int(keep)}), jpeg)["detections"]

    def labels(self, add: Optional[list] = None, remove: Optional[list] = None) -> dict:
        body = json.dumps({"add": add or [], "remove": remove or []}).encode() if add or remove else None
        return self._call("/labels", body)

    def people(self) -> list[str]:
        return [p["name"] for p in self._call("/people")["people"]]


# The network detector picks from thousands of words and has one for any patch of a room ("king crab" at 0.82). Unprompted, only everyday
# household things are believed: the 80 the robot's own model knows, and these. Anything else must be searched for or be a custom label.
HOUSEHOLD = frozenset(LABELS) | frozenset("""
    armchair, basket, bathtub, blanket, blind, bookshelf, box, bucket, cabinet, calendar, camera, candle, carpet, chest of drawers,
    christmas tree, coat, coffee cup, coffee machine, coffee table, computer, computer monitor, computer mouse, curtain, cushion, desk,
    dinning table, dining table, dishwasher, door, drawer, fan, fireplace, flower, fridge, glass, glasses, guitar, hat, headphones, jacket,
    jar, jug, kettle, lamp, lamp shade, light switch, magazine, mirror, monitor, mug, notebook, paper, pen, phone, piano, picture frame,
    pillow, plant, plate, printer, radiator, remote control, rug, screen, shelf, shoe, smartphone, sofa, speaker, stairs, stool, table,
    teapot, television, towel, toy, tray, wallet, washing machine, watch, window, wok""".replace("\n", " ").split(", "))
HOUSEHOLD = frozenset(w.strip() for w in HOUSEHOLD)
WHOLE_SCENE = 0.85  # of the picture: a box this big names the place, not a thing in it


def sightings(found: Sequence[dict], width: int, height: int, wanted: Optional[str] = None) -> list[Sighting]:
    out = []
    for d in found:
        x0, y0, x1, y1 = d["box"]
        name = d.get("name")
        if not name and not d.get("custom") and d["label"] not in PEOPLE:
            sought = wanted and (wanted == d["label"] or d["label"].endswith(" " + wanted))
            if not sought and (d["label"] not in HOUSEHOLD or (x1 - x0) * (y1 - y0) > WHOLE_SCENE * width * height):
                continue
        out.append(Sighting("person" if name else d["label"], float(d["conf"]), (x0 / width, y0 / height, x1 / width, y1 / height), name, bool(d.get("custom"))))
    return out


class Eyes:
    """Two jobs on two threads: `grab_step` takes pictures (when one is asked for and the view is still, or now and then by itself), and
    `detect_step` sends them to the detector. The robot moves on as soon as a picture is taken; the answer follows."""

    def __init__(self, grab: Callable[[], Optional[bytes]], detector: Optional[Detector], camera: Camera,
                 clock: Callable[[], float] = time.monotonic, delay_s: float = CAMERA_DELAY_S, fps: float = 4.0,
                 own=None, pixels: Optional[Callable] = None) -> None:
        self.grab, self.detector, self.camera, self.clock, self.delay_s, self.every = grab, detector, camera, clock, delay_s, 1.0 / fps
        self.own, self.pixels = own, pixels
        self._network_after = 0.0
        self._own_next = 0.0
        self.poses = PoseHistory()
        self._lock = threading.Lock()
        self._events: list[tuple] = []
        self._pictures: queue.Queue = queue.Queue(maxsize=8)
        self._asked: Optional[tuple[int, float]] = None  # (shot, when)
        self._looking_around = True
        self._next = 0.0
        self._wanted: Optional[str] = None
        self._people: Sequence[str] = ()
        self.failures = 0
        self.frames = 0
        self.error = ""

    def moved_to(self, t: float, head) -> None:
        """Call every control tick with the pose the robot is at."""
        with self._lock:
            self.poses.add(t, head)

    def knows(self, what: str) -> bool:
        """Is this a person the detector knows by face? (Known once a person has been in view during a search for them.)"""
        want = what.strip().lower()
        return any(want == n or want in n.split() for n in [*self._people, *(self.own.known() if self.own else [])])

    def want(self, what: Optional[str]) -> None:
        self._wanted = what.strip().lower() if what else None

    def shoot(self, shot: int) -> None:
        with self._lock:
            self._asked = (shot, self.clock())

    def look_around(self, on: bool) -> None:
        self._looking_around = on

    def poll(self, head, now: float) -> list[tuple]:
        with self._lock:
            out, self._events = self._events, []
        return out

    def _turned(self, a, b) -> float:
        dot = sum(a[i][0] * b[i][0] for i in range(3))  # the angle between the two "forward" directions
        return math.degrees(math.acos(max(-1.0, min(1.0, dot))))

    def _moving(self, t: float, window: float, limit: float) -> bool:
        now_at, before = self.poses.at(t), self.poses.at(t - window)
        return now_at is None or before is None or self._turned(now_at, before) > limit

    def _event(self, *event) -> None:
        with self._lock:
            self._events.append(event)

    def grab_step(self) -> bool:
        """Take one picture if one is due. Returns whether it did."""
        now = self.clock()
        with self._lock:
            asked = self._asked
            if asked is not None:
                if self._moving(now - self.delay_s, STILL_S, STILL_DEG) and now - asked[1] < STILL_PATIENCE_S:
                    return False
            elif not self._looking_around or now < self._next:
                return False
        self._next = now + self.every
        try:
            jpeg = self.grab()
            if not jpeg:
                raise ValueError("the camera gave no frame")
            captured = self.clock() - self.delay_s  # counted from when the frame came back
        except Exception as e:  # the search notices that no picture comes
            self.failures += 1
            self.error = str(e)[:200]
            return False
        with self._lock:
            head = self.poses.at(captured)
            if head is None:
                return False  # the pose then is not known: the picture cannot be placed
            sharp = not self._moving(captured, 0.05, SMEAR_DEG)
        self._event("raw", Frame((), head, captured, sharp, None, jpeg))  # seeing does not wait for recognising
        if self._pictures.full():
            return False  # the detector is behind: leave the request standing
        shot = asked[0] if asked else None
        if shot is not None:  # say "taken" before the picture can be recognised: the answer must not arrive first
            with self._lock:
                if self._asked and self._asked[0] == shot:
                    self._asked = None
            self._event("taken", shot)
        try:
            pixels = self.pixels() if self.own else None
        except Exception as e:
            pixels, self.error = None, str(e)[:200]
        self._pictures.put_nowait((jpeg, head, captured, sharp, shot, pixels))  # only this thread adds, so there is room
        return True

    def detect_step(self, wait: float = 0.0) -> bool:
        """Recognise one waiting picture. Returns whether there was one."""
        try:
            item = self._pictures.get(timeout=wait) if wait else self._pictures.get_nowait()
            while self.own and item[4] is None and not self._pictures.empty():
                item = self._pictures.get_nowait()  # nobody asked for the old one: only the newest is worth the time
        except queue.Empty:
            return False
        jpeg, head, captured, sharp, shot, pixels = item
        try:
            width, height = jpeg_size(jpeg)
            if abs(width / height - self.camera.width / self.camera.height) > 0.01:
                raise ValueError(f"the camera frame is {width}x{height}, not the shape the lens model is for")
            found, can_see = self._by_network(jpeg), None
            if found is None:
                if not self.own or pixels is None:
                    raise ValueError(self.error or "nothing to recognise with")
                if shot is None and self.clock() < self._own_next:
                    return True
                self._own_next = self.clock() + OWN_EVERY_S
                found = self.own.detect(pixels, head, self.clock(), shot is not None)
                if found is None:
                    return True  # that was the faces' turn
                can_see, (height, width) = self.own.labels, pixels.shape[:2]
        except Exception as e:
            self.failures += 1
            self.error = str(e)[:200]
            if shot is not None:
                self._event("lost", shot)
            return True
        self.frames += 1
        self._event("frame", Frame(sightings(found, width, height, self._wanted), head, captured, sharp, shot, jpeg, can_see))
        return True

    def _by_network(self, jpeg: bytes) -> Optional[list[dict]]:
        """The network detector's answer, or None if there is none to be had just now and our own must do."""
        if self.detector is None or self.own and self.clock() < self._network_after:
            return None
        began = self.clock()
        try:
            found = self.detector.detect(jpeg, keep=False)
            if self._wanted and any(d["label"] == "person" for d in found):
                if not self._people:
                    self._people = [n.lower() for n in self.detector.people()]
                if any(self._wanted == n or self._wanted in n.split() for n in self._people):
                    found = self.detector.detect(jpeg, keep=True)  # names need a kept picture
        except Exception as e:  # the network or the detector
            if not self.own:
                raise
            self.error = str(e)[:200]
            self._network_after = self.clock() + RETRY_S
            return None
        if self.clock() - began > SLOW_S:
            self._network_after = self.clock() + RETRY_S
        return found

    def run(self, running: threading.Event) -> None:
        def recognise() -> None:
            while running.is_set():
                self.detect_step(wait=0.2)

        threading.Thread(target=recognise, daemon=True).start()
        while running.is_set():
            if not self.grab_step():
                time.sleep(0.02)
