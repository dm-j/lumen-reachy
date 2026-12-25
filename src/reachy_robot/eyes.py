"""The camera and the detector: frames go out to the detector, sightings come back stamped with the head pose at the moment of capture.

`look_once()` does one round trip (run it in a thread, or call it directly in tests). `see(head, now)` hands the control loop the newest result.
Frames are sent in search mode (nothing saved, no faces) unless a named person is being looked for and a person is in view.
"""
from __future__ import annotations

import json
import math
import threading
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

from reachy_world.geometry import Camera, PoseHistory
from reachy_world.memory import Sighting

CAMERA_DELAY_S = 0.08  # a frame handed over now was taken about this long ago; NOT MEASURED
SMEAR_DEG = 1.5  # the head turning more than this in 50 ms: the picture is not to be trusted for "it is not there"


@dataclass(frozen=True)
class Frame:
    sightings: Sequence[Sighting]
    head: object  # rotation at capture
    captured: float
    sharp: bool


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

    def people(self) -> list[str]:
        return [p["name"] for p in self._call("/people")["people"]]


def sightings(found: Sequence[dict], width: int, height: int) -> list[Sighting]:
    out = []
    for d in found:
        x0, y0, x1, y1 = d["box"]
        name = d.get("name")
        out.append(Sighting("person" if name else d["label"], float(d["conf"]), (x0 / width, y0 / height, x1 / width, y1 / height), name))
    return out


class Eyes:
    def __init__(self, grab: Callable[[], Optional[bytes]], detector: Detector, camera: Camera,
                 clock: Callable[[], float] = time.monotonic, delay_s: float = CAMERA_DELAY_S) -> None:
        self.grab, self.detector, self.camera, self.clock, self.delay_s = grab, detector, camera, clock, delay_s
        self.poses = PoseHistory()
        self._lock = threading.Lock()
        self._latest: Optional[Frame] = None
        self._wanted: Optional[str] = None
        self._people: Sequence[str] = ()
        self.failures = 0
        self.frames = 0
        self.error = ""

    def moved_to(self, t: float, head) -> None:
        """Call every control tick with the pose the robot is at."""
        with self._lock:
            self.poses.add(t, head)

    def want(self, what: Optional[str]) -> None:
        self._wanted = what.strip().lower() if what else None

    def _smeared(self, t: float, head) -> bool:
        before = self.poses.at(t - 0.05)
        if before is None:
            return False
        # angle between the two "forward" directions
        dot = sum(head[i][0] * before[i][0] for i in range(3))
        return math.degrees(math.acos(max(-1.0, min(1.0, dot)))) > SMEAR_DEG

    def look_once(self) -> Optional[Frame]:
        try:
            captured = self.clock() - self.delay_s
            jpeg = self.grab()
            if not jpeg:
                raise ValueError("the camera gave no frame")
            width, height = jpeg_size(jpeg)
            if abs(width / height - self.camera.width / self.camera.height) > 0.01:
                raise ValueError(f"the camera frame is {width}x{height}, not the shape the lens model is for")
            found = self.detector.detect(jpeg, keep=False)
            if self._wanted and any(d["label"] == "person" for d in found):
                if not self._people:
                    self._people = [n.lower() for n in self.detector.people()]
                if any(self._wanted == n or self._wanted in n.split() for n in self._people):
                    found = self.detector.detect(jpeg, keep=True)  # names need a kept picture
        except Exception as e:  # the camera or the network: the search notices it is blind and stops
            self.failures += 1
            self.error = str(e)[:200]
            return None
        with self._lock:
            head = self.poses.at(captured)
            if head is None:
                return None  # the pose then is not known: the frame cannot be placed
            frame = Frame(sightings(found, width, height), head, captured, not self._smeared(captured, head))
            self._latest = frame
        self.frames += 1
        return frame

    def see(self, head, now: float) -> Optional[Frame]:
        with self._lock:
            frame, self._latest = self._latest, None
        return frame

    def run(self, running: threading.Event, fps: float = 8.0) -> None:
        while running.is_set():
            started = time.monotonic()
            self.look_once()
            time.sleep(max(0.01, 1.0 / fps - (time.monotonic() - started)))
