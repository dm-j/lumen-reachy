"""Everything between a body and the real robot, shared by the bridge (`__main__`) and the console: governor, ears, eyes, motors.

Build it with the head already awake and in a starting posture. `start()` runs the camera and watches the motors; each control tick is
`before(now)`, `positions = body.step(now)`, `after(now, positions)`.
"""
from __future__ import annotations

import math
import threading
import time
from pathlib import Path

from reachy_bridge.express import Library
from reachy_governor.clearance import Clearance
from reachy_governor.governor import Governor
from reachy_world.geometry import Camera, head_rotation

from .body import HardwareBody
from .eyes import Detector, Eyes
from .faces import Faces
from .link import MotorLink, MotorWatch, NotReady, PoseTrim, check_start, read_present
from .movelog import MoveLog
from .onboard import Onboard
from .session import ears_for
from .steptest import Deaf

ROOT = Path(__file__).resolve().parents[2]
LIMITS = ROOT / "limits" / "reachy_mini_wireless.json"
CLEARANCE = ROOT / "limits" / "reachy_mini_head_body.clr"
MODELS = ROOT / "models"
MODEL = MODELS / "yolox_nano.onnx"
PEOPLE_DIR = ROOT / "data" / "people"  # copied here by the operator's say-so; never in git


def head_of(positions) -> object:
    return head_rotation(*(math.degrees(v) for v in (positions["body_yaw"] + positions["head_yaw"], positions["head_pitch"], positions["head_roll"])))


class Rig:
    def __init__(self, mini, profile, detector_url: str, noise_stop: bool) -> None:  # detector_url "": our own only
        present = read_present(mini)
        check_start(present, profile)
        self.mini = mini
        camera, table = Camera.wireless(), Clearance(CLEARANCE)
        self.governor = Governor(profile.limits, profile.dt, profile.stale_after_s, present.positions, time.monotonic(), profile.workspace_ok, table)
        if noise_stop:
            self.ears = ears_for(mini, self.governor.trip)
            print(f"calibrating the noise stop: stay quiet ... threshold {self.ears.calibrate():.1f} dBFS", flush=True)
        else:
            self.ears = Deaf()
        faces = Faces(MODELS, PEOPLE_DIR) if (MODELS / "faces.onnx").exists() and (MODELS / "face_id.onnx").exists() else None
        own = Onboard(MODEL, faces) if MODEL.exists() else None
        if own is None and not detector_url:
            raise NotReady(f"nothing to recognise with: give --detector, or put the model at {MODEL} (tools/fetch_model.py)")
        print("recognition:", " then ".join(([detector_url] if detector_url else []) + (["on the robot"] if own else [])), flush=True)
        if own:
            print(f"faces on the robot: {'no models' if faces is None else f'{len(faces.people)} known'}", flush=True)
        self.eyes = Eyes(mini.media.get_frame_jpeg, Detector(detector_url, timeout=1.5 if own else 3.0) if detector_url else None, camera,
                         own=own, pixels=mini.media.get_frame)
        self.body = HardwareBody(self.governor, table, camera, self.eyes, self.ears)
        self.body.library = Library.installed()
        self.governor.step(time.monotonic())  # catch the clock up with whatever took time
        self.link = MotorLink(mini, present)
        self.trim = PoseTrim(PoseTrim.HEAD + ("body_yaw",), profile.limits, table)
        (ROOT / "logs").mkdir(exist_ok=True)
        self._file = open(ROOT / "logs" / f"moves-{time.strftime('%Y%m%d-%H%M%S')}.csv", "w", newline="")
        self.movelog = MoveLog(self._file, profile.name)
        self._running = threading.Event()

    def start(self) -> None:
        self._running.set()
        threading.Thread(target=self.eyes.run, args=(self._running,), daemon=True).start()
        threading.Thread(target=self._watch_motors, daemon=True).start()

    def _watch_motors(self) -> None:
        watch = MotorWatch()
        while self._running.is_set():
            problem = watch.problem()
            if problem and self._running.is_set():
                self.governor.trip("hardware_error: " + problem)
            time.sleep(0.5)

    def before(self, now: float) -> None:
        self.ears.pump(now)

    def after(self, now: float, positions: dict) -> None:
        here = read_present(self.mini).positions
        self.eyes.moved_to(now, head_of(here))  # where it IS: the motors stop short of what they are told
        resting = not self.body.performing and all(abs(self.governor.velocities[n]) < math.radians(0.5) for n in self.trim.trims)
        self.trim.update(now, positions, here, resting, self.governor.tripped)
        sent = self.trim.apply(positions)
        self.link.send(sent)
        self.movelog.record(now, sent, here)
        apart = self.link.diverged(now)
        if apart:
            self.governor.trip("hardware_error: " + apart)

    def close(self) -> None:
        self._running.clear()
        self._file.close()
