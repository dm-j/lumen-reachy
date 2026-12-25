"""Measure the camera (operator-run, on the robot): `python -m reachy_robot.camtest`.

The head turns to known angles in front of a still scene and takes a picture at each, then sweeps once while taking pictures all the way.
`tools/camera_fit.py` works out the focal length and the delay from them. The pictures are of the room: they stay in logs/, outside git.
"""
from __future__ import annotations

import json
import math
import sys
import threading
import time
from typing import Callable

from reachy_governor.clearance import Clearance
from reachy_governor.governor import Governor
from reachy_governor.limits import load_profile

from .link import MotorLink, NotReady, PoseTrim, check_start, daemon_status, motor_problem, read_present
from .session import robot
from .steptest import ROOT, with_head_awake

# (head_yaw, head_pitch) in degrees. Small turns, so that neighbouring pictures overlap widely.
STILLS = ((0, 0), (5, 0), (10, 0), (0, 0), (-5, 0), (-10, 0), (0, 0), (0, 5), (0, 10), (0, 0), (0, -5), (0, -10), (0, 0))
SWEEP = ((-14, 0), (14, 0), (-14, 0), (0, 0))
SPEED = 12.0  # degrees a second
SETTLE_S = 2.0  # at rest this long before a still: the correction needs about a second
LOST_DEG = 25.0


class Mover:
    """Takes the head to a pose under the governor, noting where the head is at every tick."""

    def __init__(self, governor: Governor, send: Callable[[dict], None], read: Callable[[], tuple], trim,
                 clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep,
                 problem: Callable[[], object] = lambda: None) -> None:
        self.governor, self.send, self.read, self.trim = governor, send, read, trim
        self.clock, self.sleep, self.problem = clock, sleep, problem
        self.poses: list = []  # (t, 3x3 rotation of the head as the motors report it)
        self._check_at = 0.0

    def go(self, yaw: float, pitch: float, hold_s: float = 0.0, speed: float = SPEED) -> None:
        g = self.governor
        goal = {"head_yaw": math.radians(yaw), "head_pitch": math.radians(pitch), "head_roll": 0.0}
        aim = {n: g.positions[n] for n in goal}
        held, end = 0.0, self.clock() + 30.0
        while True:
            now = self.clock()
            step = math.radians(speed) * g.dt
            aim = {n: v + max(-step, min(step, goal[n] - v)) for n, v in aim.items()}
            g.set_targets(aim, now)
            positions = g.step(now)
            present, rotation = self.read()
            self.poses.append((now, rotation))
            arrived = all(abs(positions[n] - goal[n]) < math.radians(0.5) and abs(g.velocities[n]) < math.radians(0.2) for n in goal)
            self.trim.update(now, positions, present, arrived)
            self.send(self.trim.apply(positions))
            if g.tripped:
                raise RuntimeError(f"stopped: {g.trip_reason}")
            if any(abs(present[n] - positions[n]) > math.radians(LOST_DEG) for n in goal):
                raise RuntimeError("the head is not following")
            if now >= self._check_at:
                self._check_at = now + 0.5
                problem = self.problem()
                if problem:
                    raise RuntimeError(str(problem))
            if arrived:
                held += g.dt
                if held >= hold_s:
                    return
            if now > end:
                raise RuntimeError("the head did not get there")
            self.sleep(g.dt)


def capture(mover: Mover, grab: Callable[[], bytes], folder, tell: Callable[[str], None]) -> dict:
    shots: list = []

    def take(kind: str) -> None:
        jpeg = grab()
        t = mover.clock()
        if jpeg:
            name = f"{kind}-{len(shots):03d}.jpg"
            (folder / name).write_bytes(jpeg)
            shots.append({"file": name, "kind": kind, "t": t})

    for i, (yaw, pitch) in enumerate(STILLS):
        tell(f"picture {i + 1} of {len(STILLS)}: yaw {yaw:+d}, pitch {pitch:+d}")
        mover.go(yaw, pitch, hold_s=SETTLE_S)
        take("still")
    tell("sweeping")
    mover.go(*SWEEP[0], hold_s=SETTLE_S)
    moving = threading.Event()
    moving.set()

    def keep_taking() -> None:
        while moving.is_set():
            take("sweep")
            mover.sleep(0.05)

    camera = threading.Thread(target=keep_taking, daemon=True)
    camera.start()
    try:
        for pose in SWEEP[1:]:
            mover.go(*pose)
    finally:
        moving.clear()
        camera.join(timeout=2.0)
    mover.go(0, 0, hold_s=1.0)
    data = {"shots": shots, "poses": [[t, r] for t, r in mover.poses]}
    (folder / "data.json").write_text(json.dumps(data))
    return data


def main() -> int:
    profile = load_profile(ROOT / "limits" / "reachy_mini_wireless.json", "first_run")
    folder = ROOT / "logs" / f"camera-{time.strftime('%Y%m%d-%H%M%S')}"
    with robot() as mini:
        time.sleep(1.0)
        status = daemon_status()
        mode = (status.get("backend_status") or {}).get("motor_control_mode")
        if status.get("state") != "running" or mode not in ("disabled", "enabled"):
            print("start with the daemon running", file=sys.stderr)
            return 2
        print("The robot should face a still scene with some detail (a bookshelf, say), a metre or more away, with nobody moving in it.")

        def run() -> int:
            time.sleep(1.0)
            present = read_present(mini)
            try:
                check_start(present, profile)
            except NotReady as e:
                print("not starting:", e)
                return 2
            table = Clearance(ROOT / "limits" / "reachy_mini_head_body.clr")
            governor = Governor(profile.limits, profile.dt, profile.stale_after_s, present.positions, time.monotonic(), profile.workspace_ok, table)

            def read() -> tuple:
                pose = mini.get_current_head_pose()
                return read_present(mini).positions, [[float(pose[i][j]) for j in range(3)] for i in range(3)]

            mover = Mover(governor, MotorLink(mini, present).send, read, PoseTrim(PoseTrim.HEAD, profile.limits, table),
                          problem=lambda: motor_problem(daemon_status()))
            folder.mkdir(parents=True, exist_ok=True)
            data = capture(mover, mini.media.get_frame_jpeg, folder, print)
            print(f"{len(data['shots'])} pictures in {folder}")
            return 0

        return with_head_awake(mini, input, print, run, awake=mode == "enabled")


if __name__ == "__main__":
    sys.exit(main())
