"""Run the robot: the bridge on loopback, the governor, ears, eyes and motors.

    python -m reachy_robot --detector http://HOST:8765 [--profile first_run] [--port 8770] [--allow-login you@example]

The motors must already be enabled and the robot in a neutral posture: this program never wakes it, and refuses to take over otherwise.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import math
import sys
import threading
import time
from pathlib import Path

from reachy_bridge.bridge import BridgeConfig
from reachy_bridge.serve import serve
from reachy_governor.clearance import Clearance
from reachy_governor.governor import Governor
from reachy_governor.limits import load_profile
from reachy_world.geometry import Camera, head_rotation

from .body import HardwareBody
from .eyes import Detector, Eyes
from .movelog import MoveLog
from .link import MotorLink, PoseTrim, check_start, daemon_status, motor_problem, read_present
from .session import ears_for, robot

ROOT = Path(__file__).resolve().parents[2]
LIMITS = ROOT / "limits" / "reachy_mini_wireless.json"


def head_of(positions) -> object:
    return head_rotation(*(math.degrees(v) for v in (positions["body_yaw"] + positions["head_yaw"], positions["head_pitch"], positions["head_roll"])))


def main() -> int:
    parser = argparse.ArgumentParser(prog="reachy_robot")
    parser.add_argument("--detector", required=True)
    parser.add_argument("--profile", default="first_run", choices=("first_run", "padded"))
    parser.add_argument("--port", type=int, default=8770)
    parser.add_argument("--allow-login", default="")
    args = parser.parse_args()
    profile = load_profile(LIMITS, args.profile)
    with robot() as mini:
        time.sleep(1.0)
        problem = motor_problem(daemon_status())
        if problem:
            print("not starting:", problem, file=sys.stderr)
            return 2
        present = read_present(mini)
        check_start(present, profile)
        camera = Camera.wireless()
        governor = Governor(profile.limits, profile.dt, profile.stale_after_s, present.positions, time.monotonic(), profile.workspace_ok,
                            Clearance(ROOT / "limits" / "reachy_mini_head_body.clr"))
        ears = ears_for(mini, governor.trip)
        print(f"calibrating the noise stop: stay quiet ... threshold {ears.calibrate():.1f} dBFS", flush=True)
        eyes = Eyes(mini.media.get_frame_jpeg, Detector(args.detector), camera)
        body = HardwareBody(governor, Clearance(ROOT / "limits" / "reachy_mini_head_body.clr"), camera, eyes, ears)
        governor.step(time.monotonic())  # catch the clock up with the calibration
        link = MotorLink(mini, present)
        running = threading.Event()
        running.set()
        threading.Thread(target=eyes.run, args=(running,), daemon=True).start()

        def watch_motors() -> None:
            while running.is_set():
                try:
                    problem = motor_problem(daemon_status())
                except Exception as e:
                    problem = f"the daemon does not answer: {e}"
                if problem:
                    governor.trip("hardware_error: " + problem)
                time.sleep(0.5)

        threading.Thread(target=watch_motors, daemon=True).start()

        def before(now: float) -> None:
            ears.pump(now)

        trim = PoseTrim(PoseTrim.HEAD + ("body_yaw",), profile.limits, Clearance(ROOT / "limits" / "reachy_mini_head_body.clr"))

        (ROOT / "logs").mkdir(exist_ok=True)
        moves = open(ROOT / "logs" / f"moves-{time.strftime('%Y%m%d-%H%M%S')}.csv", "w", newline="")
        movelog = MoveLog(moves, args.profile)

        def after(now: float, positions: dict) -> None:
            here = read_present(mini).positions
            eyes.moved_to(now, head_of(here))  # where it IS: the motors stop short of what they are told
            resting = all(abs(governor.velocities[n]) < math.radians(0.5) for n in trim.trims)
            trim.update(now, positions, here, resting, governor.tripped)
            sent = trim.apply(positions)
            link.send(sent)
            movelog.record(now, sent, here)
            apart = link.diverged(now)
            if apart:
                governor.trip("hardware_error: " + apart)

        cfg = BridgeConfig(robot_name="reachy", profile=args.profile, limits_sha256=hashlib.sha256(LIMITS.read_bytes()).hexdigest())
        print(f"ready on 127.0.0.1:{args.port}, profile {args.profile}", flush=True)
        try:
            asyncio.run(serve(body, profile.dt, args.port, cfg, before, after, args.allow_login))
        except KeyboardInterrupt:
            pass
        finally:
            running.clear()
            moves.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
