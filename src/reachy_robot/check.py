"""Look, listen and report. Sends no movement command.

    python -m reachy_robot.check --detector http://HOST:8765
"""
from __future__ import annotations

import argparse
import math
import statistics
import time
from pathlib import Path

from reachy_governor.limits import load_profile
from reachy_world.geometry import Camera

from .eyes import Detector, jpeg_size
from .link import NotReady, check_start, daemon_status, motor_problem, read_present
from .session import ears_for, robot

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    parser = argparse.ArgumentParser(prog="reachy_robot.check")
    parser.add_argument("--detector", required=True)
    parser.add_argument("--profile", default="first_run")
    parser.add_argument("--frames", type=int, default=20)
    args = parser.parse_args()
    profile = load_profile(ROOT / "limits" / "reachy_mini_wireless.json", args.profile)
    detector = Detector(args.detector)
    with robot() as mini:
        time.sleep(1.0)
        present = read_present(mini)
        print("present:", ", ".join(f"{n} {math.degrees(v):.0f}" for n, v in present.positions.items()), f"| head {present.translation_m * 1000:.0f} mm from neutral")
        try:
            check_start(present, profile)
            print("start posture: ok")
        except NotReady as e:
            print("start posture:", e)
        print("motors:", motor_problem(daemon_status()) or "ready")
        ears = ears_for(mini, lambda reason: print("noise stop tripped:", reason))
        try:
            print(f"microphone: room calibrated, stop threshold {ears.calibrate():.1f} dBFS")
        except ValueError as e:
            print("microphone:", e)
        grabs, trips, found, size, detector_problem = [], [], {}, None, ""
        for _ in range(args.frames):
            a = time.monotonic()
            jpeg = mini.media.get_frame_jpeg()
            b = time.monotonic()
            if not jpeg:
                continue
            size = (*jpeg_size(jpeg), len(jpeg))
            grabs.append((b - a) * 1000)
            if detector_problem:
                continue
            try:
                for d in detector.detect(jpeg, keep=False):
                    found[d["label"]] = max(found.get(d["label"], 0), d["conf"])
                trips.append((time.monotonic() - b) * 1000)
            except OSError as e:
                detector_problem = str(e)
        if not grabs:
            print("camera: no frames")
            return
        lens = Camera.wireless()
        print(f"camera: {size[0]}x{size[1]} JPEG, {size[2] // 1000} KB; lens model is for {lens.width}x{lens.height}")
        print(f"grab and encode: median {statistics.median(grabs):.0f} ms")
        if detector_problem or not trips:
            print("detector: not reached:", detector_problem)
            return
        print(f"detector round trip: median {statistics.median(trips):.0f} ms")
        print("seen:", ", ".join(f"{k} {v:.2f}" for k, v in sorted(found.items(), key=lambda kv: -kv[1])[:12]) or "nothing")


if __name__ == "__main__":
    main()
