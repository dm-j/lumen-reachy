"""Run the robot for a host: the bridge on loopback, with the head woken before and put to sleep after.

    python -m reachy_robot --detector http://HOST:8765 [--profile first_run] [--port 8770] [--allow-login you@example]

`--noise-stop` adds the stop on a loud noise, a development and debugging safeguard (operator, 2026-12-25): it cannot live with speech.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import sys
import time

from reachy_bridge.bridge import BridgeConfig
from reachy_bridge.serve import serve
from reachy_governor.limits import load_profile

from .console import Lines, run_awake
from .rig import LIMITS, Rig


def main() -> int:
    parser = argparse.ArgumentParser(prog="reachy_robot")
    parser.add_argument("--detector", required=True)
    parser.add_argument("--profile", default="first_run", choices=("first_run", "padded"))
    parser.add_argument("--port", type=int, default=8770)
    parser.add_argument("--allow-login", default="")
    parser.add_argument("--noise-stop", action="store_true", help="debugging: also stop on a loud noise")
    args = parser.parse_args()
    profile = load_profile(LIMITS, args.profile)

    def session(mini, lines) -> int:
        rig = Rig(mini, profile, args.detector, noise_stop=args.noise_stop)
        cfg = BridgeConfig(robot_name="reachy", profile=args.profile, limits_sha256=hashlib.sha256(LIMITS.read_bytes()).hexdigest())
        rig.start()
        print(f"ready on 127.0.0.1:{args.port}, profile {args.profile}; Ctrl-C ends", flush=True)
        try:
            asyncio.run(serve(rig.body, profile.dt, args.port, cfg, rig.before, rig.after, args.allow_login))
        except KeyboardInterrupt:
            pass
        finally:
            rig.close()
        return 0

    return run_awake(Lines(sys.stdin), session)


if __name__ == "__main__":
    sys.exit(main())
