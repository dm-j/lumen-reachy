"""Drive the governor against the Reachy Mini daemon running in SIMULATION (`reachy-mini-daemon --sim --headless`), over its REST API, and check what the
simulated robot actually does against the limits.

NOT for a real robot: refuses any host other than loopback. Needs only the standard library plus this repo's `src` on the path:

    PYTHONPATH=src python tools/sim_run.py --profile first_run --seconds 20

What it does: asks the daemon to wake up (the sleep pose has the antennas near +-175 degrees, outside any sane limit), reads the PRESENT pose, starts the
governor from it, checks each axis's sign and units with a small move, then streams adversarial targets at the profile's rate and records where the
simulated robot really is. Exit code 0 only if nothing exceeded a limit.
"""

from __future__ import annotations

import argparse
import http.client
import json
import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from reachy_governor import Governor  # noqa: E402
from reachy_governor.limits import AXES, load_profile  # noqa: E402

LIMITS_FILE = Path(__file__).resolve().parent.parent / "limits" / "reachy_mini_wireless.json"


class Daemon:
    def __init__(self, host: str, port: int) -> None:
        if host not in ("127.0.0.1", "localhost", "::1"):
            raise SystemExit("refusing: this tool is for the simulator on loopback only")
        self.conn = http.client.HTTPConnection(host, port, timeout=5)
        self.errors = 0

    def get(self, path: str):
        self.conn.request("GET", "/api" + path)
        r = self.conn.getresponse()
        body = r.read()
        return json.loads(body) if body else None

    def post(self, path: str, payload=None):
        body = json.dumps(payload).encode() if payload is not None else b""
        self.conn.request("POST", "/api" + path, body=body, headers={"Content-Type": "application/json"})
        r = self.conn.getresponse()
        data = r.read()
        if r.status >= 400:
            self.errors += 1
        return json.loads(data) if data else None

    def present(self) -> dict[str, float]:
        h = self.get("/state/present_head_pose")
        a = self.get("/state/present_antenna_joint_positions")
        return {"head_yaw": h["yaw"], "head_pitch": h["pitch"], "head_roll": h["roll"], "antenna_left": a[0], "antenna_right": a[1],
                "body_yaw": self.get("/state/present_body_yaw")}

    def command(self, p: dict[str, float]) -> str:
        r = self.post("/move/set_target", {
            "target_head_pose": {"x": 0.0, "y": 0.0, "z": 0.0, "roll": p["head_roll"], "pitch": p["head_pitch"], "yaw": p["head_yaw"]},
            "target_antennas": [p["antenna_left"], p["antenna_right"]],
            "target_body_yaw": 0.0,
        })
        return (r or {}).get("status", "?")

    def wake_up(self) -> None:
        self.post("/move/play/wake_up")
        time.sleep(1.0)
        for _ in range(100):
            if not self.get("/move/running"):
                return
            time.sleep(0.2)
        raise SystemExit("the wake-up move did not finish")


def wait_until(t: float) -> None:
    while time.perf_counter() < t:
        pass


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="first_run")
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--out", default=None, help="write the summary as JSON here")
    args = ap.parse_args()

    prof = load_profile(LIMITS_FILE, args.profile)
    d = Daemon("127.0.0.1", args.port)
    d.wake_up()
    start = d.present()
    print("present pose after wake-up (degrees):", {k: round(math.degrees(v), 2) for k, v in start.items()})
    initial = {n: start[n] for n in AXES}
    t0 = time.perf_counter()
    g = Governor(prof.limits, prof.dt, prof.stale_after_s, initial, now=t0, workspace_ok=prof.workspace_ok)

    # ---- sign and unit check: one axis at a time, a small move, in the simulator ---------------------------------------------------
    signs = {}
    for axis in AXES:
        target = min(0.5 * prof.limits[axis].hi, math.radians(15))
        t_end = time.perf_counter() + 2.5
        nxt = time.perf_counter()
        while time.perf_counter() < t_end:
            nxt += prof.dt
            now = time.perf_counter()
            g.set_targets({axis: target}, now)
            out = g.step(now)
            d.command({**start, **out})
            wait_until(nxt)
        reached = d.present()[axis]
        signs[axis] = {"asked_deg": round(math.degrees(target), 1), "present_deg": round(math.degrees(reached), 1)}
        t_end = time.perf_counter() + 2.5  # back to zero
        while time.perf_counter() < t_end:
            nxt += prof.dt
            now = time.perf_counter()
            g.set_targets({axis: initial[axis]}, now)
            d.command({**start, **g.step(now)})
            wait_until(nxt)
    print("sign and unit check (asked vs present, degrees):", signs)

    # ---- adversarial run ----------------------------------------------------------------------------------------------------------
    rng = random.Random(args.seed)
    worst_pos = {n: 0.0 for n in AXES}
    worst_lag = {n: 0.0 for n in AXES}
    worst_tilt = 0.0
    ticks = late = ignored = 0
    last_out = dict(initial)
    t_start = time.perf_counter()
    nxt = t_start
    while time.perf_counter() - t_start < args.seconds:
        nxt += prof.dt
        now = time.perf_counter()
        if rng.random() < rng.choice((0.02, 0.3, 1.0)):
            upd = {n: rng.choice((prof.limits[n].lo, prof.limits[n].hi, rng.uniform(prof.limits[n].lo, prof.limits[n].hi)))
                   for n in rng.sample(sorted(prof.limits), rng.randint(1, len(prof.limits)))}
            g.set_targets(upd, now)
        out = g.step(now)
        status = d.command({**start, **out})
        ignored += status != "ok"
        last_out = out
        ticks += 1
        if ticks % 10 == 0:  # read back the simulated robot every 100 ms
            pres = d.present()
            for n in AXES:
                worst_pos[n] = max(worst_pos[n], abs(pres[n]))
                worst_lag[n] = max(worst_lag[n], abs(pres[n] - out[n]))
            worst_tilt = max(worst_tilt, math.hypot(pres["head_pitch"], pres["head_roll"]))
            if abs(pres["body_yaw"]) > math.radians(0.5):
                print("WARNING: the body moved:", math.degrees(pres["body_yaw"]))
        if time.perf_counter() > nxt + prof.dt:
            late += 1
        wait_until(nxt)

    elapsed = time.perf_counter() - t_start
    over = {n: math.degrees(worst_pos[n] - prof.limits[n].hi) for n in AXES if worst_pos[n] > prof.limits[n].hi + math.radians(1.0)}
    summary = {
        "profile": args.profile, "seconds": round(elapsed, 1), "ticks": ticks, "rate_hz": round(ticks / elapsed, 1), "late_ticks": late,
        "http_errors": d.errors, "ignored_commands": ignored, "guard_events": g.guard_events, "rejected": g.rejected,
        "worst_present_deg": {n: round(math.degrees(v), 2) for n, v in worst_pos.items()},
        "limit_deg": {n: round(math.degrees(prof.limits[n].hi), 2) for n in AXES},
        "worst_commanded_vs_present_deg": {n: round(math.degrees(v), 2) for n, v in worst_lag.items()},
        "worst_tilt_deg": round(math.degrees(worst_tilt), 2),
        "exceeded_limit_by_deg": {n: round(v, 2) for n, v in over.items()},
        "sign_check": signs,
    }
    print(json.dumps(summary, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    ok = not over and g.guard_events == 0 and d.errors == 0
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
