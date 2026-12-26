import json
import math
from pathlib import Path

import pytest

from reachy_bridge.body import RobotBody
from reachy_bridge.express import Library
from reachy_governor.clearance import Clearance
from reachy_governor.governor import Governor
from reachy_governor.limits import load_profile
from reachy_world.geometry import Camera, head_rotation

ROOT = Path(__file__).resolve().parents[1]
PROFILE = load_profile(ROOT / "limits" / "reachy_mini_wireless.json", "fast")


def recording(folder, name, yaw=20.0, period=2.0, antenna=3.0, seconds=2.0):
    times = [i * 0.02 for i in range(int(seconds / 0.02) + 1)]
    frames = []
    for t in times:
        r = head_rotation(yaw * math.sin(2 * math.pi * t / period), 0, 0)
        head = [[*r[0], 0.02], [*r[1], 0.0], [*r[2], 0.01], [0, 0, 0, 1]]
        frames.append({"head": head, "antennas": [-antenna, antenna], "body_yaw": 0.0})
    (folder / f"{name}.json").write_text(json.dumps({"description": name, "time": times, "set_target_data": frames}))


def make(tmp_path):
    table = Clearance(ROOT / "limits" / "reachy_mini_head_body.clr")
    g = Governor(PROFILE.limits, PROFILE.dt, PROFILE.stale_after_s, {n: 0.0 for n in PROFILE.limits}, 0.0, PROFILE.workspace_ok, table)
    body = RobotBody(g, table, Camera.wireless(), lambda head, now: None, lambda s: None)
    body.library = Library(tmp_path)
    return g, body


def run(g, body, seconds, t=0.0):
    seen = []
    for _ in range(int(seconds / PROFILE.dt)):
        t += PROFILE.dt
        body.step(t)
        seen.append(dict(g.positions))
    return seen


def test_a_recording_plays_inside_the_limits_and_comes_back(tmp_path):
    recording(tmp_path, "yes1")
    g, body = make(tmp_path)
    assert body.expression("yes") and body.performing and not body.expression("nope")
    seen = run(g, body, 8.0)
    assert not body.performing and body.poll() == []
    assert max(p["head_yaw"] for p in seen) > math.radians(12)
    assert math.radians(120) < max(p["antenna_left"] for p in seen) <= PROFILE.limits["antenna_left"].hi
    assert all(abs(v) < math.radians(1.5) for v in g.positions.values())


def test_a_fast_one_is_slowed_and_stop_ends_it(tmp_path):
    recording(tmp_path, "rage1", yaw=40.0, period=0.8, antenna=0.0)
    g, body = make(tmp_path)
    assert body.library.load("rage1").stretch(g.speed_limit) == pytest.approx(2.0)
    body.expression("rage1")
    run(g, body, 0.5)
    body.hold()
    assert not body.performing
