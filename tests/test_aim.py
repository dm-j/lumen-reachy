import math
import random

import pytest

from reachy_governor.aim import LookHere, plan, sdk_command
from reachy_world import Camera
from test_clearance import MARGIN, TABLE, d, make

CAM = Camera.wireless()


def run(g, look, p, seconds=20.0):
    closest = math.inf
    now = g._clock
    for _ in range(int(seconds / p.dt)):
        now += p.dt
        status = look.update(now)
        g.step(now)
        closest = min(closest, d(g))
        if status != "moving":
            return status, closest
    return "moving", closest


def look(g, p, az, el):
    one = LookHere(g, TABLE, CAM, az, el)
    status, closest = run(g, one, p)
    assert closest >= MARGIN - 1e-9 and g.guard_events == 0
    return status, one


def test_a_glance_is_the_heads_alone_and_a_turn_is_the_bodys():
    p, g = make()
    assert look(g, p, 12, 5)[0] == "centred" and abs(g.positions["body_yaw"]) < 1e-3
    assert look(g, p, 80, 0)[0] == "centred"
    assert math.degrees(g.positions["body_yaw"]) == pytest.approx(80, abs=1)
    assert abs(math.degrees(g.positions["head_yaw"])) < 1


def test_behind_is_seen_off_centre_or_refused_honestly():
    p, g = make()
    assert look(g, p, 140, 0)[0] == "in_view"
    assert look(g, p, 180, 0)[0] == "out_of_reach"


def test_down_and_to_the_side_is_reached_by_turning_the_body():
    p, g = make()
    assert look(g, p, 60, -22)[0] == "centred"
    assert abs(math.degrees(g.positions["head_yaw"])) < 5


def test_steeper_than_the_head_can_go_is_in_view_if_near():
    p, g = make()
    assert look(g, p, 0, -40)[0] == "in_view"
    assert look(g, p, 0, -75)[0] == "out_of_reach"


@pytest.mark.parametrize("seed", range(3))
def test_anywhere_from_anywhere_always_ends_and_never_touches(seed):
    p, g = make()
    rng = random.Random(seed)
    verdicts, promised = [], 0
    for _ in range(60):
        status, one = look(g, p, rng.uniform(-180, 180), rng.uniform(-55, 45))
        assert status in ("centred", "in_view", "out_of_reach")
        verdicts.append(status)
        promised += one.plan.verdict != "out_of_reach" and status == "out_of_reach"
    assert promised == 0 and verdicts.count("centred") > 10


def test_a_noise_trip_stops_head_and_body():
    p, g = make()
    one = LookHere(g, TABLE, CAM, 110, -25)
    run(g, one, p, seconds=0.6)
    assert abs(g.velocities["body_yaw"]) > 0.1
    g.trip("noise")
    status, closest = run(g, one, p, seconds=1.0)
    now = g._clock
    for _ in range(300):
        now += p.dt
        g.step(now)
    assert status == "stopped" and closest >= MARGIN - 1e-9


@pytest.mark.parametrize("after_s", [0.2, 0.5, 1.0, 1.5, 2.5])
def test_a_stop_does_not_swing_the_body_back(after_s):
    p, g = make()
    one = LookHere(g, TABLE, CAM, 110, 0)
    run(g, one, p, seconds=after_s)
    heading = 1 if g.velocities["body_yaw"] > 0 else -1
    g.trip("noise")
    now, at, furthest, back = g._clock, g.positions["body_yaw"], 0.0, 0.0
    for _ in range(800):
        now += p.dt
        g.step(now)
        gone = heading * (g.positions["body_yaw"] - at)
        furthest = max(furthest, gone)
        back = max(back, furthest - gone)
    assert math.degrees(back) < 1.5
    assert all(abs(v) < 1e-3 for v in g.velocities.values()) and g.guard_events == 0


def test_what_the_sdk_is_told():
    assert sdk_command({"head_roll": 0.0, "head_pitch": 0.1, "body_yaw": 1.0, "head_yaw": -0.2}) == (0.0, 0.1, pytest.approx(0.8), 1.0)
