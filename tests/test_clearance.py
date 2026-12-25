import math
import random
from pathlib import Path

import pytest

from reachy_governor.clearance import Clearance
from reachy_governor.governor import Governor
from reachy_governor.limits import load_profile

ROOT = Path(__file__).resolve().parent.parent
TABLE = Clearance(ROOT / "limits" / "reachy_mini_head_body.clr")
HEAD = ("head_yaw", "head_pitch", "head_roll")
MARGIN = 0.003


def make(profile_name="padded", clearance=TABLE, start=None, cone=True):
    p = load_profile(ROOT / "limits" / "reachy_mini_wireless.json", profile_name)
    initial = {n: 0.0 for n in p.limits}
    initial.update(start or {})
    return p, Governor(p.limits, p.dt, p.stale_after_s, initial, 0.0, p.workspace_ok if cone else None, clearance, MARGIN)


def d(g):
    return TABLE(*(g.positions[n] for n in HEAD))


def fuzz(profile_name, clearance, seed, ticks=20000, cone=True):
    """Hostile driving: corners of the workspace, reversals, holds, noise trips and stalls. Returns the closest the head came and the governor."""
    p, g = make(profile_name, clearance, cone=cone)
    rng = random.Random(seed)
    now, closest = 0.0, math.inf
    targets = {}
    for i in range(ticks):
        now += p.dt if rng.random() > 0.002 else 0.5  # now and then the caller stalls
        if rng.random() < 0.02 or not targets:
            targets = {n: rng.choice((lim.lo, lim.hi, rng.uniform(lim.lo, lim.hi))) for n, lim in p.limits.items()}
        r = rng.random()
        if r < 0.003:
            g.trip("noise")
        elif r < 0.006:
            g.hold()
        if g.tripped and rng.random() < 0.02:
            try:
                g.reset_trip()
            except ValueError:
                pass
        if rng.random() < 0.9:
            g.set_targets(targets, now)
        g.step(now)
        closest = min(closest, d(g))
    return closest, g


@pytest.mark.parametrize("profile", ["padded", "first_run"])
@pytest.mark.parametrize("seed", range(4))
def test_no_output_ever_comes_closer_than_the_margin(profile, seed):
    closest, g = fuzz(profile, TABLE, seed)
    assert closest >= MARGIN - 1e-9 and g.guard_events == 0


@pytest.mark.parametrize("seed", range(3))
def test_it_holds_without_the_tilt_cone_too(seed):
    closest, g = fuzz("padded", TABLE, seed, cone=False)
    assert closest >= MARGIN - 1e-9 and g.blocked > 0 and g.guard_events == 0


def test_the_same_driving_does_collide_without_the_filter():
    assert min(fuzz("padded", None, seed, cone=False)[0] for seed in range(3)) < 0


def test_it_stops_short_and_can_leave_again():
    p, g = make(cone=False)
    now = 0.0

    def drive(yaw, pitch, roll, seconds=6.0):
        nonlocal now
        for _ in range(int(seconds / p.dt)):
            now += p.dt
            g.set_targets({"head_yaw": math.radians(yaw), "head_pitch": math.radians(pitch), "head_roll": math.radians(roll)}, now)
            g.step(now)

    drive(50, 34, -34)
    assert g.blocked > 0 and MARGIN - 1e-9 <= d(g) < 0.012  # near the limit, not stopped far short of it
    assert math.degrees(g.positions["head_yaw"]) > 15
    drive(0, 0, 0)
    assert all(abs(g.positions[n]) < 1e-3 for n in HEAD)


def test_starting_too_close_it_may_only_move_away():
    start = {"head_yaw": math.radians(45), "head_pitch": math.radians(30), "head_roll": math.radians(-20)}
    p, g = make(start=start, cone=False)
    first = d(g)
    assert first < MARGIN
    now, closest = 0.0, first
    for i in range(800):
        now += p.dt
        g.set_targets({"head_pitch": math.radians(34)} if i < 300 else {n: 0.0 for n in HEAD}, now)
        g.step(now)
        closest = min(closest, d(g))
    assert closest >= first - 1e-9 and d(g) > 0.015


def test_the_table_refuses_what_it_does_not_cover():
    assert TABLE(math.radians(70), 0, 0) == -math.inf
    assert TABLE(0, 0, 0) == pytest.approx(0.018, abs=0.001)
