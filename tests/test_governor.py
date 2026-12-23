"""Adversarial tests for the motion governor. The limit numbers here are SYNTHETIC test values, not the robot's real limits."""

import math
import random

import pytest

from reachy_governor import AxisLimits, Governor

DT = 0.01
EPS = 1e-6  # relative tolerance for floating point in the bound checks

YAW = AxisLimits(lo=-1.0, hi=1.0, vmax=2.0, amax=10.0, jmax=200.0)
PITCH = AxisLimits(lo=-0.5, hi=0.5, vmax=1.0, amax=5.0, jmax=100.0)
LIMITS = {"yaw": YAW, "pitch": PITCH}


def make(limits=None, stale=0.5, workspace_ok=None, initial=None):
    limits = limits or LIMITS
    initial = initial or {n: 0.0 for n in limits}
    return Governor(limits, DT, stale, initial, now=0.0, workspace_ok=workspace_ok)


class Watcher:
    """Checks every hard limit after every tick, using only what the governor outputs."""

    def __init__(self, g, limits):
        self.g, self.limits = g, limits
        self.prev_acc = {n: 0.0 for n in limits}
        self.prev_pos = dict(g.positions)
        self.max_dpos = 0.0

    def check(self):
        pos, vel, acc = self.g.positions, self.g.velocities, self.g.accelerations
        for n, lim in self.limits.items():
            assert lim.lo - 1e-12 <= pos[n] <= lim.hi + 1e-12, f"{n} position {pos[n]}"
            assert abs(vel[n]) <= lim.vmax * (1 + EPS), f"{n} velocity {vel[n]}"
            assert abs(acc[n]) <= lim.amax * (1 + EPS), f"{n} acceleration {acc[n]}"
            jerk = (acc[n] - self.prev_acc[n]) / DT
            assert abs(jerk) <= lim.jmax * (1 + EPS), f"{n} jerk {jerk}"
            self.prev_acc[n] = acc[n]
            self.max_dpos = max(self.max_dpos, abs(pos[n] - self.prev_pos[n]))
            self.prev_pos[n] = pos[n]


def test_there_are_no_defaults():
    with pytest.raises(ValueError):
        Governor({}, DT, 0.5, {}, now=0.0)
    with pytest.raises(ValueError):
        Governor(LIMITS, DT, 0.5, {"yaw": 0.0}, now=0.0)  # a present position for every axis is required
    with pytest.raises(ValueError):
        Governor(LIMITS, DT, 0.5, {"yaw": 5.0, "pitch": 0.0}, now=0.0)  # starting outside the limits


def test_limits_must_be_sane():
    for bad in (
        dict(lo=1.0, hi=-1.0, vmax=1, amax=1, jmax=1),
        dict(lo=-1, hi=1, vmax=0, amax=1, jmax=1),
        dict(lo=-1, hi=1, vmax=1, amax=1, jmax=float("nan")),
        dict(lo=-1, hi=float("inf"), vmax=1, amax=1, jmax=1),
    ):
        with pytest.raises(ValueError):
            AxisLimits(**bad)


def test_unusable_range_is_refused():
    # A range too small to stop in at the speed limit must be refused at construction, not discovered on the robot.
    with pytest.raises(ValueError):
        make(limits={"yaw": AxisLimits(-0.01, 0.01, 2.0, 10.0, 200.0)})


@pytest.mark.parametrize("seed", range(25))
def test_fuzz_never_exceeds_a_limit(seed):
    rng = random.Random(seed)
    g = make()
    w = Watcher(g, LIMITS)
    nasty = [float("nan"), float("inf"), float("-inf"), "left", None, True, 1e300, -1e300, 1e9, -1e9]
    now = 0.0
    for tick in range(6000):
        now += DT
        if rng.random() < rng.choice((0.02, 0.3, 1.0)):  # sometimes silence, sometimes a new target every tick
            axes = rng.sample(sorted(LIMITS), rng.choice((1, 2)))
            update = {}
            for n in axes:
                lim = LIMITS[n]
                r = rng.random()
                if r < 0.15:
                    update[n] = rng.choice(nasty)
                elif r < 0.45:
                    update[n] = rng.choice((lim.lo, lim.hi, 0.0))
                else:
                    update[n] = rng.uniform(lim.lo, lim.hi)
            if rng.random() < 0.05:
                update["not-an-axis"] = 0.0
            before = (g.positions, g.velocities)
            ok = g.set_targets(update, now)
            if any(not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v) for v in update.values()) or "not-an-axis" in update:
                assert ok is False
        g.step(now)
        w.check()
    assert g.guard_events == 0, "a final guard engaged: the design margins were not enough"


def test_reversal_decelerates_through_zero_without_whiplash():
    g = make()
    w = Watcher(g, LIMITS)
    now = 0.0
    g.set_targets({"yaw": YAW.hi}, now)
    while g.velocities["yaw"] < 0.9 * 0.98 * YAW.vmax:
        now += DT
        g.set_targets({"yaw": YAW.hi}, now)
        g.step(now)
        w.check()
        assert now < 5.0
    g.set_targets({"yaw": YAW.lo}, now)  # the worst command: full speed one way, full speed the other
    v_prev = g.velocities["yaw"]
    a_prev = g.accelerations["yaw"]
    crossed = False
    for _ in range(600):
        now += DT
        g.set_targets({"yaw": YAW.lo}, now)
        g.step(now)
        w.check()
        v, a = g.velocities["yaw"], g.accelerations["yaw"]
        assert abs(v - v_prev) <= YAW.amax * DT * (1 + EPS)  # velocity never jumps
        if not crossed:
            # Acceleration ramps down under the jerk limit and does not waver; velocity may keep rising a few ticks while it does.
            assert a <= a_prev + 1e-9
            crossed = v < 0
        v_prev, a_prev = v, a
    assert crossed
    assert g.guard_events == 0


def test_converges_to_the_target():
    g = make()
    for i in range(1, 800):
        g.set_targets({"yaw": 0.3, "pitch": -0.2}, i * DT)  # a commander streams its target; silence is a stop
        g.step(i * DT)
    p, v = g.positions, g.velocities
    assert abs(p["yaw"] - 0.3) < 1e-3 and abs(p["pitch"] + 0.2) < 1e-3
    assert abs(v["yaw"]) < 1e-3 and abs(v["pitch"]) < 1e-3


def test_target_outside_limits_is_clamped_not_obeyed():
    g = make()
    w = Watcher(g, LIMITS)
    g.set_targets({"yaw": 1e9, "pitch": -1e9}, 0.0)
    for i in range(1, 1500):
        g.step(i * DT)
        w.check()
        g.set_targets({"yaw": 1e9, "pitch": -1e9}, i * DT)  # keep asking
    assert g.positions["yaw"] <= YAW.hi and g.positions["pitch"] >= PITCH.lo
    assert g.guard_events == 0


def test_silence_brings_a_controlled_stop():
    g = make(stale=0.1)
    w = Watcher(g, LIMITS)
    for i in range(1, 40):  # moving fast while the commander streams, then it goes quiet
        g.set_targets({"yaw": 1.0}, i * DT)
        g.step(i * DT)
        w.check()
    p_last = g.positions["yaw"]
    assert abs(g.velocities["yaw"]) > 0.5
    for i in range(40, 400):
        g.step(i * DT)
        w.check()
    inner_hi = YAW.hi - g._axes["yaw"].margin
    assert abs(g.velocities["yaw"]) < 1e-3
    assert g.positions["yaw"] - p_last <= g._axes["yaw"].margin  # it stopped near where it was ...
    assert g.positions["yaw"] < inner_hi - 0.05  # ... and did not carry on to the old target
    assert g.guard_events == 0


def test_hold_is_a_deceleration_not_a_wall():
    g = make()
    w = Watcher(g, LIMITS)
    for i in range(1, 40):
        g.set_targets({"yaw": 1.0}, i * DT)
        g.step(i * DT)
        w.check()
    g.hold()
    v_prev = g.velocities["yaw"]
    for i in range(40, 300):
        g.step(i * DT)
        w.check()
        assert abs(g.velocities["yaw"] - v_prev) <= YAW.amax * DT * (1 + EPS)
        v_prev = g.velocities["yaw"]
    assert abs(v_prev) < 1e-3


def test_a_stalled_caller_does_not_cause_a_jump():
    g = make()
    w = Watcher(g, LIMITS)
    g.set_targets({"yaw": 1.0}, 0.0)
    for i in range(1, 30):
        g.step(i * DT)
        w.check()
    before = g.positions["yaw"]
    g.step(30 * DT + 5.0)  # the caller froze for five seconds
    w.check()
    assert abs(g.positions["yaw"] - before) <= YAW.vmax * DT * 2  # only about one tick of motion
    for i in range(1, 400):
        g.step(30 * DT + 5.0 + i * DT)
        w.check()
    assert abs(g.velocities["yaw"]) < 1e-3  # and it stopped


def test_time_going_backwards_or_nan_is_a_stop():
    g = make()
    g.set_targets({"yaw": 1.0}, 0.0)
    for i in range(1, 30):
        g.step(i * DT)
    g.step(float("nan"))
    g.step(-100.0)
    for i in range(30, 400):
        g.step(i * DT)
    assert abs(g.velocities["yaw"]) < 1e-3
    assert g.guard_events == 0


def test_limits_can_only_be_tightened():
    g = make()
    wider = AxisLimits(-2.0, 2.0, 2.0, 10.0, 200.0)
    with pytest.raises(ValueError):
        g.tighten("yaw", wider)
    with pytest.raises(ValueError):
        g.tighten("yaw", AxisLimits(-1.0, 1.0, 3.0, 10.0, 200.0))  # faster is also looser
    tighter = AxisLimits(-0.6, 0.6, 1.0, 5.0, 100.0)
    g.tighten("yaw", tighter)
    w = Watcher(g, {"yaw": tighter, "pitch": PITCH})
    g.set_targets({"yaw": 1.0}, 0.0)
    for i in range(1, 600):
        g.step(i * DT)
        w.check()
        g.set_targets({"yaw": 1.0 if (i // 150) % 2 == 0 else -1.0}, i * DT)
    assert g.guard_events == 0


def test_tightening_while_moving_fast_is_refused_or_safe():
    g = make()
    now = 0.0
    while g.velocities["yaw"] < 0.9 * 0.98 * YAW.vmax:
        now += DT
        g.set_targets({"yaw": YAW.hi}, now)
        g.step(now)
    wall = g.positions["yaw"] + 0.1  # a wall just ahead of a fast-moving axis
    tighter = AxisLimits(-1.0, wall, 2.0, 10.0, 200.0)
    try:
        g.tighten("yaw", tighter)
    except ValueError:
        return  # refusing is correct: it cannot stop in time
    g.hold()
    for i in range(1, 600):
        g.step(now + i * DT)
        assert g.positions["yaw"] <= wall
    assert g.guard_events == 0


def test_tightening_around_an_axis_that_is_outside_is_refused():
    g = make()
    g.set_targets({"yaw": 0.5}, 0.0)
    for i in range(1, 300):
        g.set_targets({"yaw": 0.5}, i * DT)
        g.step(i * DT)
    with pytest.raises(ValueError):
        g.tighten("yaw", AxisLimits(-1.0, 0.2, 2.0, 10.0, 200.0))


def test_combined_workspace_is_enforced_by_scaling_the_target():
    def ok(p):  # a circular workspace: each axis is fine alone, the corner is not
        return p["yaw"] ** 2 + p["pitch"] ** 2 <= 0.25

    g = make(workspace_ok=ok)
    assert g.set_targets({"yaw": 0.9, "pitch": 0.45}, 0.0)  # accepted, but pulled inside the circle
    for i in range(1, 1000):
        g.step(i * DT)
        assert ok(g.positions)
    assert g.positions["yaw"] > 0.1  # it did move toward the request


def test_bad_initial_pose_for_the_workspace_is_refused():
    with pytest.raises(ValueError):
        make(workspace_ok=lambda p: False)


def test_same_inputs_same_outputs():
    def run():
        rng = random.Random(7)
        g = make()
        out = []
        for i in range(1, 2000):
            if rng.random() < 0.1:
                g.set_targets({"yaw": rng.uniform(-1, 1)}, i * DT)
            out.append(tuple(g.step(i * DT).values()))
        return out

    assert run() == run()
