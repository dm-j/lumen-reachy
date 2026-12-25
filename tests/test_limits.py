"""The limits file: every number is checked against the vendor figures it was derived from, and the real profiles are fuzzed through the governor.

The DOC_* and POLLEN_* constants below are the vendor's figures (see the evidence in limits/reachy_mini_wireless.json). If the file is ever edited to
exceed them, these tests fail: loosening a limit past the documentation must be a deliberate change to this file, with a reason.
"""

import json
import math
import random
from pathlib import Path

import pytest

from reachy_governor import Governor
from reachy_governor.limits import AXES, load_profile

LIMITS_FILE = Path(__file__).resolve().parent.parent / "limits" / "reachy_mini_wireless.json"

# Documented / enforced vendor figures, degrees (D1, E1, E2 in the file's evidence).
DOC_HEAD_YAW_REL = 65.0  # head minus body yaw, analytical kinematics; Placo uses 55
DOC_PITCH_ROLL = 40.0
DOC_TILT_CONE = 35.0  # Placo's cone; the documented per-axis figure is 40
PADDING = 0.9  # positions must be at most this fraction of the tightest documented figure

# Peaks Pollen's own app commands (U1): degrees/s, /s^2, /s^3.
POLLEN_HEAD = {"v": 90.0, "a": 231.0, "j": 2400.0}  # U2 tracker cap 90 deg/s; move_head 40 deg in 1 s, minimum jerk


def prof(name):
    return load_profile(LIMITS_FILE, name)


def deg(x):
    return math.degrees(x)


@pytest.mark.parametrize("name", ["padded", "first_run"])
def test_profiles_load_and_cover_exactly_the_governed_axes(name):
    p = prof(name)
    assert set(p.limits) == set(AXES)
    assert p.dt == 0.01 and 0 < p.stale_after_s <= 0.5


def test_positions_are_padded_inside_the_documented_figures():
    p = prof("padded")
    assert deg(p.limits["head_yaw"].hi) <= PADDING * DOC_HEAD_YAW_REL  # head_yaw is relative to the body
    assert deg(p.limits["body_yaw"].hi) <= PADDING * 160.0
    assert deg(p.limits["body_yaw"].hi + p.limits["head_yaw"].hi) <= PADDING * 180.0  # the documented head yaw, from the base
    for axis in ("head_pitch", "head_roll"):
        assert deg(p.limits[axis].hi) <= PADDING * DOC_PITCH_ROLL
    for axis, lim in p.limits.items():
        assert math.isclose(lim.lo, -lim.hi)  # symmetric
    tilt = json.loads(LIMITS_FILE.read_text())["profiles"]["padded"]["workspace"]["max_tilt"]
    assert tilt <= PADDING * DOC_TILT_CONE


def test_dynamics_do_not_exceed_what_pollens_own_app_commands():
    p = prof("padded")
    for axis in ("head_yaw", "head_pitch", "head_roll"):
        lim = p.limits[axis]
        assert deg(lim.vmax) <= POLLEN_HEAD["v"]
        assert deg(lim.amax) <= POLLEN_HEAD["a"]
        assert deg(lim.jmax) <= POLLEN_HEAD["j"]


def test_first_run_is_inside_padded():
    pad, first = prof("padded"), prof("first_run")
    for axis in AXES:
        a, b = pad.limits[axis], first.limits[axis]
        assert b.hi <= a.hi * 0.75 + 1e-9 and b.lo >= a.lo * 0.75 - 1e-9
        assert b.vmax <= a.vmax * 0.5 + 1e-9 and b.amax <= a.amax * 0.5 + 1e-9 and b.jmax <= a.jmax * 0.5 + 1e-9


@pytest.mark.parametrize("name", ["padded", "first_run"])
def test_the_stopping_margin_leaves_most_of_each_range_usable(name):
    p = prof(name)
    g = Governor(p.limits, p.dt, p.stale_after_s, {n: 0.0 for n in p.limits}, now=0.0, workspace_ok=p.workspace_ok)
    for axis, lim in p.limits.items():
        usable = (lim.hi - g._axes[axis].margin) / lim.hi
        assert usable >= 0.55, f"{axis}: only {usable:.0%} of the range is usable"


@pytest.mark.parametrize("name", ["padded", "first_run"])
@pytest.mark.parametrize("seed", range(10))
def test_real_profiles_hold_every_limit_under_adversarial_input(name, seed):
    p = prof(name)
    rng = random.Random(seed)
    g = Governor(p.limits, p.dt, p.stale_after_s, {n: 0.0 for n in p.limits}, now=0.0, workspace_ok=p.workspace_ok)
    prev_acc = {n: 0.0 for n in p.limits}
    worst_tilt = 0.0
    now = 0.0
    for _ in range(8000):
        now += p.dt
        if rng.random() < rng.choice((0.02, 0.3, 1.0)):
            update = {
                n: rng.choice((p.limits[n].lo, p.limits[n].hi, rng.uniform(p.limits[n].lo, p.limits[n].hi)))
                for n in rng.sample(sorted(p.limits), rng.randint(1, len(p.limits)))
            }
            g.set_targets(update, now)
        g.step(now)
        pos, vel, acc = g.positions, g.velocities, g.accelerations
        for n, lim in p.limits.items():
            assert lim.lo - 1e-12 <= pos[n] <= lim.hi + 1e-12
            assert abs(vel[n]) <= lim.vmax * (1 + 1e-6)
            assert abs(acc[n]) <= lim.amax * (1 + 1e-6)
            assert abs(acc[n] - prev_acc[n]) / p.dt <= lim.jmax * (1 + 1e-6)
            prev_acc[n] = acc[n]
        worst_tilt = max(worst_tilt, deg(math.hypot(pos["head_pitch"], pos["head_roll"])))
    assert g.guard_events == 0
    # The workspace check looks at targets; braking overshoot is absorbed by the padding. It must stay inside the vendor's own cone.
    assert worst_tilt <= DOC_TILT_CONE, f"tilt reached {worst_tilt:.1f} degrees against the documented {DOC_TILT_CONE}"


def _write_variant(tmp_path, mutate):
    data = json.loads(LIMITS_FILE.read_text())
    mutate(data)
    path = tmp_path / "limits.json"
    path.write_text(json.dumps(data))
    return path


def test_loader_is_strict(tmp_path):
    with pytest.raises(ValueError):
        load_profile(LIMITS_FILE, "no-such-profile")
    with pytest.raises(ValueError):  # an axis without a source is refused: every number must say where it came from
        load_profile(_write_variant(tmp_path, lambda d: d["profiles"]["padded"]["axes"]["head_yaw"].update(source="  ")), "padded")
    with pytest.raises(ValueError):  # an axis that is not governed (head translation) is refused, not ignored
        load_profile(_write_variant(tmp_path, lambda d: d["profiles"]["padded"]["axes"].update(head_x=d["profiles"]["padded"]["axes"]["head_yaw"])), "padded")
    with pytest.raises(ValueError):  # a missing axis
        load_profile(_write_variant(tmp_path, lambda d: d["profiles"]["padded"]["axes"].pop("head_pitch")), "padded")
    with pytest.raises(ValueError):  # an unknown field
        load_profile(_write_variant(tmp_path, lambda d: d["profiles"]["padded"]["axes"]["head_yaw"].update(extra=1)), "padded")
    with pytest.raises(ValueError):  # a nonsense limit
        load_profile(_write_variant(tmp_path, lambda d: d["profiles"]["padded"]["axes"]["head_yaw"].update(vmax=-1)), "padded")


def test_every_number_in_the_file_has_a_source():
    data = json.loads(LIMITS_FILE.read_text())
    for name, profile in data["profiles"].items():
        for axis, spec in profile["axes"].items():
            assert spec["source"].strip(), f"{name}.{axis} has no source"
