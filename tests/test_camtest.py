import io
import math
import sys
from pathlib import Path

import pytest

from reachy_governor.governor import Governor
from reachy_governor.limits import load_profile
from reachy_robot.camtest import STILLS, Mover, capture
from reachy_robot.link import PoseTrim
from reachy_world.geometry import head_rotation

PROFILE = load_profile(Path(__file__).resolve().parents[1] / "limits" / "reachy_mini_wireless.json", "first_run")


def test_it_visits_every_pose_and_keeps_pictures_and_poses(tmp_path):
    t = [0.0]
    at = {n: 0.0 for n in PROFILE.limits}

    def send(positions):
        at.update(positions)

    def read():
        return dict(at), [list(r) for r in head_rotation(math.degrees(at["head_yaw"]), math.degrees(at["head_pitch"]), 0)]

    def sleep(s):
        t[0] += s

    g = Governor(PROFILE.limits, PROFILE.dt, PROFILE.stale_after_s, dict(at), 0.0, PROFILE.workspace_ok)
    mover = Mover(g, send, read, PoseTrim(PoseTrim.HEAD, PROFILE.limits), clock=lambda: t[0], sleep=sleep)
    data = capture(mover, lambda: b"jpeg", tmp_path, lambda s: None)
    stills = [s for s in data["shots"] if s["kind"] == "still"]
    assert len(stills) == len(STILLS) and (tmp_path / "data.json").exists() and (tmp_path / stills[0]["file"]).read_bytes() == b"jpeg"


def test_the_fit_finds_a_known_shift():
    np = pytest.importorskip("numpy")
    image = pytest.importorskip("PIL.Image")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    from camera_fit import fit_focal, patch, shift

    scene = (np.random.default_rng(1).random((90, 160)) * 255).astype("uint8")
    big = np.asarray(image.fromarray(scene).resize((1600, 900), image.BICUBIC))

    def view(dx, dy):
        out = io.BytesIO()
        image.fromarray(big[100 - dy:820 - dy, 160 - dx:1440 - dx]).save(out, "JPEG", quality=90)
        out.seek(0)
        return patch(out)

    dx, dy, sure = shift(view(0, 0), view(71, -20))
    assert dx == pytest.approx(71, abs=1) and dy == pytest.approx(-20, abs=1) and sure > 0.05
    focal, spread = fit_focal([(math.radians(a), 800 * math.tan(math.radians(a))) for a in (3, 5, 10)])
    assert focal == pytest.approx(800) and spread < 0.001


def test_without_a_noise_stop_nothing_is_asked_and_a_stop_can_still_be_cleared():
    from reachy_robot.steptest import Deaf, Runner

    t = [0.0]
    g = Governor(PROFILE.limits, PROFILE.dt, PROFILE.stale_after_s, {n: 0.0 for n in PROFILE.limits}, 0.0)
    said = []
    runner = Runner(g, "head_yaw", Deaf(), lambda p: None, lambda: t[0], lambda s: t.__setitem__(0, t[0] + s), lambda q: "", said.append)
    runner.arm()
    assert runner.armed and not said
    g.trip("the robot is not following")
    assert runner._clear() and not g.tripped
