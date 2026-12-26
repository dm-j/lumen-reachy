"""The primary anchor: look at a person and keep looking; glance at other things and come back."""
import math

import pytest

from reachy_bridge.sim import make_body, make_see
from reachy_bridge.eyes import InstantEyes

ROOM = [["cup", 60.0, -20.0, None], ["person", -40.0, 10.0, "Alex"]]


class Rig:
    def __init__(self):
        self.body, self.dt = make_body()
        self.room = [list(x) for x in ROOM]
        see = make_see(self.body.camera, self.room)
        self.body.sight = InstantEyes(see, fps=8.0)
        self.now = 0.0
        head = self.body.head()
        from reachy_world.geometry import head_rotation
        for yaw in (-40.0, 60.0):  # remember both without moving
            self.body.world.see(see(head_rotation(yaw, 0.0), 0.0), head_rotation(yaw, 0.0), 0.0)

    def run(self, seconds):
        out = []
        for _ in range(int(seconds / self.dt)):
            self.now += self.dt
            self.body.step(self.now)
            out += self.body.poll()
        return out

    def yaw(self):
        p = self.body.governor.positions
        return math.degrees(p["body_yaw"] + p["head_yaw"])


def test_looking_at_a_person_follows_them():
    r = Rig()
    r.body.point("p", "Alex", None, None)
    [done] = r.run(5)
    assert "now following" in done["text"] and r.yaw() == pytest.approx(-40, abs=3)
    for az in range(-40, 45, 8):  # they walk across the room
        r.room[1][1] = float(az)
        r.run(0.6)
    r.run(3)
    assert r.yaw() == pytest.approx(40, abs=6) and r.body.status()["mode"] == "following"


def test_a_glance_elsewhere_comes_back():
    r = Rig()
    r.body.point("p", "Alex", None, None)
    r.run(5)
    r.body.point("q", "cup", None, None)
    r.run(2.5)
    assert r.yaw() == pytest.approx(60, abs=4)
    r.run(8)
    assert r.yaw() == pytest.approx(-40, abs=4)


@pytest.mark.parametrize("what,az", [("forward", None), (None, 0.0)])
def test_looking_ahead_lets_go(what, az):
    r = Rig()
    r.body.point("p", "Alex", None, None)
    r.run(5)
    r.body.point("q", what, az, None if az is None else 0.0)
    r.run(10)
    assert r.body.anchor is None and abs(r.yaw()) < 2


def test_a_hold_lets_go_and_someone_far_off_is_not_taken_at_once():
    r = Rig()
    r.body.point("p", "Alex", None, None)
    r.run(5)
    r.room[1][:] = ["person", 10.0, 10.0, None]  # another person, 50 degrees away, in the edge of the view
    r.run(1)
    assert r.yaw() == pytest.approx(-40, abs=4)
    r.body.hold()
    assert r.body.anchor is None


def test_without_an_anchor_a_glance_still_ends_at_the_front():
    r = Rig()
    r.body.point("q", "cup", None, None)
    r.run(12)
    assert r.body.anchor is None and abs(r.yaw()) < 2


def test_a_find_of_a_person_anchors_them():
    r = Rig()
    r.body.find("f", "Alex", False)
    done = r.run(40)
    assert done and r.body.anchor and "now following" in done[0]["matches"][0]["text"]
