import math

import pytest

from reachy_bridge.eyes import InstantEyes
from reachy_governor.search import Search
from reachy_world import Camera, Sighting, World, bearing_to_pixel, head_rotation
from test_clearance import MARGIN, TABLE, d, make

CAM = Camera.wireless()
FPS, LATE = 8, 0.15  # a detector this often, its answer this long after the picture


def frame(scene, head):
    """What a detector would report: every object in the scene (label, az, el, name) that falls inside the picture."""
    out = []
    for label, az, el, name in scene:
        at = bearing_to_pixel(CAM, head, az, el, CAM.max_radius())
        if at:
            u, v = at[0] / CAM.width, at[1] / CAM.height
            out.append(Sighting(label, 0.8, (max(0, u - 0.05), max(0, v - 0.08), min(1, u + 0.05), min(1, v + 0.08)), name))
    return out


class Sim:
    def __init__(self, scene=(), pose=None):
        self.scene = list(scene)
        self.p, self.g = make()
        self.now = 0.0
        self.world = World(CAM)
        self.gaze, self.pitch, self.path, self.still = [], [], [], []
        self.shots = 0

    def head(self):
        q = self.g.positions
        return head_rotation(*(math.degrees(x) for x in (q["body_yaw"] + q["head_yaw"], q["head_pitch"], q["head_roll"])))

    def run(self, what, find_all=False, camera=True, extra=None, at=None, seconds=90.0):
        s = Search(self.g, TABLE, CAM, self.world, what, self.now, find_all)
        closest, start = math.inf, self.now

        def see(head, now):
            return frame(self.scene, head) + (extra(now - start) if extra else []) if camera else None

        eyes = InstantEyes(see, delay=LATE)
        eyes.look_around(False)
        asked = None
        while self.now - start < seconds:
            self.now += self.p.dt
            for event, value in eyes.poll(self.head(), self.now):
                if event == "taken":
                    s.taken(value, self.now)
                    self.shots += 1
                    self.still.append(max(map(abs, self.g.velocities.values())))
                else:
                    s.observe(value.sightings, value.head, value.captured, value.sharp, value.shot)
            if at and self.now - start >= at[0]:
                at[1]()
                at = None
            status = s.update(self.now)
            if s.request is not None and s.request != asked:
                asked = s.request
                eyes.shoot(asked)
            self.g.step(self.now)
            closest = min(closest, d(self.g))
            q = self.g.positions
            self.gaze.append(math.degrees(q["body_yaw"] + q["head_yaw"]))
            if s.phase in ("moving", "staring"):
                self.pitch.append(math.degrees(q["head_pitch"]))
                self.path.append((s._pitch, self.gaze[-1]))
            if status != "searching":
                assert closest >= MARGIN - 1e-9 and self.g.guard_events == 0
                return s.report, self.now - start
        raise AssertionError(f"still {s.phase} after {seconds} s")


def test_in_view_already_nothing_moves():
    sim = Sim([("cup", 10, 0, None)])
    report, took = sim.run("mug")
    assert report.status == "found" and took < 1.0 and max(map(abs, sim.gaze)) < 0.5
    assert report.matches[0].seen_now and report.matches[0].az == pytest.approx(10, abs=1)


def test_remembered_place_is_tried_before_any_sweep():
    sim = Sim([("cup", 100, 0, None)])
    sim.world.see(frame(sim.scene, head_rotation(yaw=95)), head_rotation(yaw=95), 0.0)
    report, took = sim.run("cup")
    assert report.status == "found" and min(sim.gaze) > -2 and not sim.pitch and took < 12


def test_moved_since_last_seen_is_found_by_the_sweep():
    sim = Sim([("cup", -90, 0, None)])
    sim.world.see(frame([("cup", 60, 0, None)], head_rotation(yaw=60)), head_rotation(yaw=60), 0.0)
    report, _ = sim.run("cup")
    assert report.status == "found" and sim.pitch and max(sim.pitch) < 1.0
    assert report.matches[0].az == pytest.approx(-90, abs=3)
    assert abs(sim.gaze[-1] - -90) < 40  # left looking at it


@pytest.mark.parametrize("side", [1, -1])
def test_the_sweep_starts_at_the_nearer_end_and_covers_everything(side):
    sim = Sim()
    sim.g._axes["body_yaw"].pos = sim.g._axes["body_yaw"].target = math.radians(30 * side)
    report, took = sim.run("cup")
    assert report.status == "not_found" and report.matches == ()
    far = [x for x in sim.gaze if abs(x) > 100]
    assert far[0] * side > 0, "nearer end first"
    assert max(sim.gaze) > 118 and min(sim.gaze) < -118  # plus half the view: about 160 either side
    low = [g for p, g in sim.path if p > 0]
    assert low[0] * side < 0 < low[-1] * side, "there, then back the other way"
    assert max(low) > 85 and min(low) < -85 and max(sim.pitch) > 22 and took < 45
    assert sim.shots >= 2 * 11 and max(sim.still) < math.radians(3.0), "every picture is taken holding still"


def test_all_matches_and_the_ones_only_remembered():
    sim = Sim([("chair", 120, 0, None), ("armchair", -40, 5, None), ("chair", -150, 0, None), ("cup", 0, 0, None)])
    sim.world.see(frame([("chair", 30, -40, None)], head_rotation(30, 30)), head_rotation(30, 30), 0.0)  # low down: the level sweep cannot see it
    report, _ = sim.run("chair", find_all=True)
    seen = sorted(round(m.az) for m in report.matches if m.seen_now)
    assert report.status == "swept" and seen == pytest.approx([-150, -40, 120], abs=3)
    gone = [m for m in report.matches if not m.seen_now]
    assert [round(m.az) for m in gone] == pytest.approx([30], abs=2) and "unsure" in gone[0].description


def test_a_person_by_name():
    sim = Sim([("person", 70, 0, "Alex"), ("person", -70, 0, "Sam")])
    report, _ = sim.run("sam")
    assert report.status == "found" and report.matches[0].az == pytest.approx(-70, abs=3) and len(report.matches) == 1


def test_one_flicker_finds_nothing():
    sim = Sim()
    shown = []

    def flicker(t):
        if t > 3 and not shown:
            shown.append(t)
            return [Sighting("cup", 0.9, (0.45, 0.45, 0.55, 0.55))]
        return []

    report, _ = sim.run("cup", extra=flicker)
    assert shown and report.status == "not_found" and not any(m.seen_now for m in report.matches)


def test_it_does_not_wait_for_recognition_before_moving_on():
    quick, slow = Sim(), Sim()
    _, fast = quick.run("cup")
    global LATE
    was, LATE = LATE, 1.5
    try:
        _, late = slow.run("cup")
    finally:
        LATE = was
    assert late - fast < 4.0  # one slow answer at the start and one at the end, not one at each of a dozen stations


def test_no_pictures_no_sweep():
    sim = Sim([("cup", 100, 0, None)])
    report, took = sim.run("cup", camera=False)
    assert report.status == "blind" and took < 3.5


def test_a_noise_ends_it():
    sim = Sim()
    report, took = sim.run("cup", at=(5.0, lambda: sim.g.trip("noise")))
    assert report.status == "stopped" and took < 5.1


def test_something_low_is_found_on_the_way_back():
    sim = Sim([("cup", 40, -40, None)])
    report, took = sim.run("cup")
    assert report.status == "found" and any(p > 0 for p, _ in sim.path)
    assert report.matches[0].el == pytest.approx(-40, abs=3) and report.matches[0].az == pytest.approx(40, abs=3)


def test_found_on_the_first_pass_never_tips_down():
    sim = Sim([("cup", -90, 0, None)])
    report, _ = sim.run("cup")
    assert report.status == "found" and all(p == 0 for p, _ in sim.path)


def test_all_includes_what_is_low():
    sim = Sim([("chair", 100, 0, None), ("chair", -30, -40, None)])
    report, _ = sim.run("chair", find_all=True)
    assert sorted(round(m.el) for m in report.matches if m.seen_now) == pytest.approx([-40, 0], abs=3)
