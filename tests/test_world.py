import math

import pytest

from reachy_world import Camera, PoseHistory, Sighting, World, bearing_to_pixel, head_rotation, pixel_to_bearing

CAM = Camera.wireless()
AHEAD = head_rotation()


def box(u, v, w=120, h=160, camera=CAM):
    return ((u - w / 2) / camera.width, (v - h / 2) / camera.height, (u + w / 2) / camera.width, (v + h / 2) / camera.height)


def seen(label, az, el, head, conf=0.8, name=None):
    at = bearing_to_pixel(CAM, head, az, el)
    assert at, "not in view in this test's own set-up"
    return Sighting(label, conf, box(*at), name)


@pytest.mark.parametrize("camera", [CAM, Camera.wireless(640, 360), Camera.wireless(640, 480)])
def test_every_pixel_goes_to_a_bearing_and_back(camera):
    for pose in (AHEAD, head_rotation(40, -20, 15), head_rotation(-50, 30, -30)):
        for i in range(9):
            for j in range(9):
                u, v = camera.width * i / 8, camera.height * j / 8
                back = bearing_to_pixel(camera, pose, *pixel_to_bearing(camera, pose, u, v))
                assert back == pytest.approx((u, v), abs=1e-4)


def test_signs():
    assert pixel_to_bearing(CAM, AHEAD, CAM.cx, CAM.cy) == pytest.approx((0, 0), abs=1e-9)
    assert pixel_to_bearing(CAM, AHEAD, 100, CAM.cy)[0] > 20  # left of the picture is the robot's left
    assert pixel_to_bearing(CAM, AHEAD, CAM.cx, 50)[1] > 10  # top of the picture is up
    assert pixel_to_bearing(CAM, head_rotation(yaw=30), CAM.cx, CAM.cy) == pytest.approx((30, 0), abs=1e-9)
    assert pixel_to_bearing(CAM, head_rotation(pitch=20), CAM.cx, CAM.cy) == pytest.approx((0, -20), abs=1e-9)


def test_far_outside_the_picture_is_never_in_it():
    left, right = (pixel_to_bearing(CAM, AHEAD, u, CAM.cy)[0] for u in (0, CAM.width))
    for az in range(-180, 181):
        if abs(az - left) > 1 and abs(az - right) > 1:
            assert (bearing_to_pixel(CAM, AHEAD, az, 0) is not None) == (right < az < left), az


def test_a_chair_is_still_there_after_looking_away():
    w = World(CAM)
    [chair] = w.see([seen("chair", 25, -10, AHEAD)], AHEAD, 0.0)
    away = head_rotation(yaw=-50)
    for t in range(1, 100):
        w.see([], away, float(t))
    assert w.belief(w.entries[chair], 100) > 0.75
    assert w.describe(w.entries[chair], 120) == "chair, to your left, down, seen 2 minutes ago"
    assert w.aim(w.entries[chair]) == pytest.approx((25, 10), abs=0.5)


def test_looking_and_not_finding_it_lowers_belief_but_blur_and_edges_do_not():
    w = World(CAM)
    [chair] = w.see([seen("chair", 0, 0, AHEAD)], AHEAD, 0.0)
    before = w.entries[chair].belief
    for t in range(10):
        w.see([], AHEAD, 0.1 * t, sharp=False)
    edge = head_rotation(yaw=-pixel_to_bearing(CAM, AHEAD, 20, CAM.cy)[0])  # turned so the chair sits at the left edge
    assert bearing_to_pixel(CAM, edge, 0, 0) and not w.expected(w.entries[chair], edge)
    for t in range(10):
        w.see([], edge, 1 + 0.1 * t)
    assert w.entries[chair].belief == before
    for t in range(3):
        w.see([], AHEAD, 2 + 0.1 * t)
    assert w.entries[chair].belief == pytest.approx(before / 5)
    assert "very unsure" in w.describe(w.entries[chair], 2.3)
    for t in range(3):
        w.see([], AHEAD, 3 + 0.1 * t)
    assert chair not in w.entries


def test_same_thing_from_another_pose_and_under_another_label():
    w = World(CAM)
    [a] = w.see([seen("chair", 10, 0, AHEAD)], AHEAD, 0.0)
    turned = head_rotation(yaw=25, pitch=5)
    assert w.see([seen("armchair", 13, -1, turned)], turned, 1.0) == [a]
    assert len(w.entries) == 1 and w.entries[a].az == pytest.approx(13, abs=0.5)


def test_two_alike_things_stay_two():
    w = World(CAM)
    ids = w.see([seen("chair", 20, 0, AHEAD), seen("chair", -20, 0, AHEAD)], AHEAD, 0.0)
    assert len(set(ids)) == 2
    again = w.see([seen("chair", -19, 0, AHEAD), seen("chair", 21, 0, AHEAD)], AHEAD, 1.0)
    assert again == ids[::-1]
    assert len(w.find("office chair", 1.0)) == 2


def test_a_named_person_is_followed_but_soon_doubted():
    w = World(CAM)
    [p] = w.see([seen("person", 20, 0, AHEAD, name="Alex")], AHEAD, 0.0)
    assert w.see([seen("person", -25, 0, AHEAD, name="Alex")], AHEAD, 1.0) == [p]
    assert [e.id for e in w.find("alex", 1.0)] == [p]
    assert "very unsure" in w.describe(w.entries[p], 40.0)
    w.forget(120.0)
    assert p not in w.entries


def test_weak_sightings_start_nothing():
    w = World(CAM)
    assert w.see([seen("chair", 0, 0, AHEAD, conf=0.2)], AHEAD, 0.0) == [0] and not w.entries


def test_pose_history_gives_the_pose_at_capture_or_nothing():
    h = PoseHistory()
    assert h.at(1.0) is None
    for i in range(100):
        h.add(i / 100, head_rotation(yaw=i))
    assert h.at(0.5031) == head_rotation(yaw=50)
    assert h.at(2.0) is None and h.at(-1.0) is None
