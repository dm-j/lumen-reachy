"""Everything, custom labels, pictures, and a second look at a face the picture cut off."""
import base64
import math
from dataclasses import replace

import pytest

from reachy_bridge.sim import make_body
from reachy_world import Sighting, bearing_to_pixel, head_rotation
from test_search import CAM, Sim


def test_find_everything_lists_one_of_each():
    sim = Sim([("cup", 10, 0, None), ("chair", 80, 0, None), ("chair", -80, 0, None), ("lamp", -20, 0, None)])
    report, _ = sim.run("everything")
    assert report.status == "swept" and sorted(m.description.split(",")[0] for m in report.matches) == ["chair", "cup", "lamp"]


def test_a_custom_label_is_believed_sooner_and_found_by_its_last_word():
    body, _ = make_body()
    head = body.head()
    body.world.see([Sighting("potted plant", 0.4, (0.4, 0.4, 0.6, 0.6), asked=True), Sighting("vase", 0.4, (0.1, 0.4, 0.2, 0.6))], head, 0.0)
    assert [e.label for e in body.world.entries.values()] == ["potted plant"] and body.world.find("plant", 0.0)


class Tall(Sim):
    """Someone whose face is above the level view: named only in a picture that holds it."""

    def run(self, what, **kw):
        from test_search import frame
        import test_search

        def see(scene, head):
            out = frame([s for s in scene if s[0] != "tall"], head)
            face = bearing_to_pixel(CAM, head, 0.0, 30.0, CAM.max_radius())
            body = bearing_to_pixel(CAM, head, 0.0, 5.0, CAM.max_radius())
            if body:
                u = body[0] / CAM.width
                top = max(0.0, face[1] / CAM.height) if face else 0.0
                named = "Alex" if face and face[1] > 0.02 * CAM.height else None
                out.append(Sighting("person", 0.9, (max(0, u - 0.1), top, min(1, u + 0.1), 1.0), named))
            return out

        test_search.frame = see
        try:
            return super().run(what, **kw)
        finally:
            test_search.frame = frame


def test_a_cut_off_face_gets_a_higher_look():
    from reachy_governor import search

    real = search.Search.__init__

    def init(self, *a, **k):
        real(self, *a, **k)
        self.person = lambda: True

    search.Search.__init__ = init
    try:
        sim = Tall([("tall", 0, 0, None)])
        report, _ = sim.run("Alex")
    finally:
        search.Search.__init__ = real
    assert report.status == "found" and "Alex" in report.matches[0].description


class Camera_:
    """A body whose pictures carry bytes, with a cup 40 degrees to the left."""

    def __init__(self):
        from reachy_bridge.eyes import InstantEyes
        from reachy_bridge.sim import make_see

        self.body, self.dt = make_body()
        see = make_see(self.body.camera, [("cup", 40.0, -10.0, None)])
        eyes = InstantEyes(see, fps=8.0)
        real = eyes.poll
        eyes.poll = lambda head, now: [(k, replace(v, jpeg=b"at %.1f" % v.captured) if k == "frame" else v) for k, v in real(head, now)]
        self.body.sight = eyes
        turned = head_rotation(40.0, 0.0)
        self.body.world.see(see(turned, 0.0), turned, 0.0)
        self.now = 0.0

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


def test_seeing_a_thing_turns_to_it_and_sends_a_picture_from_there():
    c = Camera_()
    c.body.picture("p", "cup")
    [got] = c.run(2.5)
    assert got["t"] == "picture" and got["result"] == "ok" and "It is at box" in got["text"]
    assert float(base64.b64decode(got["data"]).split()[1]) > 0.3 and c.yaw() == pytest.approx(40, abs=4)
    assert c.run(10) == [] and abs(c.yaw()) < 2  # one answer, then home


def test_a_newer_request_and_a_stop_answer_once():
    c = Camera_()
    c.body.picture("a", "cup")
    c.body.picture("b", None, 0.0, 0.0)
    first = c.run(3)
    assert [(m["id"], m["result"]) for m in first] == [("a", "failed"), ("b", "ok")] and all(m["t"] == "picture" for m in first)
    c.body.halt()
    c.body.poll()
    c.body.picture("c", "cup")
    [got] = c.body.poll()
    assert got["id"] == "c" and got["result"] in ("ok", "failed") and "stopped" in got["text"]


def test_rooms_and_whole_scene_boxes_are_not_things():
    from reachy_robot.eyes import sightings

    found = [{"label": "bank vault", "conf": 0.9, "box": [0, 0, 50, 50]}, {"label": "wallpaper", "conf": 0.9, "box": [0, 0, 100, 100]},
             {"label": "person", "conf": 0.9, "box": [0, 0, 100, 100]}, {"label": "jacuzzi", "conf": 0.9, "box": [0, 0, 50, 50], "custom": True}]
    assert [s.label for s in sightings(found, 100, 100)] == ["person", "jacuzzi"]


def test_a_picture_goes_without_the_detector():
    from reachy_bridge.eyes import Frame

    c = Camera_()

    class Blind:
        def __init__(self):
            self.now = 0.0

        def poll(self, head, now):
            return [("raw", Frame((), head, now, True, None, b"raw"))]

        def look_around(self, on):
            pass

    c.body.sight = Blind()
    c.body.picture("v", None)
    assert c.run(0.1)[0]["result"] == "failed"  # asked before any frame came
    c.body.picture("p", "cup")
    [got] = c.run(5)
    assert got["result"] == "ok" and base64.b64decode(got["data"]) == b"raw" and "Recognition has not answered" in got["text"]
    c.body.picture("q", None)
    assert c.body.poll()[0]["result"] == "ok"


def test_an_unlikely_thing_needs_the_detector_to_be_surer():
    from reachy_robot.eyes import sightings

    def see(wanted=None, **labels):
        found = [{"label": k.replace("_", " "), "conf": v, "box": [0, 0, 20, 20]} for k, v in labels.items()]
        return {s.label: round(s.confidence, 2) for s in sightings(found, 100, 100, wanted)}

    assert see(mug=0.6, window=0.6, king_crab=0.82, tree_frog=0.9) == {"mug": 0.6, "window": 0.6}
    assert see(gadget=0.5) == {} and see(gadget=0.95) == {"gadget": 0.57}  # not listed: only when very sure
    assert see("crab", king_crab=0.5, person=0.4) == {"king crab": 0.5, "person": 0.4}  # what is sought, and people, are not marked down
