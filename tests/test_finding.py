"""Everything, custom labels, and a second look at a face the picture cut off."""
from reachy_bridge.sim import make_body
from reachy_world import Sighting, bearing_to_pixel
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


class Cutter:
    def __init__(self):
        self.calls = []

    def crop(self, jpeg, box, longest=1024):
        self.calls.append((jpeg, box))
        return b"\xff\xd8part"


def test_a_picture_of_the_view_and_of_a_thing():
    import time

    from reachy_bridge.eyes import Frame

    body, _ = make_body()
    body.sight.detector = Cutter()
    seen = [Sighting("cup", 0.9, (0.4, 0.4, 0.5, 0.6))]
    frame = Frame(seen, body.head(), 0.0, True, None, b"jpeg")
    body._keep(frame, body.world.see(seen, frame.head, 0.0))

    def answer(what):
        body.picture("p", what)
        for _ in range(100):
            if body._done:
                return body.poll()[0]
            time.sleep(0.01)

    assert answer(None)["result"] == "ok" and body.sight.detector.calls[-1][1] == (0.0, 0.0, 1.0, 1.0)
    got = answer("mug")
    assert got["result"] == "ok" and got["data"] and body.sight.detector.calls[-1][1][0] < 0.4
    assert answer("giraffe")["result"] == "failed"
    body.now = 60.0
    assert answer(None)["result"] == "failed"


def test_rooms_and_whole_scene_boxes_are_not_things():
    from reachy_robot.eyes import sightings

    found = [{"label": "bank vault", "conf": 0.9, "box": [0, 0, 50, 50]}, {"label": "wallpaper", "conf": 0.9, "box": [0, 0, 100, 100]},
             {"label": "person", "conf": 0.9, "box": [0, 0, 100, 100]}, {"label": "jacuzzi", "conf": 0.9, "box": [0, 0, 50, 50], "custom": True}]
    assert [s.label for s in sightings(found, 100, 100)] == ["person", "jacuzzi"]
