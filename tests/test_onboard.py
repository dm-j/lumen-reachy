import json

import numpy as np

from reachy_robot import faces
from reachy_robot.eyes import OWN_EVERY_S, RETRY_S, SLOW_S, Eyes
from reachy_robot.onboard import LABELS, SIDE, Onboard, decode, letterbox, put_names
from reachy_world.geometry import Camera, head_rotation
from reachy_world.memory import World

from test_robot import FakeDetector, jpeg


def test_a_picture_is_fitted_and_boxes_come_back_in_its_own_pixels():
    canvas, scale = letterbox(np.full((720, 1280, 3), 200, np.uint8))
    assert canvas.shape == (1, 3, SIDE, SIDE) and scale == SIDE / 1280
    assert canvas[0, 0, 10, 10] == 200 and canvas[0, 0, SIDE - 1, 0] == 114  # picture at the top, padding below
    assert len(LABELS) == 80 and LABELS[0] == "person" and LABELS[58] == "potted plant"
    out = np.zeros((3549, 85), np.float32)
    for anchor in (52 * 10 + 20, 52 * 10 + 21):  # two neighbouring stride-8 cells reporting the same person
        out[anchor, :6] = 0, 0, np.log(10), np.log(20), 0.9, 0.9
    (found,) = decode(out, scale, 1280, 720)
    assert found["label"] == "person"
    cx, cy = (found["box"][0] + found["box"][2]) / 2, (found["box"][1] + found["box"][3]) / 2
    assert abs(cx - 20 * 8 / scale) < 1 and abs(cy - 10 * 8 / scale) < 1
    assert abs((found["box"][2] - found["box"][0]) - 80 / scale) < 1


class Own:
    labels = frozenset(("person", "cup"))

    def known(self):
        return []

    def detect(self, pixels, head, now, asked=False):
        return [{"label": "person", "conf": 0.8, "box": [100, 100, 200, 400]}]


def test_the_robot_recognises_for_itself_when_the_network_is_slow_or_gone():
    t, network = [10.0], FakeDetector()
    eyes = Eyes(lambda: jpeg(1280, 720), network, Camera.wireless(), clock=lambda: t[0], delay_s=0.0, own=Own(),
                pixels=lambda: np.zeros((720, 1280, 3), np.uint8))

    def see():
        t[0] += max(1.0, OWN_EVERY_S)
        eyes.moved_to(t[0], head_rotation())
        assert eyes.grab_step() and eyes.detect_step()
        return [v for k, v in eyes.poll(None, t[0]) if k == "frame"][0]

    assert see().can_see is None  # the network answered
    real = network.detect

    def gone(picture, keep):
        raise OSError("timed out")

    network.detect = gone
    frame = see()
    assert frame.can_see == Own.labels and frame.sightings[0].label == "person"
    network.detect = real
    assert see().can_see == Own.labels  # not asked again so soon
    t[0] += RETRY_S
    assert see().can_see is None

    def slow(picture, keep):
        t[0] += SLOW_S + 0.1
        return real(picture, keep)

    network.detect = slow
    assert see().can_see is None  # a late answer is still an answer
    assert see().can_see == Own.labels


def test_what_our_own_recognition_cannot_name_is_not_doubted_for_being_missed():
    from reachy_world.memory import Sighting

    world, level = World(Camera.wireless()), head_rotation()
    middle = (0.45, 0.45, 0.55, 0.55)
    world.see([Sighting("succulent", 0.9, middle), Sighting("mug", 0.9, (0.3, 0.45, 0.4, 0.55))], level, 1.0)
    for i in range(6):
        world.see([], level, 2.0 + i, can_see=Own.labels)
    belief = {e.label: world.belief(e, 8.0) for e in world.entries.values()}
    assert belief["succulent"] > 0.8 and belief.get("cup", 0.0) < 0.2


def test_faces_take_turns_with_things_and_name_the_person_they_sit_on():
    class Faces:
        people = {"David": None}
        looks = 0

        def find(self, pixels):
            self.looks += 1
            return [{"box": [140, 110, 160, 130], "conf": 0.9, "name": "David"}]

    own = Onboard.__new__(Onboard)
    own.faces, own._faces_turn, own._faces = Faces(), False, None
    own.things = lambda bgr: Own().detect(bgr, None, 0.0)
    picture, level = np.zeros((720, 1280, 3), np.uint8), head_rotation()
    assert own.detect(picture, level, 1.0) is None and own.faces.looks == 1
    assert own.detect(picture, level, 1.4)[0]["name"] == "David"
    assert own.detect(picture, level, 1.8) is None
    assert "name" not in own.detect(picture, head_rotation(30), 2.2)[0]  # the head has turned since that face was seen
    assert own.detect(picture, level, 9.0, asked=True)[0]["name"] == "David"  # a picture asked for gets both at once
    assert own.known() == ["david"]
    (alone,) = put_names([], [{"box": [100, 100, 140, 150], "conf": 0.9, "name": None}], 1280, 720)
    assert alone["label"] == "person" and alone["box"][1] + 0.2 * (alone["box"][3] - alone["box"][1]) == 125


def test_each_known_person_is_named_once_and_only_when_alike_enough(tmp_path):
    a, b = np.eye(128, dtype=np.float32)[:2]
    for name, v in (("Ada", a), ("Bo", b)):
        (tmp_path / name).mkdir()
        (tmp_path / name / "x.json").write_text(json.dumps({"model": faces.MODEL, "vector": v.tolist()}))
    known = faces.gallery(tmp_path)
    close = (a + 0.2 * b) / np.linalg.norm(a + 0.2 * b)
    assert faces.name_them([close, a, np.eye(128, dtype=np.float32)[5], None], known) == [None, "Ada", None, None]
    m, shift = faces.similarity(faces.TEMPLATE * 3 + 7, faces.TEMPLATE)
    assert np.allclose((faces.TEMPLATE * 3 + 7) @ m.T + shift, faces.TEMPLATE)
