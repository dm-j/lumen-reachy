import math
import struct
import time

import pytest

from reachy_governor.governor import Governor
from reachy_governor.limits import load_profile
from reachy_governor.noise_stop import NoiseStop
from reachy_robot.ears import Buffered, Ears
from reachy_robot.eyes import Detector, Eyes, jpeg_size, sightings
from reachy_robot.link import MotorLink, MotorWatch, NotReady, PoseTrim, Trim, check_start, motor_problem, read_present
from reachy_robot.steptest import NotArmed, Runner, body_sender, steps_for
from reachy_world.geometry import Camera, head_rotation

from pathlib import Path

PROFILE = load_profile(Path(__file__).resolve().parents[1] / "limits" / "reachy_mini_wireless.json", "first_run")


class Mini:
    """What the SDK reports and takes, with a robot that goes where it is told unless `stuck`."""

    def __init__(self, yaw=0.0, pitch=0.0, roll=0.0, body=0.0, x=0.0, antennas=(0.0, 0.0)):
        self.set(yaw, pitch, roll, x)
        self.body, self.antennas, self.sent, self.stuck = body, list(antennas), [], False

    def set(self, yaw, pitch, roll, x=0.0):
        r = head_rotation(*(math.degrees(v) for v in (yaw, pitch, roll)))
        self.pose = [[*r[0], x], [*r[1], 0.0], [*r[2], 0.0], [0, 0, 0, 1]]

    def get_current_head_pose(self):
        return self.pose

    def get_current_joint_positions(self):
        return [self.body] + [0.0] * 6, list(self.antennas)

    def set_target(self, head=None, antennas=None, body_yaw=None):
        self.sent.append((head, antennas, body_yaw))
        if not self.stuck:
            if head is not None:
                self.pose = head
            if antennas is not None:
                self.antennas = list(antennas)
            if body_yaw is not None:
                self.body = body_yaw


def test_present_pose_is_read_in_the_governors_terms():
    p = read_present(Mini(yaw=0.5, pitch=0.2, roll=-0.1, body=0.3, antennas=(0.1, -0.2))).positions
    assert p == pytest.approx({"head_yaw": 0.2, "head_pitch": 0.2, "head_roll": -0.1, "body_yaw": 0.3, "antenna_right": 0.1, "antenna_left": -0.2})


def test_it_will_not_take_over_a_sleeping_robot():
    asleep = Mini(pitch=0.5, roll=-0.05, yaw=-0.22, body=-0.18, antennas=(-3.03, 3.06), x=-0.05)
    with pytest.raises(NotReady, match="antenna_right"):
        check_start(read_present(asleep), PROFILE)
    check_start(read_present(Mini()), PROFILE)


def test_nothing_is_sent_until_the_pose_changes_and_then_in_the_sdks_frame():
    mini = Mini(body=0.2, yaw=0.2)
    link = MotorLink(mini, read_present(mini), matrix=lambda rows: rows)
    here = dict(read_present(mini).positions)
    link.send(here)
    assert mini.sent == [] and link.diverged(0.0) is None
    link.send({**here, "body_yaw": 0.4, "head_yaw": 0.1, "antenna_left": 0.05, "antenna_right": -0.05})
    [(head, antennas, body)] = mini.sent
    assert body == 0.4 and antennas == [-0.05, 0.05]  # [right, left]
    assert math.atan2(head[1][0], head[0][0]) == pytest.approx(0.5)  # from the base: body + head


def test_a_robot_that_does_not_follow_is_noticed():
    mini = Mini()
    link = MotorLink(mini, read_present(mini), matrix=lambda rows: rows)
    mini.stuck = True
    link.send({**read_present(mini).positions, "body_yaw": math.radians(40)})
    assert link.diverged(0.0) is None and "body_yaw" in link.diverged(1.0)


def test_motor_problems_are_named():
    ok = {"state": "running", "backend_status": {"motor_control_mode": "enabled", "error": None}}
    assert motor_problem(ok) is None
    assert "disabled" in motor_problem({**ok, "backend_status": {"motor_control_mode": "disabled"}})
    assert "hardware" in motor_problem({**ok, "backend_status": {"motor_control_mode": "enabled", "error": "overload"}})
    assert "stopped" in motor_problem({**ok, "state": "stopped"})


def quiet(n=320, level=0.001):
    return [(level if i % 2 else -level,) * 2 for i in range(n)]


def test_ears_cut_the_stream_into_chunks_and_trip_on_noise_or_silence():
    heard, queue = [], []
    ears = Ears(lambda: queue.pop(0) if queue else None, NoiseStop(heard.append))
    queue.extend(quiet(500) for _ in range(100))
    t = [0.0]

    def clock():
        t[0] += 0.05
        return t[0]

    queue.clear()
    feed = [quiet(1600) for _ in range(40)]
    ears.read = lambda: queue.pop(0) if queue else None
    ears.calibrate(2.0, clock=clock, sleep=lambda s: queue.extend(feed[:1]))
    queue.append(quiet(500))
    assert ears.pump(t[0]) is False
    queue.append(quiet(640, 0.5))
    assert ears.pump(t[0]) is True and heard[0].startswith("loud noise")
    ears.stop.reset()
    assert ears.pump(t[0] + 2.0) is True and "no audio" in heard[-1]


def test_an_endless_microphone_does_not_hold_up_the_caller():
    def read():
        time.sleep(0.002)
        return quiet(160)  # like the SDK: it waits for audio, and there is always more

    microphone = Buffered(read)
    ears = Ears(microphone.take, NoiseStop(lambda reason: None))
    started = time.monotonic()
    ears.calibrate(1.5)
    assert time.monotonic() - started < 3.0
    slowest = 0.0
    for _ in range(100):
        a = time.monotonic()
        assert ears.pump(a) is False
        slowest = max(slowest, time.monotonic() - a)
        time.sleep(0.01)
    microphone.close()
    assert slowest < 0.05


def jpeg(width, height):
    return b"\xff\xd8\xff\xe0\x00\x04ab\xff\xc0\x00\x0b\x08" + struct.pack(">HH", height, width) + b"\x01\x01\x11\x00\xff\xd9"


class FakeDetector(Detector):
    def __init__(self):
        self.calls = []

    def detect(self, data, keep):
        self.calls.append(keep)
        person = {"label": "person", "conf": 0.9, "box": [0, 0, 640, 360]}
        return [{**person, "label": "Alex", "name": "Alex"}] if keep else [person]

    def people(self):
        return ["Alex Example"]


def look(eyes):
    """One picture, recognised; returns the frame or None."""
    eyes.grab_step()
    eyes.detect_step()
    frames = [v for e, v in eyes.poll(None, 0) if e == "frame"]
    return frames[0] if frames else None


def test_eyes_place_a_frame_with_the_pose_at_capture_and_only_keep_it_for_a_name():
    assert jpeg_size(jpeg(1280, 720)) == (1280, 720)
    t, detector = [10.0], FakeDetector()
    eyes = Eyes(lambda: jpeg(1280, 720), detector, Camera.wireless(), clock=lambda: t[0], delay_s=0.1)
    assert look(eyes) is None and eyes.frames == 0  # no pose known for then
    level, turned = head_rotation(), head_rotation(30)
    eyes.moved_to(9.9, level)
    eyes.moved_to(10.0, turned)
    t[0] = 10.0
    eyes._next = 0.0
    frame = look(eyes)
    assert frame.head == level and frame.captured == pytest.approx(9.9) and detector.calls[-1] is False and frame.shot is None
    eyes.want("alex")
    eyes._next = 0.0
    assert look(eyes).sightings[0].name == "Alex" and detector.calls[-2:] == [False, True]
    eyes.want("cup")
    eyes._next = 0.0
    look(eyes)
    assert detector.calls[-1] is False


def test_a_picture_that_was_asked_for_waits_until_the_head_is_still():
    t = [0.0]
    eyes = Eyes(lambda: jpeg(1280, 720), FakeDetector(), Camera.wireless(), clock=lambda: t[0], delay_s=0.0)
    eyes.look_around(False)
    for i in range(100):  # turning at 30 deg/s
        t[0] = i * 0.01
        eyes.moved_to(t[0], head_rotation(0.3 * i))
    assert eyes.grab_step() is False  # nothing asked, and not looking around
    eyes.shoot(7)
    assert eyes.grab_step() is False  # still turning
    for i in range(100, 130):
        t[0] = i * 0.01
        eyes.moved_to(t[0], head_rotation(29.7))
    assert eyes.grab_step() is True and [e for e in eyes.poll(None, 0) if e[0] != "raw"] == [("taken", 7)]
    eyes.detect_step()
    [(event, frame)] = eyes.poll(None, 0)
    assert event == "frame" and frame.shot == 7 and frame.sharp


def test_sighting_boxes_are_fractions_and_a_name_is_still_a_person():
    [s] = sightings([{"label": "Alex", "name": "Alex", "conf": 0.8, "box": [128, 72, 640, 360]}], 1280, 720)
    assert (s.label, s.name, s.box) == ("person", "Alex", (0.1, 0.1, 0.5, 0.5))


class Room:
    """Fake time and ears for the step test: `noises` are the times a loud noise happens."""

    def __init__(self, noises=()):
        self.t, self.noises, self.level_dbfs, self.told = 0.0, list(noises), -60.0, []
        self.stop = self
        self.trip = None

    def pump(self, now):
        if self.noises and now >= self.noises[0]:
            self.noises.pop(0)
            self.trip("loud noise (test)")

    def reset(self):
        pass

    def flush(self, now):
        while self.noises and now >= self.noises[0]:
            self.noises.pop(0)  # thrown away, not judged


def runner(noises, answers=(), present=None):
    room, sent, answers = Room(noises), [], list(answers)
    governor = Governor({"body_yaw": PROFILE.limits["body_yaw"]}, PROFILE.dt, PROFILE.stale_after_s, {"body_yaw": 0.0}, 0.0)
    room.trip = governor.trip

    def sleep(s):
        room.t += s

    r = Runner(governor, "body", room, lambda p: sent.append(p["body_yaw"]), lambda: room.t, sleep,
               lambda q: answers.pop(0) if answers else "", room.told.append,
               present=present)
    return r, room, sent


def test_nothing_moves_until_the_noise_is_heard():
    r, room, sent = runner([])
    with pytest.raises(NotArmed):
        r.arm(timeout_s=3.0)
    with pytest.raises(NotArmed):
        r.move(10.0)
    assert set(sent) == {0.0}


def test_noise_from_before_it_asked_to_be_armed_does_not_arm_it():
    r, room, sent = runner([0.1])
    with pytest.raises(NotArmed):
        r.arm(timeout_s=3.0)


def test_turning_the_body_holds_the_heads_motors_where_they_are():
    class Joints:
        sent = []

        def _set_joint_positions(self, head_joint_positions=None, antennas_joint_positions=None):
            self.sent.append((head_joint_positions, antennas_joint_positions))

    mini = Joints()
    send = body_sender(mini, [-0.6, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    send({"body_yaw": -0.6})
    assert mini.sent == []
    send({"body_yaw": -0.5})
    assert mini.sent == [([-0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0], None)]


def test_a_robot_that_ignores_the_commands_is_stopped_and_said():
    r, room, sent = runner([1.5], present=lambda: 0.0)  # reports nothing moved
    r.arm()
    assert r.move(60.0) is False and "not following" in r.governor.trip_reason
    assert math.degrees(sent[-1]) < 55.0


def test_it_moves_slowly_once_armed_and_a_noise_stops_it_where_it_is():
    r, room, sent = runner([1.5])
    r.arm()
    assert r.move(5.0) is True and math.degrees(sent[-1]) == pytest.approx(5.0, abs=0.6)
    room.noises = [room.t + 1.0]
    assert r.move(40.0) is False
    for _ in range(300):
        r._tick(None)
    assert 8.0 < math.degrees(sent[-1]) < 30.0  # stopped on the way from 5 to 40, then coasted
    assert max(abs(b - a) for a, b in zip(sent, sent[1:])) <= math.radians(20.0) * PROFILE.dt * 1.5


def test_body_steps_are_small_and_measured_from_where_it_starts():
    got = steps_for("body", -75.0, 75.0, start=-35.0)
    assert got == [-25.0, -15.0, 5.0, -35.0, -45.0, -55.0, -75.0, -35.0]
    assert steps_for("body", -75.0, 75.0, start=60.0)[:3] == [70.0, 60.0, 50.0]  # no step past the limit


def sticky(trim_on, goal=20.0, pull=4.0):
    """A body that stops `pull` degrees short of whatever it is told, as the real one does."""
    trim, here, told = Trim(), 0.0, math.radians(goal)
    for i in range(500):
        extra = trim.update(i * 0.01, told, here, resting=True) if trim_on else 0.0
        short = told + extra - here
        if abs(short) > math.radians(pull):
            here += short - math.copysign(math.radians(pull), short)
    return math.degrees(here), math.degrees(trim.value)


def test_the_nudge_gets_a_sticky_body_to_the_goal_and_is_bounded():
    assert sticky(False)[0] == pytest.approx(16.0, abs=0.1)
    here, extra = sticky(True)
    assert here == pytest.approx(20.0, abs=0.6) and extra < 5.0
    here, extra = sticky(True, pull=30.0)  # something in the way
    assert extra == pytest.approx(10.0) and here < 1.0


def test_the_nudge_is_let_go_while_moving_and_held_when_stopped():
    trim = Trim()
    for i in range(100):
        trim.update(i * 0.01, 0.2, 0.0, resting=True)
    held = trim.value
    assert held > 0.05 and trim.update(1.0, 0.2, 0.0, resting=True, frozen=True) == held
    for i in range(200):
        trim.update(1.0 + i * 0.01, 0.5, 0.0, resting=False)
    assert trim.value == 0.0


def test_the_head_correction_stays_inside_the_limits_and_clear_of_the_body():
    limits = PROFILE.limits
    zero = {n: 0.0 for n in limits}
    goal = {**zero, "head_yaw": math.radians(20), "head_pitch": math.radians(5)}
    short = {**zero, "head_yaw": math.radians(15), "head_pitch": math.radians(8)}
    trim = PoseTrim(PoseTrim.HEAD, limits)
    for i in range(300):
        trim.update(i * 0.01, goal, short, resting=True)
    sent = trim.apply(goal)
    assert math.degrees(sent["head_yaw"]) == pytest.approx(28) and math.degrees(sent["head_pitch"]) == pytest.approx(-3)
    assert sent["body_yaw"] == 0.0
    edge = {**goal, "head_yaw": limits["head_yaw"].hi}
    assert trim.apply(edge)["head_yaw"] == limits["head_yaw"].hi
    close = PoseTrim(PoseTrim.HEAD, limits, table=lambda yaw, pitch, roll: 0.001)
    close.trims = trim.trims
    assert close.apply(goal) == goal


def test_the_daemon_may_miss_twice_but_a_reported_fault_counts_at_once():
    ok = {"state": "running", "backend_status": {"motor_control_mode": "enabled"}}
    answers = [None, None, ok, None, None, None, {**ok, "state": "stopped"}]

    def status():
        answer = answers.pop(0)
        if answer is None:
            raise OSError("timed out")
        return answer

    watch = MotorWatch(status)
    found = [watch.problem() for _ in range(7)]
    assert found[:5] == [None] * 5
    assert "does not answer" in found[5]
    assert "stopped" in found[6]
