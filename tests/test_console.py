import math
import pytest
from pathlib import Path

from reachy_bridge.body import RobotBody
from reachy_governor.clearance import Clearance
from reachy_governor.governor import Governor
from reachy_governor.limits import load_profile
from reachy_robot.console import Lines, converse
from reachy_world.geometry import Camera

ROOT = Path(__file__).resolve().parents[1]
PROFILE = load_profile(ROOT / "limits" / "reachy_mini_wireless.json", "first_run")


class Script:
    """Typed lines, each at its time."""

    def __init__(self, t, lines):
        self.t, self.lines = t, list(lines)

    def waiting(self):
        if self.lines and self.t[0] >= self.lines[0][0]:
            return self.lines.pop(0)[1]
        return None


def test_commands_drive_the_body_and_results_are_told():
    t, said = [0.0], []
    table = Clearance(ROOT / "limits" / "reachy_mini_head_body.clr")
    g = Governor(PROFILE.limits, PROFILE.dt, PROFILE.stale_after_s, {n: 0.0 for n in PROFILE.limits}, 0.0, PROFILE.workspace_ok, table)

    class Rig:
        body = RobotBody(g, table, Camera.wireless(), lambda head, now: [], said.append)

        class eyes:
            failures, error = 0, ""

        def before(self, now):
            pass

        def after(self, now, positions):
            pass

    script = Script(t, [(0.1, "find cup"), (80.0, "list"), (81.0, "nonsense"), (82.0, "find cup"), (83.0, "stop"), (84.0, "quit")])
    converse(Rig(), script, PROFILE.dt, said.append, clock=lambda: t[0], sleep=lambda s: t.__setitem__(0, t[0] + s))
    text = "\n".join(said)
    assert "not_found after" in text and "nothing remembered yet" in text and "find <thing" in said[-4] + text and "stopped" in text
    assert t[0] < 90 and all(abs(v) < math.radians(1) for v in g.velocities.values())


def test_the_keyboard_is_read_without_waiting_and_ends_with_quit():
    lines = Lines(iter(["find cup\n"]))
    assert lines.ask("") == "find cup" and lines.ask("") == "quit" and lines.waiting() is None


def test_only_what_was_asked_for_is_remembered_on_weak_evidence():
    from reachy_robot.eyes import sightings
    from reachy_world.geometry import head_rotation
    from reachy_world.memory import World

    found = [{"label": label, "conf": conf, "box": [500, 300, 600, 400]} for label, conf in (("cup", 0.4), ("playroom", 0.9))]
    seen = sightings(found, 1280, 720)
    assert [s.label for s in seen] == ["cup"]
    world = World(Camera.wireless())
    world.see(seen, head_rotation(), 1.0)
    assert not world.entries
    world.wanted = "cup"
    world.see(seen, head_rotation(), 2.0)
    assert len(world.entries) == 1


def test_point_still_works_after_a_flickering_thing_is_given_up_on():
    from reachy_world.geometry import head_rotation
    from reachy_world.memory import Sighting, World

    world, head = World(Camera.wireless()), head_rotation()
    world.wanted = "succulent"
    world.see([Sighting("succulent", 0.4, (0.45, 0.45, 0.55, 0.55))], head, 1.0)
    for i in range(12):
        world.see([], head, 1.1 + i * 0.25)
    assert not world.find("succulent", 5.0)
    assert world.recall("Succulent", 5.0)[0].label == "succulent" and not world.recall("cup", 5.0)


def test_it_faces_front_again_three_seconds_after_pointing_unless_told_to_stop():
    from reachy_world.geometry import head_rotation
    from reachy_world.memory import Sighting

    def run(stop_at=None):
        table = Clearance(ROOT / "limits" / "reachy_mini_head_body.clr")
        g = Governor(PROFILE.limits, PROFILE.dt, PROFILE.stale_after_s, {n: 0.0 for n in PROFILE.limits}, 0.0, PROFILE.workspace_ok, table)
        body = RobotBody(g, table, Camera.wireless(), lambda head, now: None, lambda s: None)
        body.world.wanted = "cup"
        body.world.see([Sighting("cup", 0.9, (0.45, 0.6, 0.55, 0.7))], head_rotation(60), 0.0)
        body.point("1", "cup", None, None)
        t, arrived, turned = 0.0, None, {}
        while t < 30:
            t += PROFILE.dt
            body.step(t)
            if body.poll():
                arrived = t
                turned = dict(g.positions)
            if stop_at and arrived and abs(t - arrived - stop_at) < PROFILE.dt / 2:
                body.hold()
            if arrived and t - arrived < 2.9:
                assert g.positions == pytest.approx(turned, abs=0.02)
        return turned, g.positions

    turned, end = run()
    assert abs(math.degrees(turned["body_yaw"] + turned["head_yaw"])) > 45
    assert all(abs(end[n]) < math.radians(0.5) for n in ("body_yaw", "head_yaw", "head_pitch"))
    turned, end = run(stop_at=1.0)
    assert end["body_yaw"] + end["head_yaw"] == pytest.approx(turned["body_yaw"] + turned["head_yaw"], abs=0.02)


def test_list_shows_scores_and_the_threshold_can_be_changed():
    from reachy_robot.console import command
    from reachy_world.geometry import head_rotation
    from reachy_world.memory import Sighting

    table = Clearance(ROOT / "limits" / "reachy_mini_head_body.clr")
    g = Governor(PROFILE.limits, PROFILE.dt, PROFILE.stale_after_s, {n: 0.0 for n in PROFILE.limits}, 0.0, PROFILE.workspace_ok, table)
    body, said = RobotBody(g, table, Camera.wireless(), lambda head, now: None, lambda s: None), []
    seen = [Sighting("tree frog", 0.6, (0.45, 0.45, 0.55, 0.55))]
    body.world.see(seen, head_rotation(), 0.0)
    command(body, "list", 1, said.append)
    assert "best 0.60" in said[-1] and "tree frog" in said[-1]
    command(body, "threshold 0.7", 2, said.append)
    body.world.see(seen, head_rotation(), 1.0)
    assert not body.world.entries
    command(body, "threshold lots", 3, said.append)
    assert "0.70" in said[-1]


def test_without_a_noise_stop_the_status_says_so_and_reset_works():
    from reachy_robot.body import HardwareBody
    from reachy_robot.steptest import Deaf

    table = Clearance(ROOT / "limits" / "reachy_mini_head_body.clr")
    g = Governor(PROFILE.limits, PROFILE.dt, PROFILE.stale_after_s, {n: 0.0 for n in PROFILE.limits}, 0.0, PROFILE.workspace_ok, table)

    class Eyes:
        def shoot(self, n):
            pass

    body = HardwareBody(g, table, Camera.wireless(), Eyes(), Deaf())
    assert body.status()["noise_stop"] == "absent"
    g.trip("x")
    assert body.reset() and not g.tripped


def test_unattended_says_yes_to_waking_and_sleeps_afterwards():
    from reachy_robot.console import Unattended
    from reachy_robot.steptest import with_head_awake

    class Mini:
        calls = []

        def __getattr__(self, name):
            return lambda: self.calls.append(name)

    mini = Mini()
    assert with_head_awake(mini, Unattended().ask, lambda s: None, lambda: 0) == 0
    assert mini.calls == ["enable_motors", "wake_up", "goto_sleep", "disable_motors"]
