import math

from reachy_bridge.body import IDLE_REST_S
from test_finding import Camera_


def at(c, name):
    return math.degrees(c.body.governor.positions[name])


def rested():
    c = Camera_()
    c.body.point("t", None, 60.0, 0.0)
    c.run(4)
    c.body.rest("r")
    return c, c.run(8)


def test_resting_bows_the_head_folds_the_antennas_and_stops_looking():
    c, said = rested()
    assert [(m["t"], m.get("result")) for m in said] == [("rest_done", "done")]
    assert at(c, "head_pitch") > 15 and abs(c.yaw()) < 1
    assert at(c, "antenna_left") > 135 and at(c, "antenna_right") < -135
    assert c.body.status()["mode"] == "resting" and c.body._view is None
    seen = len(c.body.world.entries)
    assert c.run(10) == [] and at(c, "head_pitch") > 15 and len(c.body.world.entries) <= seen  # stays down


def test_the_next_thing_asked_wakes_it():
    c, _ = rested()
    c.body.point("p", None, 30.0, 0.0)
    [done] = c.run(6)
    assert done["t"] == "point_done" and done["id"] == "p"
    assert abs(at(c, "antenna_left") - 10) < 1.5 and abs(at(c, "head_pitch")) < 3 and not c.body.resting

    c, _ = rested()
    c.body.picture("q", None)
    [got] = c.run(6)
    assert (got["t"], got["id"], got["result"]) == ("picture", "q", "ok") and abs(at(c, "head_pitch")) < 3

    c, _ = rested()
    c.body.find("f", "cup", False)
    [found] = c.run(20)
    assert found["t"] == "find_done" and found["result"] == "found"


def test_a_request_dropped_while_waking_is_still_answered_once():
    c, _ = rested()
    c.body.find("f", "cup", False)
    c.body.point("p", None, 0.0, 0.0)
    said = c.run(8)
    assert [(m["t"], m["id"]) for m in said] == [("find_done", "f"), ("point_done", "p")]
    c, _ = rested()
    c.body.picture("q", "cup")
    c.body.halt()
    [got] = c.body.poll()
    assert (got["t"], got["id"], got["result"]) == ("picture", "q", "failed")


def test_ten_minutes_with_nothing_asked_and_it_rests_by_itself_without_saying():
    c = Camera_()
    c.body.point("p", None, 30.0, 0.0)
    c.run(5)
    c.now += IDLE_REST_S - 60
    c.run(1)
    assert not c.body.resting
    c.body.picture("q", None)  # anything asked starts the ten minutes again
    c.run(1)
    c.now += IDLE_REST_S - 60
    assert c.run(1) == [] and not c.body.resting
    c.now += 60
    assert c.run(8) == [] and c.body.resting and at(c, "head_pitch") > 15


def test_waking_tilts_the_head_and_comes_back():
    c, _ = rested()
    c.body.point("p", None, 30.0, 0.0)
    rolls = []
    for _ in range(60):
        c.run(0.1)
        rolls.append(at(c, "head_roll"))
    assert max(rolls) > 18 and abs(rolls[-1]) < 1
