"""Attention controller: the point list's odds and ordering rule, the anchors, their priorities, and determinism."""

import math
import random

import pytest

from reachy_attention import AttentionConfig, AttentionController, Detection, PointPicker

DT = 0.1


def person(tid, box=(0.4, 0.2, 0.6, 0.8), conf=0.9, **kw):
    return Detection(tid, "person", conf, box, **kw)


def thing(tid, label="cup", box=(0.1, 0.1, 0.2, 0.3), conf=0.8):
    return Detection(tid, label, conf, box)


def make(seed=1, **cfg):
    return AttentionController(random.Random(seed), AttentionConfig(**cfg))


# ---- the point list (operator's design) --------------------------------------------------------------------------------------------
def test_the_odds_for_three_points_are_577_239_184():
    rng = random.Random(0)
    picker = PointPicker(rng)
    n = 200_000
    counts = {"center": 0, "less_recent": 0, "more_recent": 0}
    for _ in range(n):
        before = list(picker.order)
        name = picker.pick()
        if name == "center":
            counts["center"] += 1
        elif name == before[1]:
            counts["less_recent"] += 1
        else:
            counts["more_recent"] += 1
    assert counts["center"] / n == pytest.approx(0.577, abs=0.006)
    assert counts["less_recent"] / n == pytest.approx(0.239, abs=0.006)
    assert counts["more_recent"] / n == pytest.approx(0.184, abs=0.006)


def test_centre_never_moves_and_a_picked_corner_goes_to_the_end():
    picker = PointPicker(random.Random(3))
    for _ in range(5000):
        before = list(picker.order)
        name = picker.pick()
        assert picker.order[0] == "center"
        if name == "center":
            assert picker.order == before
        else:
            assert picker.order[-1] == name and sorted(picker.order) == sorted(before)


def test_a_higher_exponent_prefers_the_centre_more():
    def centre_share(exp):
        p = PointPicker(random.Random(5), exponent=exp)
        return sum(p.pick() == "center" for _ in range(60000)) / 60000

    assert centre_share(3.0) == pytest.approx(0.693, abs=0.01)
    assert centre_share(3.0) > centre_share(2.0) > centre_share(1.0)


def test_corners_are_inset_so_a_glance_lands_on_the_object():
    p = PointPicker(random.Random(0), inset=0.25)
    box = (0.2, 0.2, 0.6, 0.8)
    assert p.point("center", box) == pytest.approx((0.4, 0.5))
    assert p.point("top_left", box) == pytest.approx((0.3, 0.35))
    assert p.point("top_right", box) == pytest.approx((0.5, 0.35))
    with pytest.raises(ValueError):
        PointPicker(random.Random(0), inset=0.5)


# ---- the primary anchor ------------------------------------------------------------------------------------------------------------
def test_a_person_becomes_the_primary_and_the_gaze_stays_on_them():
    c = make()
    now = 0.0
    for _ in range(300):
        now += DT
        g = c.update(now, [person(7), thing(2)])
        assert g is not None and g.mode == "primary" and g.track_id == 7
        assert 0.4 <= g.x <= 0.6 and 0.2 <= g.y <= 0.8  # always on the person's box


def test_gaze_points_change_on_a_timer_not_every_frame():
    c = make(dwell_base_s=1.0, dwell_jitter_s=0.0)
    now, changes, last = 0.0, 0, None
    for _ in range(600):
        now += DT
        g = c.update(now, [person(1)])
        pt = (round(g.x, 6), round(g.y, 6))
        if pt != last:
            changes += 1
            last = pt
    # About 38 picks in 60 s; a centre pick after a centre pick does not move the gaze, so about 25 visible changes. Never one per frame (600).
    assert 15 <= changes <= 45


def test_the_primary_does_not_flip_between_similar_people():
    c = make()
    now, switches, prev = 0.0, 0, None
    rng = random.Random(11)
    for _ in range(600):
        now += DT
        a, b = person(1, conf=0.8 + rng.uniform(-0.05, 0.05)), person(2, conf=0.8 + rng.uniform(-0.05, 0.05))
        g = c.update(now, [a, b])
        if prev is not None and g.track_id != prev:
            switches += 1
        prev = g.track_id
    assert switches == 0  # confidence jitter is below the margin


def test_a_speaker_takes_over_quickly_but_not_instantly():
    c = make()
    now = 0.0
    for _ in range(30):
        now += DT
        c.update(now, [person(1), person(2)], speaking_track_id=None)
    first = c.update(now + DT, [person(1), person(2)], speaking_track_id=None).track_id
    got = None
    for i in range(30):
        now += DT
        g = c.update(now, [person(1), person(2)], speaking_track_id=2 if first == 1 else 1)
        if g.track_id != first:
            got = i
            break
    assert got is not None and got * DT <= 1.0  # within a second of someone else starting to speak


def test_an_identified_person_outranks_an_unidentified_one_of_equal_confidence():
    c = make()
    g = c.update(0.0, [person(1), person(2, name="Alex", name_confidence=0.9)])
    assert g.track_id == 2


def test_a_person_out_of_sight_for_a_moment_is_held_not_dropped():
    c = make(lost_grace_s=1.0)
    now = 0.0
    for _ in range(20):
        now += DT
        c.update(now, [person(1)])
    for _ in range(5):  # half a second without them
        now += DT
        assert c.update(now, []) is None  # hold, do not wander off
    now += DT
    assert c.update(now, [person(1)]).track_id == 1  # still the primary on return


def test_the_face_box_is_used_when_there_is_one():
    c = make()
    face = (0.45, 0.2, 0.55, 0.3)
    g = c.update(0.0, [person(1, face_box=face)])
    assert 0.45 <= g.x <= 0.55 and 0.2 <= g.y <= 0.3


def test_low_confidence_detections_are_ignored():
    c = make(min_confidence=0.4)
    assert c.update(0.0, [person(1, conf=0.2)]) is None


# ---- the transient anchor -----------------------------------------------------------------------------------------------------------
def test_look_at_turns_to_the_object_captures_and_returns_to_the_person():
    c = make()
    now = 0.0
    for _ in range(30):
        now += DT
        c.update(now, [person(1), thing(9, box=(0.0, 0.0, 0.1, 0.1))])
    rid = c.request_look(9, now)
    assert isinstance(rid, int)
    seen_transient, box = False, [0.0, 0.0, 0.1, 0.1]
    for step in range(100):
        now += DT
        # The head turns toward the object: it drifts toward the frame centre.
        box = [v + (0.45 - v) * 0.3 if i % 2 == 0 else v + (0.5 - v) * 0.3 for i, v in enumerate(box)]
        g = c.update(now, [person(1), thing(9, box=tuple(box))])
        events = c.drain_events()
        if g is not None and g.mode == "transient":
            seen_transient = True
            assert g.track_id == 9 and g.steady is True
        if events:
            assert events[0].outcome == "acquired" and events[0].track_id == 9 and events[0].request_id == rid
            break
    assert seen_transient and events
    after = c.update(now + DT, [person(1), thing(9, box=tuple(box))])
    assert after.mode == "primary" and after.track_id == 1  # the primary was never unset


def test_a_second_request_is_refused_while_one_is_running_and_rate_limited_after():
    c = make(min_request_interval_s=2.0)
    c.update(0.0, [thing(1), thing(2)])
    assert isinstance(c.request_look(1, 0.0), int)
    assert c.request_look(2, 0.1) == "busy"
    c.halt()  # ends it
    c.resume()
    c.update(0.5, [thing(1), thing(2)])
    assert c.request_look(2, 0.5) == "rate_limited"
    assert isinstance(c.request_look(2, 2.5), int)


def test_an_unknown_track_is_refused():
    c = make()
    c.update(0.0, [thing(1)])
    assert c.request_look(99, 0.0) == "unknown_track"


def test_a_target_that_vanishes_reports_lost():
    c = make(lost_grace_s=0.5)
    c.update(0.0, [thing(1)])
    rid = c.request_look(1, 0.0)
    now = 0.0
    for _ in range(10):
        now += DT
        c.update(now, [])
    ev = c.drain_events()
    assert [e.outcome for e in ev] == ["lost"] and ev[0].request_id == rid


def test_a_target_that_never_centres_times_out():
    c = make(acquire_timeout_s=2.0)
    far = thing(1, box=(0.0, 0.0, 0.1, 0.1))
    c.update(0.0, [far])
    c.request_look(1, 0.0)
    now = 0.0
    for _ in range(40):
        now += DT
        c.update(now, [far])
    assert [e.outcome for e in c.drain_events()] == ["timeout"]


def test_no_capture_while_the_head_is_still_moving():
    c = make(acquire_frames=3)
    centred = thing(1, box=(0.45, 0.45, 0.55, 0.55))
    c.update(0.0, [centred])
    c.request_look(1, 0.0)
    now = 0.0
    for _ in range(20):
        now += DT
        c.update(now, [centred], head_settled=False)
    assert c.drain_events() == []  # centred but not settled: a blurred frame is not a capture
    for _ in range(5):
        now += DT
        c.update(now, [centred], head_settled=True)
    assert [e.outcome for e in c.drain_events()] == ["acquired"]


# ---- halt, priority, idle -----------------------------------------------------------------------------------------------------------
def test_halt_overrides_everything_and_cancels_a_look():
    c = make()
    c.update(0.0, [person(1), thing(2)])
    c.request_look(2, 0.0)
    c.halt()
    assert c.update(0.1, [person(1), thing(2)]) is None
    assert [e.outcome for e in c.drain_events()] == ["cancelled"]
    assert c.request_look(2, 5.0) == "halted"
    c.resume()
    assert c.update(5.1, [person(1)]) is not None


def test_idle_cycles_through_objects_never_the_same_twice_in_a_row():
    # A fixed 1 s dwell makes a repeat observable: with 3 objects a repeat would happen about a third of the time, so the target would NOT change at
    # every boundary. 150 s is about 140 dwells (each ends on the first 0.1 s tick at or after 1.0 s); honouring the rule gives about 141 changes, a
    # third fewer (about 95) if repeats were allowed.
    c = make(object_dwell_s=(1.0, 1.0), idle_after_s=0.0)
    objs = [thing(1), thing(2), thing(3)]
    now, order = 0.0, []
    for _ in range(1500):
        now += DT
        g = c.update(now, objs)
        assert g.mode == "idle"
        if not order or g.track_id != order[-1]:
            order.append(g.track_id)
    assert set(order) == {1, 2, 3}
    assert len(order) - 1 >= 130
    assert all(a != b for a, b in zip(order, order[1:]))


def test_idle_waits_a_few_seconds_after_a_person_leaves_then_a_person_preempts_it():
    c = make(idle_after_s=3.0, lost_grace_s=0.5)
    now = 0.0
    for _ in range(20):
        now += DT
        c.update(now, [person(1)])
    for _ in range(25):  # 2.5 s with only an object in view: not idle yet
        now += DT
        g = c.update(now, [thing(5)])
    assert g is None
    for _ in range(10):
        now += DT
        g = c.update(now, [thing(5)])
    assert g is not None and g.mode == "idle"
    now += DT
    assert c.update(now, [thing(5), person(2)]).mode == "primary"  # a person preempts at once


def test_idle_with_nothing_to_look_at_holds():
    c = make(idle_after_s=0.0)
    assert c.update(0.0, []) is None


def test_the_same_seed_gives_the_same_gaze_sequence():
    def run(seed):
        c = make(seed)
        now, out = 0.0, []
        for _ in range(800):
            now += DT
            g = c.update(now, [person(1), thing(4)])
            out.append((g.mode, g.track_id, round(g.x, 6), round(g.y, 6)))
        return out

    assert run(42) == run(42)
    assert run(42) != run(43)


def test_a_glance_at_something_small_is_still_big_enough_to_see():
    p = PointPicker(random.Random(0), inset=0.25, min_glance_deg=4.0, view_deg=(70.0, 43.0))
    small = (0.50, 0.50, 0.52, 0.52)
    for corner, side in (("top_left", -1), ("top_right", 1)):
        x, y = p.point(corner, small)
        assert math.hypot((x - 0.51) * 70, (y - 0.51) * 43) == pytest.approx(4.0) and (x - 0.51) * side > 0 and y < 0.51
    big = (0.2, 0.2, 0.6, 0.8)
    assert p.point("top_left", big) == pytest.approx((0.3, 0.35))  # already further than that: unchanged
