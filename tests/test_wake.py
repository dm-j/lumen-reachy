import math
import pytest
from reachy_wake import TriggerError, WakeConfig, WakeEngine, EnergyThreshold

CFG = WakeConfig(base_threshold=0.5, ceiling_threshold=0.9, tau_s=100.0, cooldown_s=60.0,
                 max_wakes_per_hour=3, max_triggers=2, rearm_after_false_s=5.0,
                 default_trigger_cooldown_s=30.0, heartbeat_dead_after_s=10.0)


def eng(now=0.0):
    return WakeEngine(CFG, now)


def test_threshold_rises_and_interaction_resets():
    e = EnergyThreshold(CFG, 0.0)
    assert e.value(0) == pytest.approx(0.5)
    assert e.value(100) == pytest.approx(0.5 + 0.4 * (1 - math.exp(-1)))
    assert e.value(1e9) == pytest.approx(0.9)
    assert e.value(50) < e.value(100) < e.value(1000) <= 0.9
    e.interaction(500)
    assert e.value(500) == pytest.approx(0.5)


def test_clock_going_backwards_is_harmless():
    e = EnergyThreshold(CFG, 100.0)
    assert e.value(50) == pytest.approx(0.5)
    e.interaction(10)  # older than last: ignored
    assert e.value(100) == pytest.approx(0.5)


def test_judge_wakes_only_at_or_above_threshold():
    w = eng()
    assert not w.evaluate(0, 0.49).wake
    d = w.evaluate(0, 0.5)
    assert d.wake and d.reason == "judge"


def test_quiet_time_makes_waking_harder():
    w = eng()
    assert w.evaluate(1000, 0.8).reason == "below_threshold"  # threshold ~0.9 by now
    assert w.evaluate(1001, 0.95).wake


def test_wake_counts_as_interaction_and_lowers_threshold():
    w = eng()
    w.evaluate(1000, 0.95)
    assert w.status(1000)["threshold"] == pytest.approx(0.5)


def test_none_nan_and_out_of_range_scores_never_wake():
    w = eng()
    assert w.evaluate(1, None).reason == "no_input"
    for bad in (float("nan"), -0.1, 1.5, float("inf")):
        d = w.evaluate(2, bad)
        assert not d.wake and d.reason == "no_input" and d.score is None


def test_cooldown_blocks_second_wake():
    w = eng()
    assert w.evaluate(0, 0.99).wake
    d = w.evaluate(59, 0.99)
    assert not d.wake and d.reason == "cooldown"
    assert w.evaluate(60, 0.99).wake


def test_hourly_cap_and_window_slides():
    w = eng()
    for i in range(3):
        assert w.evaluate(i * 100, 0.99).wake
    d = w.evaluate(400, 0.99)
    assert not d.wake and d.reason == "hourly_cap"
    assert w.evaluate(3600, 0.99).wake  # first wake (t=0) has aged out


def test_explicit_trigger_bypasses_threshold():
    w = eng()
    tid = w.triggers.add(0, "detector", "cat in view", 10000)
    d = w.evaluate(5000, 0.0, {tid: True})  # threshold at ceiling, judge score zero
    assert d.wake and d.reason == "trigger" and d.trigger_id == tid


def test_explicit_trigger_still_obeys_cooldown_and_cap():
    w = eng()
    assert w.evaluate(0, 0.99).wake
    tid = w.triggers.add(1, "detector", "cat", 1000)
    d = w.evaluate(10, 0.0, {tid: True})
    assert not d.wake and d.reason == "cooldown" and d.trigger_id == tid
    w2 = eng()
    for i in range(3):
        w2.evaluate(i * 100, 0.99)
    tid = w2.triggers.add(300, "detector", "cat", 1000)
    assert w2.evaluate(400, 0.0, {tid: True}).reason == "hourly_cap"


def test_blocked_trigger_edge_is_consumed_not_replayed():
    w = eng()
    w.evaluate(0, 0.99)
    tid = w.triggers.add(1, "detector", "cat", 1000)
    w.evaluate(10, None, {tid: True})  # blocked by cooldown
    d = w.evaluate(70, None, {tid: True})  # gate open, but still the same sighting
    assert not d.wake


def test_edge_trigger_needs_false_period_to_rearm():
    w = eng()
    tid = w.triggers.add(0, "detector", "cat", 10000, cooldown_s=0)
    assert w.evaluate(0, None, {tid: True}).wake
    assert not w.evaluate(100, None, {tid: True}).wake   # still there
    w.evaluate(101, None, {tid: False})
    assert not w.evaluate(103, None, {tid: True}).wake   # flicker: false for only 2 s
    w.evaluate(200, None, {tid: False})
    w.evaluate(206, None, {tid: False})
    assert w.evaluate(300, None, {tid: True}).wake       # rearmed


def test_trigger_cooldown():
    w = WakeEngine(WakeConfig(base_threshold=.5, ceiling_threshold=.9, cooldown_s=1, rearm_after_false_s=1,
                              default_trigger_cooldown_s=1000, max_wakes_per_hour=50), 0)
    tid = w.triggers.add(0, "audio", "doorbell", 80000)
    assert w.evaluate(0, None, {tid: True}).wake
    w.evaluate(10, None, {tid: False}); w.evaluate(20, None, {tid: False})
    assert not w.evaluate(30, None, {tid: True}).wake
    w.evaluate(40, None, {tid: False}); w.evaluate(50, None, {tid: False})
    assert w.evaluate(1001, None, {tid: True}).wake


def test_trigger_expires():
    w = eng()
    tid = w.triggers.add(0, "judge", "someone sits down", 100)
    assert w.evaluate(99, None, {tid: True}).wake
    w2 = eng()
    tid = w2.triggers.add(0, "judge", "x", 100)
    assert not w2.evaluate(100, None, {tid: True}).wake
    assert w2.triggers.get(tid) is None


def test_trigger_validation_and_cap():
    w = eng()
    for kw in (dict(kind="telepathy", spec="x", ttl_s=1), dict(kind="audio", spec="  ", ttl_s=1),
               dict(kind="audio", spec="x", ttl_s=0), dict(kind="audio", spec="x", ttl_s=float("nan")),
               dict(kind="audio", spec="x", ttl_s=10**9), dict(kind="audio", spec="x", ttl_s=1, cooldown_s=-1)):
        with pytest.raises(TriggerError):
            w.triggers.add(0, **kw)
    w.triggers.add(0, "audio", "a", 10)
    w.triggers.add(0, "audio", "b", 10)
    with pytest.raises(TriggerError):
        w.triggers.add(0, "audio", "c", 10)
    w.triggers.add(11, "audio", "c", 10)  # the first two expired, room again


def test_two_triggers_same_tick_wake_once():
    w = eng()
    a = w.triggers.add(0, "detector", "a", 100)
    b = w.triggers.add(0, "detector", "b", 100)
    d = w.evaluate(1, None, {a: True, b: True})
    assert d.wake and d.trigger_id == a
    assert len([x for x in w.log if x.wake]) == 1


def test_log_has_only_numbers_and_ids():
    w = eng()
    tid = w.triggers.add(0, "detector", "SECRET DESCRIPTION", 100)
    w.evaluate(1, 0.3, {tid: True})
    for d in w.log:
        for v in vars(d).values():
            assert v is None or isinstance(v, (bool, int, float)) or v in (
                "judge", "trigger", "below_threshold", "cooldown", "hourly_cap", "no_input") or v == tid
    assert "SECRET" not in repr(list(w.log))


def test_log_is_bounded():
    w = WakeEngine(WakeConfig(log_size=10), 0)
    for i in range(100):
        w.evaluate(i, 0.0)
    assert len(w.log) == 10


def test_dead_watch_is_visible():
    w = eng()
    assert not w.status(0)["watch_ok"]  # nothing has ever reported
    w.heartbeat("detector", 0)
    w.heartbeat("judge", 0)
    assert w.status(5)["watch_ok"]
    w.heartbeat("judge", 20)
    s = w.status(20)
    assert not s["watch_ok"] and s["sources"]["detector"]["dead"] and not s["sources"]["judge"]["dead"]


def test_unevaluated_trigger_shows_stale():
    w = eng()
    tid = w.triggers.add(0, "detector", "cat", 1000)
    assert w.status(1)["triggers"][0]["stale"]
    w.evaluate(2, None, {tid: False})
    assert not w.status(3)["triggers"][0]["stale"]
    assert w.status(100)["triggers"][0]["stale"]


def test_config_validation():
    for kw in (dict(base_threshold=0.9, ceiling_threshold=0.5), dict(tau_s=0), dict(max_wakes_per_hour=0),
               dict(ceiling_threshold=1.5)):
        with pytest.raises(ValueError):
            WakeConfig(**kw)
