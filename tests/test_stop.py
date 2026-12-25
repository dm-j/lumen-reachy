"""The latching trip and the loud-noise stop, separately and wired together. Audio is synthetic."""

import random
import threading

import pytest

from reachy_governor import AxisLimits, Governor
from reachy_governor.limits import load_profile
from reachy_governor.noise_stop import NoiseStop, energy_dbfs
from pathlib import Path

DT = 0.01
CHUNK = 320  # 20 ms at 16 kHz
LIMITS_FILE = Path(__file__).resolve().parent.parent / "limits" / "reachy_mini_wireless.json"


def noise(rng, dbfs, n=CHUNK):
    rms = 10 ** (dbfs / 20.0)
    return [rng.gauss(0.0, rms) for _ in range(n)]


def quiet_room(rng, seconds=3.0, dbfs=-50.0):
    return [noise(rng, dbfs) for _ in range(int(seconds / 0.02))]


class Box:
    tripped_with = None

    def __call__(self, reason):
        self.tripped_with = reason


# ---- the detector ------------------------------------------------------------------------------------------------------------------
def test_energy_is_in_dbfs():
    assert abs(energy_dbfs([1.0, -1.0, 1.0, -1.0]) - 0.0) < 1e-9
    assert abs(energy_dbfs([0.1] * 10) - (-20.0)) < 1e-6
    with pytest.raises(ValueError):
        energy_dbfs([])


def test_a_clap_trips_in_the_chunk_that_contains_it_and_quiet_does_not():
    rng = random.Random(1)
    box = Box()
    d = NoiseStop(box)
    d.calibrate(quiet_room(rng), now=0.0)
    now = 0.0
    for _ in range(20000):  # a long quiet stretch: no false trip
        now += 0.02
        assert d.feed(noise(rng, -50.0), now) is False
    assert not d.tripped and box.tripped_with is None
    assert d.feed(noise(rng, -12.0), now + 0.02) is True  # the clap
    assert d.tripped and "loud noise" in box.tripped_with


def test_it_latches_until_reset():
    rng = random.Random(2)
    d = NoiseStop(Box())
    d.calibrate(quiet_room(rng), 0.0)
    d.feed(noise(rng, -12.0), 0.02)
    assert d.feed(noise(rng, -50.0), 0.04) is True  # quiet again, still tripped
    d.reset()
    assert d.feed(noise(rng, -50.0), 0.06) is False


def test_min_chunks_ignores_a_single_spike_when_asked():
    rng = random.Random(3)
    d = NoiseStop(Box(), min_chunks=2)
    d.calibrate(quiet_room(rng), 0.0)
    assert d.feed(noise(rng, -12.0), 0.02) is False
    assert d.feed(noise(rng, -50.0), 0.04) is False  # the run was broken
    assert d.feed(noise(rng, -12.0), 0.06) is False
    assert d.feed(noise(rng, -12.0), 0.08) is True


def test_it_refuses_to_calibrate_on_a_dead_or_too_noisy_microphone():
    rng = random.Random(4)
    with pytest.raises(ValueError):
        NoiseStop(Box()).calibrate([[0.0] * CHUNK for _ in range(100)], 0.0)  # digital silence
    with pytest.raises(ValueError):
        NoiseStop(Box()).calibrate([noise(rng, -15.0) for _ in range(100)], 0.0)  # a room too loud for a noise to stand out
    with pytest.raises(ValueError):
        NoiseStop(Box()).calibrate([noise(rng, -50.0) for _ in range(10)], 0.0)  # under a second of audio


def test_an_uncalibrated_detector_is_not_a_safeguard():
    d = NoiseStop(Box())
    with pytest.raises(RuntimeError):
        d.feed([0.1] * CHUNK, 0.0)
    with pytest.raises(RuntimeError):
        d.check_alive(0.0)


def test_audio_that_stops_arriving_trips_it():
    rng = random.Random(5)
    box = Box()
    d = NoiseStop(box, dead_after_s=0.5)
    d.calibrate(quiet_room(rng), now=0.0)
    d.feed(noise(rng, -50.0), 0.02)
    assert d.check_alive(0.3) is False
    assert d.check_alive(0.6) is True
    assert "no audio" in box.tripped_with


def test_a_microphone_that_goes_silent_trips_it():
    rng = random.Random(6)
    box = Box()
    d = NoiseStop(box, dead_after_s=0.5)
    d.calibrate(quiet_room(rng), 0.0)
    now = 0.0
    tripped = False
    for _ in range(100):
        now += 0.02
        if d.feed([0.0] * CHUNK, now):
            tripped = True
            break
    assert tripped and "silent" in box.tripped_with


# ---- the governor's latching trip --------------------------------------------------------------------------------------------------
LIM = AxisLimits(-1.0, 1.0, 2.0, 10.0, 200.0)


def moving_governor(speed_frac=0.9):
    g = Governor({"yaw": LIM}, DT, 0.5, {"yaw": 0.0}, now=0.0)
    now = 0.0
    while abs(g.velocities["yaw"]) < speed_frac * 0.98 * LIM.vmax:
        now += DT
        g.set_targets({"yaw": 1.0}, now)
        g.step(now)
        assert now < 5
    return g, now


def run_until_stopped(g, now, limit_s=3.0):
    start = now
    while abs(g.velocities["yaw"]) > 1e-3 or abs(g.accelerations["yaw"]) > 1e-2:
        now += DT
        g.step(now)
        assert now - start < limit_s, "did not stop in time"
    return now


def test_a_trip_is_a_controlled_stop_within_the_margin():
    g, now = moving_governor()
    at_trip = g.positions["yaw"]
    prev_acc = g.accelerations["yaw"]
    g.trip("test")
    assert g.tripped and g.trip_reason == "test"
    ticks = 0
    while abs(g.velocities["yaw"]) > 1e-3 or abs(g.accelerations["yaw"]) > 1e-2:
        now += DT
        g.step(now)
        ticks += 1
        a = g.accelerations["yaw"]
        assert abs(a) <= LIM.amax * (1 + 1e-6) and abs(a - prev_acc) / DT <= LIM.jmax * (1 + 1e-6)  # still within every limit: a stop, not a wall
        prev_acc = a
        assert ticks < 300
    assert g.positions["yaw"] - at_trip <= g._axes["yaw"].margin  # it did not run on past its stopping allowance
    assert g.guard_events == 0


def test_targets_are_refused_while_tripped_and_reset_needs_rest():
    g, now = moving_governor()
    g.trip("test")
    assert g.set_targets({"yaw": -1.0}, now) is False  # refused, even a valid target
    with pytest.raises(ValueError):
        g.reset_trip()  # still moving
    now = run_until_stopped(g, now + DT)
    g.reset_trip()
    assert not g.tripped
    # A reset resumes nothing: the robot stays where it is until a new target arrives.
    here = g.positions["yaw"]
    for i in range(1, 100):
        g.step(now + i * DT)
    assert abs(g.positions["yaw"] - here) < 1e-6
    assert g.set_targets({"yaw": -0.5}, now + 1.0) is True


def test_the_first_reason_is_kept():
    g, _ = moving_governor()
    g.trip("first")
    g.trip("second")
    assert g.trip_reason == "first"


def test_a_trip_from_another_thread_stops_the_robot():
    g, now = moving_governor()
    gate = threading.Event()

    def audio_thread():
        gate.wait()
        g.trip("from the audio thread")

    t = threading.Thread(target=audio_thread)
    t.start()
    for i in range(1, 400):
        now += DT
        if i == 20:
            gate.set()
            t.join()
        g.set_targets({"yaw": 1.0}, now)  # the commander keeps streaming; it must be refused once tripped
        g.step(now)
    assert g.tripped and abs(g.velocities["yaw"]) < 1e-3
    assert g.guard_events == 0


# ---- wired together, on the real first-run profile ----------------------------------------------------------------------------------
def test_a_clap_stops_the_real_profile_in_time():
    p = load_profile(LIMITS_FILE, "first_run")
    g = Governor(p.limits, p.dt, p.stale_after_s, {n: 0.0 for n in p.limits}, now=0.0, workspace_ok=p.workspace_ok)
    rng = random.Random(9)
    d = NoiseStop(g.trip, chunk_s=0.02)
    d.calibrate(quiet_room(rng), 0.0)
    now = 0.0
    targets = {n: p.limits[n].hi for n in p.limits}
    clap_at = None
    for tick in range(1, 2000):
        now += p.dt
        g.set_targets(targets, now)
        g.step(now)
        if tick % 2 == 0:  # an audio chunk every 20 ms
            level = -12.0 if tick == 80 else -50.0
            if d.feed(noise(rng, level), now) and clap_at is None:
                clap_at = tick
        d.check_alive(now)
    assert clap_at == 80  # tripped in the chunk with the clap, not later
    assert g.tripped
    assert all(abs(v) < 1e-3 for v in g.velocities.values())  # everything came to rest
    assert g.guard_events == 0


def test_the_robots_settings_ignore_talk_and_put_up_with_a_noisy_room():
    def room(level_db, **kw):
        a = 10 ** (level_db / 20)
        stop = NoiseStop(lambda reason: None, min_threshold_dbfs=-20.0, max_threshold_dbfs=-8.0, min_margin_db=6.0, **kw)
        return stop, stop.calibrate([[a, -a] * 160 for _ in range(150)], 0.0)

    stop, threshold = room(-60.0)
    assert threshold == -20.0  # a silent room does not make talk at -25 a stop
    talk, shout = 10 ** (-25 / 20), 10 ** (-12 / 20)
    assert stop.feed([talk, -talk] * 160, 0.1) is False and stop.feed([shout, -shout] * 160, 0.12) is True
    assert room(-20.0)[1] == -8.0  # would have been -5: held at the most that can be asked of a shout
    with pytest.raises(ValueError, match="too noisy"):
        room(-12.0)
