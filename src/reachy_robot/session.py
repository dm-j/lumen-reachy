"""Connecting to the real robot: the SDK client, the microphone and the camera, set up the one way every tool here needs."""
from __future__ import annotations

import contextlib

from reachy_governor.noise_stop import NoiseStop

from .ears import Buffered, Ears


_readers: list[Buffered] = []


@contextlib.contextmanager
def robot():
    """The SDK client with automatic body yaw OFF, recording audio. It enables no motors and makes no move."""
    from reachy_mini import ReachyMini

    with ReachyMini(connection_mode="localhost_only", automatic_body_yaw=False) as mini:
        mini.media.play_sound = lambda *a, **k: None  # no jingles, waking and sleeping included: they clash with speaking and listening
        mini.media.start_recording()
        try:
            yield mini
        finally:
            while _readers:
                _readers.pop().close()
            mini.media.stop_recording()


# Where the stop is set, in dB below full scale (operator, 2026-12-25: cars outside tripped it at -11, their own noise measured -2).
STOP_FLOOR_DBFS, STOP_CEILING_DBFS = -6.0, -4.0


def ears_for(mini, on_trip, level: float | None = None) -> Ears:
    """`level` fixes the stop's threshold; without it the room decides, between the floor and the ceiling."""
    microphone = Buffered(mini.media.get_audio_sample)
    _readers.append(microphone)
    floor, ceiling = (STOP_FLOOR_DBFS, STOP_CEILING_DBFS) if level is None else (level, level)
    # A quiet room reads about -90 dBFS through the array's noise suppression; a dead microphone reads about -180.
    stop = NoiseStop(on_trip, min_noise_floor_dbfs=-120.0, min_threshold_dbfs=floor, max_threshold_dbfs=ceiling, min_margin_db=3.0)
    return Ears(microphone.take, stop, mini.media.get_input_audio_samplerate())
