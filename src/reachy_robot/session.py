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
        mini.media.start_recording()
        try:
            yield mini
        finally:
            while _readers:
                _readers.pop().close()
            mini.media.stop_recording()


def ears_for(mini, on_trip) -> Ears:
    microphone = Buffered(mini.media.get_audio_sample)
    _readers.append(microphone)
    # A quiet room reads about -90 dBFS through the array's noise suppression; a dead microphone reads about -180.
    return Ears(microphone.take, NoiseStop(on_trip, min_noise_floor_dbfs=-120.0, min_threshold_dbfs=-20.0, max_threshold_dbfs=-8.0, min_margin_db=6.0), mini.media.get_input_audio_samplerate())
