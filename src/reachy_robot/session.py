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
    return Ears(microphone.take, NoiseStop(on_trip), mini.media.get_input_audio_samplerate())
