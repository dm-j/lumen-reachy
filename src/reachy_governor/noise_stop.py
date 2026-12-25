"""A loud-noise stop: the operator, watching the robot, makes a loud noise and the robot stops (docs/reachy.md S11).

An EXTRA safeguard, never the only one: the power button stays the primary stop. It fails closed: a dead or stalled microphone trips it, because a
safeguard that is silently gone is worse than one that is loudly broken.

Pure Python, no clock of its own (the caller passes `now`), no audio library. Feed it chunks of float samples in [-1, 1]. It decides locally on the
robot, with no network in the loop. When it trips it calls `on_trip(reason)`, normally `Governor.trip`, and stays latched until `reset()`.

Calibrate in the quiet room with the robot moving at the test speed, so the motors' own noise is part of the baseline.
"""

from __future__ import annotations

import math
from typing import Callable, Iterable, Optional, Sequence

_FLOOR = 1e-9  # avoids log(0); about -180 dBFS


def energy_dbfs(chunk: Sequence[float]) -> float:
    """RMS level of a chunk in dB relative to full scale (samples in [-1, 1])."""
    if not len(chunk):
        raise ValueError("empty audio chunk")
    ms = sum(float(x) * float(x) for x in chunk) / len(chunk)
    return 10.0 * math.log10(max(ms, _FLOOR * _FLOOR))


class NoiseStop:
    def __init__(
        self,
        on_trip: Callable[[str], None],
        chunk_s: float = 0.02,
        margin_db: float = 15.0,
        min_chunks: int = 1,
        percentile: float = 99.0,
        min_noise_floor_dbfs: float = -85.0,
        max_threshold_dbfs: float = -10.0,
        dead_after_s: float = 0.5,
        min_threshold_dbfs: Optional[float] = None,
        min_margin_db: Optional[float] = None,
    ) -> None:
        if not (chunk_s > 0 and margin_db > 0 and min_chunks >= 1 and 50.0 <= percentile <= 100.0 and dead_after_s > 0):
            raise ValueError("bad NoiseStop parameters")
        self._on_trip = on_trip
        self.chunk_s = chunk_s
        self.margin_db = margin_db
        self.min_chunks = min_chunks
        self.percentile = percentile
        self.min_noise_floor_dbfs = min_noise_floor_dbfs
        self.max_threshold_dbfs = max_threshold_dbfs
        self.dead_after_s = dead_after_s
        # A quiet moment must not set a stop that ordinary talk trips, and a noisy one may still leave a shout clear above the room.
        self.min_threshold_dbfs = min_threshold_dbfs
        self.min_margin_db = margin_db if min_margin_db is None else min_margin_db
        self.threshold_dbfs: Optional[float] = None
        self.tripped = False
        self.reason: Optional[str] = None
        self._loud_run = 0
        self._silent_s = 0.0
        self._last_chunk_at: Optional[float] = None

    # ---- set-up ---------------------------------------------------------------------------------------------------------------------
    def calibrate(self, chunks: Iterable[Sequence[float]], now: float) -> float:
        """Learn the room's (and the motors') level. Refuses, with an error, when the result would not be a useful safeguard."""
        levels = sorted(energy_dbfs(c) for c in chunks)
        if len(levels) < int(1.0 / self.chunk_s):
            raise ValueError("calibration needs at least one second of audio")
        median = levels[len(levels) // 2]
        if median < self.min_noise_floor_dbfs:
            raise ValueError("the microphone looks dead: digital silence is not a real room")
        base = levels[min(len(levels) - 1, int(math.ceil(self.percentile / 100.0 * len(levels))) - 1)]
        threshold = base + self.margin_db
        if self.min_threshold_dbfs is not None:
            threshold = max(threshold, self.min_threshold_dbfs)
        if threshold > self.max_threshold_dbfs:  # the room, or a floor set above the ceiling
            if base + self.min_margin_db > self.max_threshold_dbfs:
                raise ValueError(f"too noisy to be a useful stop: the room reaches {base:.1f} dBFS, and the stop can be set no higher "
                                 f"than {self.max_threshold_dbfs}")
            threshold = self.max_threshold_dbfs
        self.threshold_dbfs = threshold
        self._last_chunk_at = float(now)
        self._loud_run = 0
        self._silent_s = 0.0
        return threshold

    # ---- running --------------------------------------------------------------------------------------------------------------------
    def feed(self, chunk: Sequence[float], now: float) -> bool:
        """Offer the next chunk. Returns True when (now or already) tripped. The trip happens inside this call, in the chunk that contains the noise."""
        if self.threshold_dbfs is None:
            raise RuntimeError("calibrate first: an uncalibrated detector is not a safeguard")
        self._last_chunk_at = float(now)
        if self.tripped:
            return True
        level = energy_dbfs(chunk)
        if level > self.threshold_dbfs:
            self._loud_run += 1
            if self._loud_run >= self.min_chunks:
                self._trip(f"loud noise ({level:.1f} dBFS over a threshold of {self.threshold_dbfs:.1f})")
                return True
        else:
            self._loud_run = 0
        # A microphone that goes to digital silence has stopped working: the safeguard is gone.
        if level < self.min_noise_floor_dbfs:
            self._silent_s += self.chunk_s
            if self._silent_s >= self.dead_after_s:
                self._trip("the microphone went silent")
                return True
        else:
            self._silent_s = 0.0
        return False

    def discard(self, now: float) -> None:
        """Audio arrived but is not to be judged (it queued up while everything stood still). It still shows the microphone is alive."""
        self._last_chunk_at = float(now)
        self._loud_run = 0

    def check_alive(self, now: float) -> bool:
        """Call regularly (for example each control tick). Trips if audio stopped arriving. Returns True when tripped."""
        if self.threshold_dbfs is None:
            raise RuntimeError("calibrate first: an uncalibrated detector is not a safeguard")
        if not self.tripped and self._last_chunk_at is not None and (now - self._last_chunk_at) > self.dead_after_s:
            self._trip("no audio is arriving from the microphone")
        return self.tripped

    def reset(self) -> None:
        """Clear the latch. Deliberate: nothing calls this on its own."""
        self.tripped = False
        self.reason = None
        self._loud_run = 0
        self._silent_s = 0.0

    # ---- internals ------------------------------------------------------------------------------------------------------------------
    def _trip(self, reason: str) -> None:
        self.tripped = True
        self.reason = reason
        self._on_trip(reason)
