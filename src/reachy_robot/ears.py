"""The microphone, fed to the loud-noise stop. `pump(now)` takes whatever audio is waiting and cuts it into the detector's chunk size."""
from __future__ import annotations

import threading
import time
from collections import deque
from typing import Callable, Optional, Sequence

from reachy_governor.noise_stop import NoiseStop, energy_dbfs

RATE = 16000


class Buffered:
    """A microphone read on its own thread. The SDK's read waits for audio and audio never stops coming, so the control loop must not call it.

    `take()` returns what has arrived, at once, or None.
    """

    def __init__(self, read: Callable[[], Optional[Sequence]], keep: int = 200) -> None:
        self._read = read
        self._got: deque = deque(maxlen=keep)
        self._stopped = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stopped.is_set():
            try:
                samples = self._read()
            except Exception:
                return  # nothing more arrives, and the noise stop trips on that
            if samples is None or not len(samples):
                time.sleep(0.005)
            else:
                self._got.append(samples)

    def take(self) -> Optional[Sequence]:
        try:
            return self._got.popleft()
        except IndexError:
            return None

    def close(self) -> None:
        """Stop reading, and wait for the read in progress: the source is about to be shut."""
        self._stopped.set()
        self._thread.join(timeout=1.0)


class Ears:
    def __init__(self, read: Callable[[], Optional[Sequence]], stop: NoiseStop, rate: int = RATE) -> None:
        """`read()` returns samples as (n, channels) or (n,) floats in [-1, 1], or None when nothing is waiting. It must not wait for audio."""
        self.read, self.stop = read, stop
        self.size = int(round(rate * stop.chunk_s))
        self._pending: list[float] = []
        self.level_dbfs: Optional[float] = None

    def _chunks(self):
        for _ in range(500):  # a bound, so that a source which never says "nothing waiting" cannot hold the caller
            samples = self.read()
            if samples is None or not len(samples):
                break
            self._pending.extend(float(sum(s)) / len(s) if hasattr(s, "__len__") else float(s) for s in samples)
        while len(self._pending) >= self.size:
            chunk, self._pending = self._pending[: self.size], self._pending[self.size :]
            self.level_dbfs = energy_dbfs(chunk)
            yield chunk

    def flush(self, now: float) -> None:
        """Drop whatever is waiting. Only for when nothing is moving."""
        if sum(1 for _ in self._chunks()):
            self.stop.discard(now)

    def calibrate(self, seconds: float = 3.0, clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep) -> float:
        """Listen to the quiet room. Raises ValueError when the result would not be a useful safeguard."""
        for _ in self._chunks():
            pass  # what had queued up before now
        chunks: list = []
        end = clock() + seconds
        while clock() < end:
            chunks.extend(self._chunks())
            sleep(0.01)
        return self.stop.calibrate(chunks, clock())

    def pump(self, now: float) -> bool:
        """Returns True when tripped (now or already). Also trips when audio stops arriving."""
        for chunk in self._chunks():
            self.stop.feed(chunk, now)
        return self.stop.check_alive(now)
