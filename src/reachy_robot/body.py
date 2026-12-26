"""The body on the real robot: the same search and look-here as the simulator, plus what only hardware has: ears that can stop it,
motors that may be off or faulty, and a camera that answers late."""
from __future__ import annotations

from reachy_bridge.body import RobotBody


class HardwareBody(RobotBody):
    def __init__(self, governor, table, camera, eyes, ears, say=lambda text: None, fps: float = 8.0) -> None:
        super().__init__(governor, table, camera, eyes, say, fps)
        self.eyes, self.ears = eyes, ears

    def find(self, id_: str, what: str, find_all: bool) -> None:
        self.eyes.want(what)
        super().find(id_, what, find_all)

    def step(self, now: float) -> dict[str, float]:
        positions = super().step(now)
        if not (self._task and self._task[0] == "find"):
            self.eyes.want(None)  # names need a kept picture: only while searching for someone
        return positions

    def _is_person(self, what: str) -> bool:
        return self.eyes.knows(what) or super()._is_person(what)

    def reset(self) -> bool:
        if not super().reset():
            return False
        self.ears.stop.reset()
        return True

    def status(self) -> dict:
        s = super().status()
        s["noise_stop"] = "absent" if getattr(self.ears, "deaf", False) else ("uncalibrated" if self.ears.stop.threshold_dbfs is None else "ok")
        return s

    def caps(self) -> dict:
        return {**super().caps(), "intents": ["find", "point", "expression", "stop", "labels", "picture"]}  # no speaker yet
