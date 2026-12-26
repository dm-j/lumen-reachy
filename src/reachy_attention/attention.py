"""Attention: where the robot looks. Deterministic (a seedable random source, a caller-supplied clock); no model decides this (docs/reachy.md section 6).

Priority: stopped (halt) > transient anchor (Lumen's one-shot `look at`) > primary anchor (a person) > idle object cycle.

The output is a point in the camera frame (normalised 0..1, y down) that the head should bring to the centre of the frame. The camera moves with the head,
so the servo that turns the head needs no calibration: its error is simply (point - frame centre). That servo, and the governor that limits it, are elsewhere.

Which point on a box (the operator's design): a list [center, top_left, top_right], index 0 fixed. Pick floor(r ** exponent * len) for r uniform in [0, 1).
A picked corner moves to the end of the list; a centre pick changes nothing. With three points and exponent 2 the odds are 57.7 / 23.9 / 18.4 percent: it
gravitates to the centre, glances at a corner now and then, and prefers the corner it looked at least recently.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Mapping, Optional, Sequence

Box = tuple[float, float, float, float]  # x0, y0, x1, y1, normalised, y down


@dataclass(frozen=True)
class Detection:
    track_id: int
    label: str
    confidence: float
    box: Box
    name: Optional[str] = None  # an identified person
    name_confidence: float = 0.0
    face_box: Optional[Box] = None


@dataclass(frozen=True)
class Gaze:
    track_id: Optional[int]
    x: float
    y: float
    mode: str  # "transient" | "primary" | "idle"
    steady: bool  # True: no glances (a transient look wants a clean frame)


@dataclass(frozen=True)
class LookResult:
    request_id: int
    track_id: int
    outcome: str  # "acquired" (capture the frame now) | "lost" | "timeout" | "cancelled"
    box: Optional[Box] = None


@dataclass(frozen=True)
class AttentionConfig:
    person_label: str = "person"
    min_confidence: float = 0.4
    exponent: float = 2.0
    inset: float = 0.25  # corners are pulled this fraction inward so a glance lands on the object, not the empty corner of a box
    min_glance_deg: float = 4.0  # a corner is at least this far from the centre, so a small or distant thing still gets a visible glance
    view_deg: tuple[float, float] = (70.0, 43.0)  # what the picture spans across and down, to turn box fractions into degrees
    # How long a pick lasts, whichever point: the constant plus two samples of 0..jitter (operator), so irregular but bunched round the mean,
    # here 0.8 s. Centre picks often come in a row, so the centre gets the longer looks.
    dwell_base_s: float = 0.3
    dwell_jitter_s: float = 0.5
    object_dwell_s: tuple[float, float] = (6.0, 15.0)
    idle_after_s: float = 3.0
    primary_hold_s: float = 2.0
    speaker_hold_s: float = 0.5
    switch_margin: float = 1.0
    lost_grace_s: float = 1.0
    acquire_tolerance: float = 0.08
    acquire_frames: int = 3
    acquire_timeout_s: float = 4.0
    min_request_interval_s: float = 2.0


class PointPicker:
    """The operator's weighted point list. See the module docstring."""

    def __init__(self, rng: random.Random, exponent: float = 2.0, inset: float = 0.25, min_glance_deg: float = 0.0,
                 view_deg: tuple[float, float] = (70.0, 43.0)) -> None:
        if exponent <= 0 or not 0 <= inset < 0.5:
            raise ValueError("exponent must be positive and inset in [0, 0.5)")
        self._rng, self.exponent, self.inset = rng, exponent, inset
        self.min_glance_deg, self.view_deg = min_glance_deg, view_deg
        self.order = ["center", "top_left", "top_right"]

    def pick(self) -> str:
        idx = min(int((self._rng.random() ** self.exponent) * len(self.order)), len(self.order) - 1)
        name = self.order[idx]
        if idx != 0:
            self.order.append(self.order.pop(idx))
        return name

    def point(self, name: str, box: Box) -> tuple[float, float]:
        x0, y0, x1, y1 = box
        w, h = x1 - x0, y1 - y0
        if name == "center":
            return (x0 + w / 2.0, y0 + h / 2.0)
        if name not in ("top_left", "top_right"):
            raise ValueError(name)
        cx, cy = x0 + w / 2.0, y0 + h / 2.0
        dx = (self.inset - 0.5) * w * (1.0 if name == "top_left" else -1.0)
        dy = (self.inset - 0.5) * h
        far = math.hypot(dx * self.view_deg[0], dy * self.view_deg[1])
        if 0.0 < far < self.min_glance_deg:  # too small to see: go further the same way, past the box if need be
            dx, dy = dx * self.min_glance_deg / far, dy * self.min_glance_deg / far
        return (min(max(cx + dx, 0.0), 1.0), min(max(cy + dy, 0.0), 1.0))


@dataclass
class _Focus:
    """The current target and which point on it we are looking at."""

    track_id: int
    since: float
    point: str = "center"
    point_until: float = -math.inf


class AttentionController:
    def __init__(self, rng: random.Random, config: AttentionConfig = AttentionConfig()) -> None:
        self.cfg = config
        self._rng = rng
        self._picker = PointPicker(rng, config.exponent, config.inset, config.min_glance_deg, config.view_deg)
        self._halted = False
        self._latest: dict[int, Detection] = {}
        self._primary: Optional[_Focus] = None
        self._primary_missing_since: Optional[float] = None
        self._last_person_seen = -math.inf
        self._idle: Optional[_Focus] = None
        self._idle_last_track: Optional[int] = None
        self._request: Optional[dict] = None
        self._next_request_id = 1
        self._last_request_at = -math.inf
        self._events: list[LookResult] = []

    # ---- commands -------------------------------------------------------------------------------------------------------------------
    def halt(self) -> None:
        """Stop looking (a stop, or privacy mode). Any look in progress is cancelled. Nothing is produced until `resume`."""
        self._halted = True
        self._cancel_request("cancelled")

    def resume(self) -> None:
        self._halted = False

    def request_look(self, track_id: int, now: float) -> int | str:
        """Lumen's one-shot `look at`. Returns a request id, or the reason it was refused: 'halted', 'busy', 'rate_limited', 'unknown_track'."""
        if self._halted:
            return "halted"
        if self._request is not None:
            return "busy"
        if now - self._last_request_at < self.cfg.min_request_interval_s:
            return "rate_limited"
        if track_id not in self._latest:
            return "unknown_track"
        rid = self._next_request_id
        self._next_request_id += 1
        self._last_request_at = now
        self._request = {"id": rid, "track": track_id, "started": now, "run": 0, "missing_since": None}
        return rid

    def drain_events(self) -> list[LookResult]:
        out, self._events = self._events, []
        return out

    # ---- the tick -------------------------------------------------------------------------------------------------------------------
    def update(self, now: float, detections: Sequence[Detection], speaking_track_id: Optional[int] = None, head_settled: bool = True) -> Optional[Gaze]:
        """One tick. Returns where to look, or None for 'hold where you are'."""
        if self._halted:
            return None
        cfg = self.cfg
        self._latest = {d.track_id: d for d in detections if d.confidence >= cfg.min_confidence}
        persons = {i: d for i, d in self._latest.items() if d.label == cfg.person_label}
        if persons:
            self._last_person_seen = now
        self._update_primary(now, persons, speaking_track_id)

        transient = self._update_transient(now, head_settled)
        if transient is not None:
            return transient

        if self._primary is not None:
            det = persons.get(self._primary.track_id)
            if det is None:
                return None  # briefly out of sight: hold, within the grace period
            box = det.face_box or det.box
            return self._gaze(self._primary, box, now, "primary", cfg)

        if now - self._last_person_seen >= cfg.idle_after_s:
            return self._update_idle(now)
        return None

    # ---- internals ------------------------------------------------------------------------------------------------------------------
    def _score(self, d: Detection, speaking: bool) -> float:
        return (10.0 if speaking else 0.0) + (2.0 * d.name_confidence if d.name else 0.0) + d.confidence

    def _update_primary(self, now: float, persons: Mapping[int, Detection], speaking: Optional[int]) -> None:
        cfg = self.cfg
        cur = self._primary
        if cur is not None and cur.track_id not in persons:
            if self._primary_missing_since is None:
                self._primary_missing_since = now
            if now - self._primary_missing_since >= cfg.lost_grace_s:
                self._primary, cur = None, None
                self._primary_missing_since = None
        elif cur is not None:
            self._primary_missing_since = None
        if not persons:
            return
        best_id = max(persons, key=lambda i: (self._score(persons[i], i == speaking), -i))
        if cur is None:
            self._primary = _Focus(best_id, now)
            return
        if best_id != cur.track_id and cur.track_id in persons:
            margin = self._score(persons[best_id], best_id == speaking) - self._score(persons[cur.track_id], cur.track_id == speaking)
            hold = cfg.speaker_hold_s if best_id == speaking else cfg.primary_hold_s
            if margin > cfg.switch_margin and now - cur.since >= hold:
                self._primary = _Focus(best_id, now)

    def _update_transient(self, now: float, head_settled: bool) -> Optional[Gaze]:
        req = self._request
        if req is None:
            return None
        cfg = self.cfg
        det = self._latest.get(req["track"])
        if det is None:
            if req["missing_since"] is None:
                req["missing_since"] = now
            if now - req["missing_since"] >= cfg.lost_grace_s:
                self._finish("lost", None)
            return None
        req["missing_since"] = None
        if now - req["started"] > cfg.acquire_timeout_s:
            self._finish("timeout", det.box)
            return None
        x0, y0, x1, y1 = det.box
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        centred = abs(cx - 0.5) <= cfg.acquire_tolerance and abs(cy - 0.5) <= cfg.acquire_tolerance
        req["run"] = req["run"] + 1 if (centred and head_settled) else 0
        if req["run"] >= cfg.acquire_frames:
            self._finish("acquired", det.box)  # the caller captures the frame now; the transient is cleared and the primary carries on
            return None
        return Gaze(det.track_id, cx, cy, "transient", True)

    def _finish(self, outcome: str, box: Optional[Box]) -> None:
        req = self._request
        assert req is not None
        self._events.append(LookResult(req["id"], req["track"], outcome, box))
        self._request = None
        if self._primary is not None:
            self._primary.point_until = -math.inf  # take a fresh pick when we go back

    def _cancel_request(self, outcome: str) -> None:
        if self._request is not None:
            self._finish(outcome, None)

    def _gaze(self, focus: _Focus, box: Box, now: float, mode: str, cfg: AttentionConfig) -> Gaze:
        if now >= focus.point_until:
            focus.point = self._picker.pick()
            focus.point_until = now + cfg.dwell_base_s + self._rng.uniform(0.0, cfg.dwell_jitter_s) + self._rng.uniform(0.0, cfg.dwell_jitter_s)
        x, y = self._picker.point(focus.point, box)
        return Gaze(focus.track_id, x, y, mode, False)

    def _update_idle(self, now: float) -> Optional[Gaze]:
        cfg = self.cfg
        objects = {i: d for i, d in self._latest.items() if d.label != cfg.person_label}
        idle = self._idle
        if idle is not None and (idle.track_id not in objects or now >= idle.since):
            idle = None  # `since` doubles as the end of this object's dwell
        if idle is None:
            choices = [i for i in sorted(objects) if i != self._idle_last_track] or sorted(objects)
            if not choices:
                self._idle = None
                return None
            pick = choices[self._rng.randrange(len(choices))]
            self._idle_last_track = pick
            idle = _Focus(pick, now + self._rng.uniform(*cfg.object_dwell_s))
            self._idle = idle
        return self._gaze(idle, objects[idle.track_id].box, now, "idle", cfg)
