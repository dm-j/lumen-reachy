"""Protocol core of the bridge (docs/bridge-protocol.md v1). Pure: no sockets, no clock, no motors.

`Bridge.on_message(raw, now)` takes one frame from the host and returns the frames to send back. `Bridge.tick(now)` handles silence.
A `Body` does the actual work (attention, governor, speech); the bridge only validates, deduplicates, orders authority, and refuses.
"""
from __future__ import annotations

import json
import math
from collections import OrderedDict, deque
from dataclasses import dataclass
from typing import Any, Protocol

VERSION = 1
MAX_FRAME_BYTES = 64 * 1024
MAX_ID = 32
MAX_SAY = 1000
MAX_FRAME_PX = 1024

MOTION = {"look", "expression", "attend", "find", "point", "rest"}
MAX_WHAT = 64
NEEDS_ID = {"attend", "say", "look", "find", "point", "expression", "get_frame", "watch", "stop", "reset", "get_status", "set_mute", "labels", "picture"}
KNOWN = NEEDS_ID | {"hello", "ping", "pong"}


class Body(Protocol):
    ready: bool
    why: str

    def look(self, track_id: int, capture: bool) -> int | str: ...      # an id, or 'halted'/'busy'/'rate_limited'/'unknown_track'
    def find(self, id_: str, what: str, find_all: bool) -> None: ...          # 'find_done' follows from poll()
    def point(self, id_: str, what: str | None, az: float | None, el: float | None) -> None: ...   # 'point_done' follows from poll()
    def labels(self, id_: str, add: list, remove: list) -> None: ...   # 'labels_done' follows from poll()
    def picture(self, id_: str, what: str | None, az: float | None = None, el: float | None = None) -> None: ...   # 'picture' follows from poll()
    def poll(self) -> list[dict]: ...             # results of finds and points that have finished
    def expression(self, name: str) -> bool: ...
    def attend(self, mode: str) -> None: ...
    def say(self, text: str, voice: str | None, interrupt: bool) -> bool: ...
    def get_frame(self, kind: str, track_id: int | None, max_px: int) -> bool: ...
    def set_mute(self, mic: bool | None, speaker: bool | None) -> None: ...
    def halt(self) -> None: ...                   # controlled stop, latched
    def hold(self) -> None: ...                   # controlled stop, not latched
    def release_hold(self) -> None: ...
    def reset(self) -> bool: ...                  # False if not at rest or a fault persists
    def status(self) -> dict[str, Any]: ...
    def caps(self) -> dict[str, Any]: ...


@dataclass(frozen=True)
class BridgeConfig:
    hb_timeout_s: float = 3.0
    silence_stop_s: float = 30.0
    bad_frames_to_close: int = 5
    bad_frame_window_s: float = 10.0
    dedupe_size: int = 256
    robot_name: str = "reachy"
    bridge_version: str = "0"
    profile: str = "padded"
    limits_sha256: str = ""

    def __post_init__(self):
        if not (0 < self.hb_timeout_s < self.silence_stop_s):
            raise ValueError("need 0 < hb_timeout_s < silence_stop_s")


def _err(code: str, id_: str | None = None, detail: str = "") -> dict:
    d = {"t": "error", "code": code}
    if id_ is not None:
        d["id"] = id_
    if detail:
        d["detail"] = detail[:120]
    return d


class Bridge:
    def __init__(self, body: Body, cfg: BridgeConfig | None = None, now: float = 0.0):
        self.body = body
        self.cfg = cfg or BridgeConfig()
        self.greeted = False
        self.latched = False
        self.held = False
        self.should_close = False
        self._last_host = now
        self._silence_latched = False
        self._seen: OrderedDict[str, list[dict]] = OrderedDict()
        self._bad: deque[float] = deque()

    # ------------------------------------------------------------------------------------------------
    def on_message(self, raw: str | bytes | dict, now: float) -> list[dict]:
        msg = self._parse(raw, now)
        if isinstance(msg, list):
            return msg
        t = msg["t"]
        self._last_host = now
        if t == "hello":
            return self._hello(msg)
        if t == "ping":
            return [{"t": "pong", "n": msg.get("n")}]
        if t == "pong":
            return []
        if not self.greeted:
            return [_err("no_hello", msg.get("id"))]
        id_ = msg.get("id")
        if id_ in self._seen:                       # a repeat does nothing twice
            self._seen.move_to_end(id_)
            return [dict(r) for r in self._seen[id_]]
        out = self._dispatch(t, msg, now)
        self._seen[id_] = [dict(r) for r in out]
        while len(self._seen) > self.cfg.dedupe_size:
            self._seen.popitem(last=False)
        return out

    def tick(self, now: float) -> list[dict]:
        """Silence handling. Hold after hb_timeout_s, latch after silence_stop_s; each reported once."""
        if not self.greeted:
            return []
        done = self.body.poll()
        quiet = now - self._last_host
        out: list[dict] = list(done)
        if quiet > self.cfg.hb_timeout_s and not self.held and not self.latched:
            self.held = True
            self.body.hold()
            out.append({"t": "stopped", "reason": "silence", "latched": False})
        if quiet > self.cfg.silence_stop_s and not self.latched:
            self.latched = True
            self.body.halt()
            out.append({"t": "stopped", "reason": "silence", "latched": True})
        return out

    def note_stopped(self, reason: str) -> list[dict]:
        """The robot stopped itself (noise, hardware error, power). Latches; the host is told."""
        self.latched = True
        return [{"t": "stopped", "reason": reason, "latched": True}]

    # ------------------------------------------------------------------------------------------------
    def _parse(self, raw, now: float):
        if isinstance(raw, (bytes, bytearray)):
            return self._bad_frame(now, "bad_request", "binary frame on the control channel")
        if isinstance(raw, str):
            if len(raw.encode("utf-8", "replace")) > MAX_FRAME_BYTES:
                self.should_close = True
                return [_err("too_big")]
            try:
                raw = json.loads(raw)
            except ValueError:
                return self._bad_frame(now, "bad_request", "not json")
        if not isinstance(raw, dict) or not isinstance(raw.get("t"), str):
            return self._bad_frame(now, "bad_request", "no type")
        t = raw["t"]
        if t not in KNOWN:
            return [_err("unknown_type", raw.get("id") if isinstance(raw.get("id"), str) else None)]
        if t in NEEDS_ID:
            i = raw.get("id")
            if not isinstance(i, str) or not (0 < len(i) <= MAX_ID):
                return self._bad_frame(now, "bad_request", "id must be a string of 1-32 characters")
        return raw

    def _bad_frame(self, now: float, code: str, detail: str) -> list[dict]:
        self._bad.append(now)
        while self._bad and now - self._bad[0] > self.cfg.bad_frame_window_s:
            self._bad.popleft()
        if len(self._bad) >= self.cfg.bad_frames_to_close:
            self.should_close = True
        return [_err(code, None, detail)]

    def _hello(self, m: dict) -> list[dict]:
        if m.get("v") != VERSION:
            self.should_close = True
            return [{"t": "error", "code": "version", "max": VERSION}]
        self.greeted = True
        st = self.body.status()
        w = {"t": "welcome", "v": VERSION, "robot": self.cfg.robot_name, "caps": self.body.caps(),
             "limits_sha256": self.cfg.limits_sha256, "profile": self.cfg.profile, "bridge": self.cfg.bridge_version,
             "ready": bool(self.body.ready)}
        if not self.body.ready:
            w["why"] = self.body.why
        w["latched"] = self.latched
        w.update({k: v for k, v in st.items() if k == "clock"})
        return [w]

    # ------------------------------------------------------------------------------------------------
    def _dispatch(self, t: str, m: dict, now: float) -> list[dict]:
        id_ = m["id"]
        b = self.body
        if t == "stop":
            self.latched = True
            self.held = False
            b.halt()
            return [{"t": "stopped", "reason": "host_stop", "latched": True, "id": id_}]
        if t == "get_status":
            return [{"t": "status", "id": id_, "ready": bool(b.ready), "latched": self.latched, "held": self.held, **b.status()}]
        if t == "reset":
            if not b.ready:
                return [_err("not_ready", id_)]
            if not b.reset():
                return [_err("not_at_rest", id_)]
            self.latched = False
            self.held = False
            self._silence_latched = False
            return [{"t": "status", "id": id_, "ready": True, "latched": False, "held": False, **b.status()}]
        if t == "set_mute":
            mic, spk = m.get("mic"), m.get("speaker")
            if not all(x is None or isinstance(x, bool) for x in (mic, spk)):
                return [_err("bad_request", id_, "mic and speaker are booleans")]
            b.set_mute(mic, spk)
            return [{"t": "status", "id": id_, **b.status()}]
        if t == "labels":
            words = [m.get("add", []), m.get("remove", [])]
            if not all(isinstance(w, list) and len(w) <= 10 and all(isinstance(x, str) and 0 < len(x) <= MAX_WHAT for x in w) for w in words):
                return [_err("bad_request", id_, "add and remove are lists of at most 10 words")]
            b.labels(id_, *words)
            return []
        if t == "picture":
            what, az, el = m.get("what"), m.get("az"), m.get("el", 0)
            number = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
            if what is not None and not (isinstance(what, str) and 0 < len(what.strip()) <= MAX_WHAT):
                return [_err("bad_request", id_, "what is 1-64 characters")]
            if az is not None and not (what is None and number(az) and number(el) and abs(az) <= 180 and abs(el) <= 90):
                return [_err("bad_request", id_, "give what, or az (-180..180) and el (-90..90), not both")]
            if (what is not None or az is not None) and self.held and not self.latched:
                self.held = False  # it will turn: the same as any other fresh movement
                b.release_hold()
            if az is None:
                b.picture(id_, what.strip() if what else None)
            else:
                b.picture(id_, None, float(az), float(el))
            return []
        if t == "watch":
            return [{"t": "status", "id": id_, **b.status()}]
        if t in MOTION and self.latched:
            return [_err("latched", id_)]
        if t in MOTION and not b.ready:
            return [_err("not_ready", id_, b.why)]
        if t in MOTION and self.held:
            self.held = False                      # a fresh intent resumes a silence hold
            b.release_hold()
        if t == "look":
            tid = m.get("track_id")
            if not isinstance(tid, int) or isinstance(tid, bool):
                return [_err("bad_request", id_, "track_id must be an integer")]
            r = b.look(tid, m.get("capture", True) is not False)
            if isinstance(r, str):
                return [{"t": "look_done", "id": id_, "result": r, "frame": None}]
            return []                              # accepted; look_done follows from the body when the head has settled
        if t == "rest":
            b.rest(id_)
            return []
        if t == "find":
            what = m.get("what")
            if not isinstance(what, str) or not what.strip() or len(what) > MAX_WHAT:
                return [_err("bad_request", id_, "what is 1-64 characters")]
            b.find(id_, what.strip(), m.get("all") is True)
            return []
        if t == "point":
            what, az, el = m.get("what"), m.get("az"), m.get("el", 0)
            number = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
            if isinstance(what, str) and 0 < len(what.strip()) <= MAX_WHAT and az is None:
                b.point(id_, what.strip(), None, None)
            elif what is None and number(az) and number(el) and abs(az) <= 180 and abs(el) <= 90:
                b.point(id_, None, float(az), float(el))
            else:
                return [_err("bad_request", id_, "give what (1-64 characters), or az (-180..180) and el (-90..90) in degrees")]
            return []
        if t == "expression":
            name = m.get("name")
            if not isinstance(name, str) or name not in b.caps().get("expressions", []):
                return [_err("bad_request", id_, "unknown expression")]
            b.expression(name)
            return []
        if t == "attend":
            mode = m.get("mode")
            if mode not in ("auto", "hold"):
                return [_err("bad_request", id_, "mode is auto or hold")]
            b.attend(mode)
            return []
        if t == "say":
            text = m.get("text")
            if not isinstance(text, str) or not text.strip() or len(text) > MAX_SAY:
                return [_err("bad_request", id_, "text is 1-1000 characters")]
            ok = b.say(text, m.get("voice") if isinstance(m.get("voice"), str) else None, m.get("interrupt") is True)
            return [] if ok else [{"t": "speech_done", "id": id_, "result": "refused"}]
        if t == "get_frame":
            kind = m.get("kind")
            px = m.get("max_px", MAX_FRAME_PX)
            if kind not in ("scene", "crop") or not isinstance(px, int) or isinstance(px, bool) or px <= 0:
                return [_err("bad_request", id_, "kind is scene or crop; max_px a positive integer")]
            tid = m.get("track_id")
            if kind == "crop" and not (isinstance(tid, int) and not isinstance(tid, bool)):
                return [_err("bad_request", id_, "crop needs track_id")]
            if not b.get_frame(kind, tid, min(px, MAX_FRAME_PX)):
                return [_err("no_frame", id_)]
            return []
        return [_err("unknown_type", id_)]
