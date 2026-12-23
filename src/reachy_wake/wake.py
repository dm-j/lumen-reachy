"""Trigger registry and wake engine. Pure logic: no I/O, no clock of its own, no randomness.

Two ways to wake Lumen:
  * implicit: the judge's wake score for the current situation reaches the energy threshold;
  * explicit: a trigger Lumen set herself ("wake me if a cat enters the view") is met.
Explicit triggers bypass the energy threshold but not the cooldowns or the hourly cap.
Decision records carry numbers and ids only, never content (docs/privacy.md).
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

KINDS = ("detector", "audio", "judge")  # cheapest first: how the predicate is evaluated


class TriggerError(ValueError):
    pass


@dataclass(frozen=True)
class WakeConfig:
    base_threshold: float = 0.55     # right after interaction
    ceiling_threshold: float = 0.90  # after a long quiet time
    tau_s: float = 1800.0            # time constant of the rise
    cooldown_s: float = 120.0        # minimum gap between any two wakes
    max_wakes_per_hour: int = 6
    max_triggers: int = 8
    max_ttl_s: float = 24 * 3600.0
    default_trigger_cooldown_s: float = 300.0
    rearm_after_false_s: float = 5.0  # predicate must stay false this long before it can fire again
    heartbeat_dead_after_s: float = 10.0
    log_size: int = 2000

    def __post_init__(self):
        if not (0.0 <= self.base_threshold <= self.ceiling_threshold <= 1.0):
            raise ValueError("need 0 <= base <= ceiling <= 1")
        for n in ("tau_s", "cooldown_s", "max_ttl_s", "heartbeat_dead_after_s"):
            if not getattr(self, n) > 0:
                raise ValueError(f"{n} must be > 0")
        if self.max_wakes_per_hour < 1 or self.max_triggers < 1 or self.log_size < 1:
            raise ValueError("caps must be >= 1")


class EnergyThreshold:
    """Wake threshold: at `base` right after an interaction, rising toward `ceiling` the longer
    nothing happens (1 - exp(-t/tau)). An interaction resets it to base."""

    def __init__(self, cfg: WakeConfig, now: float):
        self._cfg, self._last = cfg, now

    def interaction(self, now: float) -> None:
        self._last = max(self._last, now)

    def value(self, now: float) -> float:
        c = self._cfg
        quiet = max(0.0, now - self._last)
        return c.base_threshold + (c.ceiling_threshold - c.base_threshold) * (1.0 - math.exp(-quiet / c.tau_s))


@dataclass
class Trigger:
    id: str
    kind: str
    spec: str                      # compact predicate description; what the evaluator is asked
    expires_at: float
    cooldown_s: float
    created_at: float
    armed: bool = True
    false_since: float | None = None
    last_fired: float | None = None
    fire_count: int = 0
    last_evaluated: float | None = None


class TriggerRegistry:
    def __init__(self, cfg: WakeConfig):
        self._cfg = cfg
        self._t: dict[str, Trigger] = {}
        self._seq = 0

    def add(self, now: float, kind: str, spec: str, ttl_s: float, cooldown_s: float | None = None) -> str:
        if kind not in KINDS:
            raise TriggerError(f"kind must be one of {KINDS}")
        if not isinstance(spec, str) or not spec.strip():
            raise TriggerError("spec must be non-empty text")
        if not (isinstance(ttl_s, (int, float)) and math.isfinite(ttl_s) and 0 < ttl_s <= self._cfg.max_ttl_s):
            raise TriggerError(f"ttl_s must be in (0, {self._cfg.max_ttl_s}]")
        cd = self._cfg.default_trigger_cooldown_s if cooldown_s is None else cooldown_s
        if not (isinstance(cd, (int, float)) and math.isfinite(cd) and cd >= 0):
            raise TriggerError("cooldown_s must be >= 0")
        self.expire(now)
        if len(self._t) >= self._cfg.max_triggers:
            raise TriggerError("too many active triggers")
        self._seq += 1
        tid = f"t{self._seq}"
        self._t[tid] = Trigger(tid, kind, spec.strip(), now + ttl_s, float(cd), now)
        return tid

    def remove(self, tid: str) -> bool:
        return self._t.pop(tid, None) is not None

    def expire(self, now: float) -> list[str]:
        gone = [i for i, t in self._t.items() if now >= t.expires_at]
        for i in gone:
            del self._t[i]
        return gone

    def active(self, now: float) -> list[Trigger]:
        self.expire(now)
        return list(self._t.values())

    def get(self, tid: str) -> Trigger | None:
        return self._t.get(tid)


@dataclass(frozen=True)
class Decision:
    t: float
    wake: bool
    reason: str                    # 'judge', 'trigger', or why not: below_threshold, cooldown, hourly_cap, no_input
    score: float | None
    threshold: float
    trigger_id: str | None = None


class WakeEngine:
    def __init__(self, cfg: WakeConfig | None = None, now: float = 0.0):
        self.cfg = cfg or WakeConfig()
        self.energy = EnergyThreshold(self.cfg, now)
        self.triggers = TriggerRegistry(self.cfg)
        self._wakes: deque[float] = deque()
        self._last_wake: float | None = None
        self._beats: dict[str, float] = {}
        self._beat_started: dict[str, float] = {}
        self.log: deque[Decision] = deque(maxlen=self.cfg.log_size)

    # -- inputs -----------------------------------------------------------------------------
    def heartbeat(self, source: str, now: float) -> None:
        self._beat_started.setdefault(source, now)
        self._beats[source] = now

    def interaction(self, now: float) -> None:
        """Lumen was spoken to, or spoke. Lowers the threshold back to base."""
        self.energy.interaction(now)

    # -- the decision -----------------------------------------------------------------------
    def evaluate(self, now: float, judge_score: float | None, trigger_hits: dict[str, bool] | None = None) -> Decision:
        """One tick. `judge_score` in [0,1] or None if the judge did not run; `trigger_hits` maps
        trigger id -> whether its predicate is true now (absent = not evaluated this tick)."""
        if judge_score is not None and not (isinstance(judge_score, (int, float)) and 0.0 <= judge_score <= 1.0):
            judge_score = None  # NaN or out of range is no evidence, never a wake
        self.triggers.expire(now)
        thr = self.energy.value(now)
        fired = self._update_triggers(now, trigger_hits or {})

        gate = self._gate(now)
        if fired is not None and gate is None:
            return self._wake(now, "trigger", judge_score, thr, fired)
        if fired is not None:
            # met but blocked: the edge is consumed on purpose (no wake storm when the gate opens)
            return self._record(Decision(now, False, gate, judge_score, thr, fired))
        if judge_score is None:
            return self._record(Decision(now, False, "no_input", None, thr))
        if judge_score < thr:
            return self._record(Decision(now, False, "below_threshold", judge_score, thr))
        if gate is not None:
            return self._record(Decision(now, False, gate, judge_score, thr))
        return self._wake(now, "judge", judge_score, thr, None)

    def _update_triggers(self, now: float, hits: dict[str, bool]) -> str | None:
        fired = None
        for t in self.triggers.active(now):
            if t.id not in hits:
                continue
            t.last_evaluated = now
            if not hits[t.id]:
                if t.false_since is None:
                    t.false_since = now
                if not t.armed and now - t.false_since >= self.cfg.rearm_after_false_s:
                    t.armed = True
                continue
            t.false_since = None
            if not t.armed:
                continue
            if t.last_fired is not None and now - t.last_fired < t.cooldown_s:
                continue
            t.armed = False
            t.last_fired = now
            t.fire_count += 1
            if fired is None:
                fired = t.id
        return fired

    def _gate(self, now: float) -> str | None:
        while self._wakes and now - self._wakes[0] >= 3600.0:
            self._wakes.popleft()
        if self._last_wake is not None and now - self._last_wake < self.cfg.cooldown_s:
            return "cooldown"
        if len(self._wakes) >= self.cfg.max_wakes_per_hour:
            return "hourly_cap"
        return None

    def _wake(self, now, reason, score, thr, tid) -> Decision:
        self._wakes.append(now)
        self._last_wake = now
        self.energy.interaction(now)  # being woken is an interaction
        return self._record(Decision(now, True, reason, score, thr, tid))

    def _record(self, d: Decision) -> Decision:
        self.log.append(d)
        return d

    # -- visibility -------------------------------------------------------------------------
    def status(self, now: float) -> dict:
        """What `list_triggers` and the health check show. A silent source is reported dead."""
        dead = sorted(s for s, t in self._beats.items() if now - t > self.cfg.heartbeat_dead_after_s)
        return {
            "threshold": round(self.energy.value(now), 4),
            "wakes_last_hour": sum(1 for w in self._wakes if now - w < 3600.0),
            "sources": {s: {"age_s": round(now - t, 2), "dead": s in dead} for s, t in self._beats.items()},
            "watch_ok": bool(self._beats) and not dead,
            "triggers": [
                {"id": t.id, "kind": t.kind, "armed": t.armed, "fires": t.fire_count,
                 "expires_in_s": round(t.expires_at - now, 1),
                 "stale": t.last_evaluated is None or now - t.last_evaluated > self.cfg.heartbeat_dead_after_s}
                for t in self.triggers.active(now)
            ],
        }
