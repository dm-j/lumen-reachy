"""Motion governor: the one thing allowed to decide where the robot's motors go next.

Design rules (docs/reachy.md section 2): the robot owns its limits; commands are targets, never setpoints; velocity, acceleration and jerk are
state, so a reversal decelerates through zero instead of whipping; limits apply to the final composite; limits can only be tightened from outside;
stale or invalid input results in a controlled stop, never a jump.

Pure Python, no dependencies, no clock of its own (the caller passes `now`), no hardware access. That is deliberate: it is tested with adversarial
input before it ever touches a motor, and it can run on the robot's Pi.

There are NO default limits. Real numbers come from the robot's hardware configuration and measurement, set by the operator; a made-up default
would be a false assurance.
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from typing import Callable, Mapping, Optional

# Fraction of the velocity and braking budget the controller plans to use. The rest absorbs discretisation error, so the hard limits hold.
_V_PLAN = 0.98
_DECEL_PLAN = 0.5
_MAX_CATCHUP_STEPS = 5
_MARGIN_FACTOR = 1.25


@dataclass(frozen=True)
class AxisLimits:
    """Hard limits for one axis, in one consistent unit (radians, metres, ...). Immutable."""

    lo: float
    hi: float
    vmax: float
    amax: float
    jmax: float

    def __post_init__(self) -> None:
        for name in ("lo", "hi", "vmax", "amax", "jmax"):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"AxisLimits.{name} must be finite")
        if not self.lo < self.hi:
            raise ValueError("AxisLimits needs lo < hi")
        if self.vmax <= 0 or self.amax <= 0 or self.jmax <= 0:
            raise ValueError("AxisLimits vmax, amax and jmax must be positive")

    def within(self, outer: "AxisLimits") -> bool:
        """True when these limits are no looser than `outer` on every field."""
        return (
            self.lo >= outer.lo
            and self.hi <= outer.hi
            and self.vmax <= outer.vmax
            and self.amax <= outer.amax
            and self.jmax <= outer.jmax
        )


def _clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


def _advance(pos: float, vel: float, acc: float, target: float, lim: AxisLimits, dt: float) -> tuple[float, float, float]:
    """One control tick for one axis: returns (pos, vel, acc). The same law drives the real axis and the braking-margin simulation."""
    err = target - pos
    sign = 1.0 if err >= 0 else -1.0
    mag = abs(err)
    vplan = _V_PLAN * lim.vmax
    # Desired velocity: linear near the target (no chatter), a braking curve further out, never above the plan speed.
    v_des = sign * min(vplan, (lim.amax / lim.vmax) * mag, math.sqrt(2.0 * _DECEL_PLAN * lim.amax * mag))
    # Acceleration wanted, bounded so that ramping acceleration back to zero under the jerk limit cannot push velocity past the cap.
    a_hi = min(lim.amax, math.sqrt(2.0 * lim.jmax * max(vplan - vel, 0.0)))
    a_lo = -min(lim.amax, math.sqrt(2.0 * lim.jmax * max(vplan + vel, 0.0)))
    a_des = _clamp((lim.jmax / lim.amax) * (v_des - vel), a_lo, a_hi)
    # Jerk limit.
    step = lim.jmax * dt
    acc = acc + _clamp(a_des - acc, -step, step)
    vel = vel + acc * dt
    pos = pos + vel * dt
    return pos, vel, acc


def _stopping_margin(lim: AxisLimits, dt: float) -> float:
    """How far past a target the axis can travel when the target changes at the worst moment. Found by simulation, with headroom."""
    worst = 0.0
    vplan = _V_PLAN * lim.vmax
    for k in range(-4, 5):
        acc0 = lim.amax * k / 4.0
        # Fastest velocity the controller allows with this acceleration still ramping, heading in the positive direction.
        v0 = vplan - (acc0 * acc0) / (2.0 * lim.jmax) if acc0 > 0 else vplan
        pos, vel, acc = 0.0, v0, acc0
        peak = 0.0
        for _ in range(int(60.0 / dt)):
            pos, vel, acc = _advance(pos, vel, acc, 0.0, lim, dt)
            peak = max(peak, pos)
            if abs(vel) < 1e-9 and abs(acc) < 1e-9 and abs(pos) < 1e-9:
                break
        worst = max(worst, peak)
    return _MARGIN_FACTOR * worst + 1e-9


class _Axis:
    def __init__(self, limits: AxisLimits, dt: float, pos: float) -> None:
        self.dt = dt
        self.vel = 0.0
        self.acc = 0.0
        self.guard_events = 0
        self.braking = False
        self._set_limits(limits)
        if not (limits.lo <= pos <= limits.hi):
            raise ValueError("initial position is outside the axis limits")
        self.pos = pos
        self.target = pos

    def _set_limits(self, limits: AxisLimits) -> None:
        margin = _stopping_margin(limits, self.dt)
        if 2.0 * margin >= (limits.hi - limits.lo):
            raise ValueError("limits leave no usable range: the stopping distance at the speed limit is too large for the range")
        self.limits = limits
        self.margin = margin

    def inner(self) -> tuple[float, float]:
        return self.limits.lo + self.margin, self.limits.hi - self.margin

    def _brake(self) -> None:
        """One tick of slowing down under the acceleration and jerk limits; never turns round. At rest, the target becomes where it is."""
        lim, step = self.limits, self.limits.jmax * self.dt
        if abs(self.vel) <= 4.0 * step * self.dt and abs(self.acc) <= step:  # within one jerk step of rest
            self.vel = self.acc = 0.0
            self.braking = False
        else:
            wanted = -math.copysign(min(lim.amax, math.sqrt(lim.jmax * abs(self.vel))), self.vel) if self.vel else 0.0
            self.acc += _clamp(wanted - self.acc, -step, step)
            self.vel += self.acc * self.dt
            self.pos += self.vel * self.dt
        self.target = self.pos

    def step(self) -> None:
        if self.braking:
            self._brake()
        else:
            self.pos, self.vel, self.acc = _advance(self.pos, self.vel, self.acc, self.target, self.limits, self.dt)
        # Final guard. The design keeps these from ever engaging; if one does, it is counted and the tests fail.
        lim = self.limits
        if self.pos < lim.lo or self.pos > lim.hi:
            self.guard_events += 1
            self.pos = _clamp(self.pos, lim.lo, lim.hi)
            self.vel = 0.0
            self.acc = 0.0
        elif abs(self.vel) > lim.vmax * (1.0 + 1e-9):
            self.guard_events += 1
            self.vel = _clamp(self.vel, -lim.vmax, lim.vmax)


_HEAD = ("head_yaw", "head_pitch", "head_roll")
_SETTLE_M = 0.00025  # the braking simulation calls it rest while the last fraction of a degree is still to go


class Governor:
    """Owns every axis. Callers set targets; `step(now)` moves the output toward them under all limits and returns the pose to send to the motors."""

    def __init__(
        self,
        limits: Mapping[str, AxisLimits],
        dt: float,
        stale_after_s: float,
        initial: Mapping[str, float],
        now: float,
        workspace_ok: Optional[Callable[[Mapping[str, float]], bool]] = None,
        clearance: Optional["Clearance"] = None,
        margin_m: float = 0.003,
    ) -> None:
        if not limits:
            raise ValueError("no axes: limits are required (there are no defaults)")
        if not (math.isfinite(dt) and dt > 0):
            raise ValueError("dt must be positive")
        if not (math.isfinite(stale_after_s) and stale_after_s > 0):
            raise ValueError("stale_after_s must be positive")
        if set(initial) != set(limits):
            raise ValueError("initial must give the present position of every axis (read it from the robot; do not assume)")
        self.dt = dt
        self.stale_after_s = stale_after_s
        self._workspace_ok = workspace_ok
        self._axes = {name: _Axis(lim, dt, float(initial[name])) for name, lim in limits.items()}
        if workspace_ok is not None and not workspace_ok(self.positions):
            raise ValueError("the initial pose is outside the declared workspace")
        self._clock = float(now)
        self._last_target = float(now)
        self._held = True  # until a first valid target arrives the robot holds
        self.rejected = 0
        # Self-collision. Invariant: from every state the governor lets the axes reach, braking to `_brake_to` stays clear.
        self._clearance = clearance
        self._margin = float(margin_m)
        if clearance is not None and not all(n in self._axes for n in _HEAD):
            raise ValueError("a clearance table needs the head axes")
        self._brake_to = {n: a.pos for n, a in self._axes.items()}
        self._head_braking = True  # the head targets are a braking path already checked (at rest counts)
        self.blocked = 0  # ticks on which a step was refused to stay clear of the body
        # Started closer than the margin (a resting posture): never go closer than that, until the margin has been regained.
        self._floor = self._margin
        if clearance is not None:
            start = clearance(*(self._axes[n].pos for n in _HEAD))
            if start < self._margin:
                self._floor = start - 0.0005
        self._trip_lock = threading.Lock()
        self._trip_reason: Optional[str] = None
        self._trip_applied = False

    # ---- reading state -------------------------------------------------------------------------------------------------------------
    @property
    def positions(self) -> dict[str, float]:
        return {n: a.pos for n, a in self._axes.items()}

    @property
    def velocities(self) -> dict[str, float]:
        return {n: a.vel for n, a in self._axes.items()}

    @property
    def accelerations(self) -> dict[str, float]:
        return {n: a.acc for n, a in self._axes.items()}

    @property
    def guard_events(self) -> int:
        return sum(a.guard_events for a in self._axes.values())

    def usable(self, name: str) -> tuple[float, float]:
        """The targets an axis can actually be given: its limits less the room it needs to stop."""
        return self._axes[name].inner()

    def speed_limit(self, name: str) -> float:
        return self._axes[name].limits.vmax

    # ---- commands ------------------------------------------------------------------------------------------------------------------
    def set_targets(self, targets: Mapping[str, float], now: float) -> bool:
        """Offer new targets for some or all axes. The whole update is refused (returns False, nothing changes) for an unknown axis or a
        non-finite number. A finite target outside the limits is not an error: it is clamped inside the limits."""
        if not targets:
            return False
        if self.tripped:
            self.rejected += 1
            return False
        for name, value in targets.items():
            if name not in self._axes or not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
                self.rejected += 1
                return False
        wanted = {name: _clamp(float(v), *self._axes[name].inner()) for name, v in targets.items()}
        if self._workspace_ok is not None:
            wanted = self._into_workspace(wanted)
            if wanted is None:
                self.rejected += 1
                return False
        for name, v in wanted.items():
            self._axes[name].target = v
            self._axes[name].braking = False
        if any(n in wanted for n in _HEAD):
            self._head_braking = False
        self._last_target = float(now)
        self._held = False
        return True

    def hold(self) -> None:
        """Controlled stop: every axis aims at where it is. It decelerates under the limits; it does not stop instantly."""
        for name, a in self._axes.items():
            if self._clearance is not None and self._head_braking and name in _HEAD:
                continue  # already braking along a path that was checked; re-aiming now would leave it
            if name == "body_yaw":
                a.braking = True  # slow to rest wherever that is: aiming at a point would carry it past and swing it back
            else:
                a.target = _clamp(a.pos, *a.inner())  # the head's path is what the clearance check verified
        self._head_braking = True
        self._held = True

    @property
    def tripped(self) -> bool:
        with self._trip_lock:
            return self._trip_reason is not None

    @property
    def trip_reason(self) -> Optional[str]:
        with self._trip_lock:
            return self._trip_reason

    def trip(self, reason: str) -> None:
        """Latching stop. Safe to call from any thread (an audio thread, a watchdog). The next `step` turns it into a controlled stop (a deceleration under
        the limits, not a wall and not a torque cut). Targets are refused until `reset_trip`. Calling it again keeps the first reason."""
        with self._trip_lock:
            if self._trip_reason is None:
                self._trip_reason = str(reason) or "tripped"

    def reset_trip(self) -> None:
        """Clear the latch. Only allowed once every axis is at rest, and the robot stays held until a new target arrives: a reset never resumes anything."""
        for a in self._axes.values():
            if abs(a.vel) > 1e-3 * a.limits.vmax or abs(a.acc) > 1e-3 * a.limits.amax:
                raise ValueError("cannot reset while an axis is still moving; let the stop finish")
        with self._trip_lock:
            self._trip_reason = None
            self._trip_applied = False
        self._held = True
        for a in self._axes.values():
            a.target = _clamp(a.pos, *a.inner())

    def tighten(self, name: str, new: AxisLimits) -> None:
        """Narrow an axis's limits. Widening is refused: nothing outside can loosen what the robot protects."""
        axis = self._axes[name]
        if self._clearance is not None and any(a.vel or a.acc for a in self._axes.values() if abs(a.vel) > 1e-3 or abs(a.acc) > 1e-2):
            raise ValueError("new limits change the braking path: hold() and let it settle first")
        if not new.within(axis.limits):
            raise ValueError("limits may only be tightened")
        lo_in = new.lo + _stopping_margin(new, axis.dt)
        hi_in = new.hi - _stopping_margin(new, axis.dt)
        if not (lo_in <= axis.pos <= hi_in) or abs(axis.vel) > _V_PLAN * new.vmax or abs(axis.acc) > new.amax:
            # The axis must already satisfy the new limits, with room to stop. Otherwise the final guard would have to clamp it (a jump).
            raise ValueError("the axis is outside or moving too fast for the new limits: hold() and let it settle first")
        axis._set_limits(new)
        axis.target = _clamp(axis.target, *axis.inner())

    # ---- the control tick ----------------------------------------------------------------------------------------------------------
    def step(self, now: float) -> dict[str, float]:
        """Advance to `now` in fixed `dt` ticks and return the pose to command. If the caller stalled for more than a few ticks the robot is
        brought to a controlled stop and the clock is resynchronised; the output stays continuous either way."""
        if not math.isfinite(now) or now < self._clock:
            self.hold()
            self._clock = max(self._clock, now) if math.isfinite(now) else self._clock
            n = 1
        else:
            n = int((now - self._clock) / self.dt + 1e-9)
            if n > _MAX_CATCHUP_STEPS:
                self.hold()
                self._clock = now
                n = 1
            else:
                self._clock += n * self.dt
        with self._trip_lock:
            pending_trip = self._trip_reason is not None and not self._trip_applied
            if pending_trip:
                self._trip_applied = True
        if pending_trip:
            self.hold()
        if not self._held and (now - self._last_target) > self.stale_after_s:
            self.hold()
        for _ in range(max(n, 0) if n else 0):
            self._tick()
            if self._workspace_ok is not None and not self._workspace_ok(self.positions):
                # The axes are individually fine but together leave the workspace: stop where we are, do not jump back.
                self.hold()
        return self.positions

    # ---- internals -----------------------------------------------------------------------------------------------------------------
    def _tick(self) -> None:
        if self._clearance is None or self._head_braking:
            for a in self._axes.values():
                a.step()
            return
        before = {n: (a.pos, a.vel, a.acc) for n, a in self._axes.items()}
        if self._floor < self._margin and self._clearance(*(before[n][0] for n in _HEAD)) >= self._margin:
            self._floor = self._margin
        for a in self._axes.values():
            a.step()
        if self._can_stop(self._floor):
            self._brake_to = {n: _clamp(a.pos, *a.inner()) for n, a in self._axes.items()}
            return
        self.blocked += 1
        self._head_braking = True
        for n in _HEAD:  # only the head can hit the body; the other axes carry on
            a = self._axes[n]
            a.pos, a.vel, a.acc = before[n]
            a.target = self._brake_to[n]  # the path checked when the last step was accepted
            a.step()

    def _can_stop(self, floor: float) -> bool:
        """Would braking from here stay at least `floor` from the body all the way to rest?"""
        assert self._clearance is not None
        floor += _SETTLE_M
        axes = [self._axes[n] for n in _HEAD]
        state = [(a.pos, a.vel, a.acc) for a in axes]
        targets = [_clamp(a.pos, *a.inner()) for a in axes]
        budget = 0.0  # radians that may still be turned before the distance has to be looked up again
        for _ in range(int(5.0 / self.dt)):
            if budget <= 0.0:
                d = self._clearance(*(s[0] for s in state))
                if d < floor - 1e-12:
                    return False
                budget = (d - floor) / self._clearance.slope
            turned = 0.0
            resting = True
            for i, a in enumerate(axes):
                pos, vel, acc = _advance(*state[i], targets[i], a.limits, self.dt)
                turned += abs(pos - state[i][0])
                state[i] = (pos, vel, acc)
                resting = resting and abs(vel) < 2e-3 and abs(pos - targets[i]) < 1e-3
            budget -= turned
            if resting:
                return budget >= -1e-12 or self._clearance(*(s[0] for s in state)) >= floor - 1e-12
        return False

    def _into_workspace(self, wanted: dict[str, float]) -> Optional[dict[str, float]]:
        assert self._workspace_ok is not None
        merged = {n: a.target for n, a in self._axes.items()}
        merged.update(wanted)
        if self._workspace_ok(merged):
            return wanted
        here = self.positions
        if not self._workspace_ok(here):
            return None  # we are already outside: take no new target; the caller sees a refusal
        lo, hi = 0.0, 1.0
        for _ in range(16):
            mid = (lo + hi) / 2.0
            trial = {n: here[n] + mid * (merged[n] - here[n]) for n in merged}
            if self._workspace_ok(trial):
                lo = mid
            else:
                hi = mid
        return {n: here[n] + lo * (merged[n] - here[n]) for n in wanted}
