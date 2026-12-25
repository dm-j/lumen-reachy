"""The first movements (docs/step-test.md), run BY THE OPERATOR at the robot, one keypress per step.

    python -m reachy_robot.steptest body [--profile first_run]     # body motor only; the head stays as it lies
    python -m reachy_robot.steptest head_pitch                     # later: needs all motors on and a neutral posture

Nothing moves until a loud noise has been heard and reported. After that, any loud noise stops the movement where it is, latched.
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from pathlib import Path
from typing import Callable

from reachy_governor.clearance import Clearance
from reachy_governor.governor import Governor
from reachy_governor.limits import load_profile

from .movelog import MoveLog
from .link import MotorLink, NotReady, PoseTrim, Trim, check_start, daemon_status, motor_problem, read_present
from .session import ears_for, robot

ROOT = Path(__file__).resolve().parents[2]
AXES = ("body", "head_pitch", "head_roll", "head_yaw", "antenna_left", "antenna_right")
FRACTIONS = (0.25, 0.5, 0.75, 1.0)
HEAD_FRACTIONS = FRACTIONS[:3]  # not the limit itself: the head rests millimetres off centre, which the collision table does not know
BODY_STEPS_DEG = (10.0, 20.0, 40.0)  # from where the body starts; its soft motor stops some degrees short, so 5 showed nothing
BEHIND_DEG, BEHIND_S = 12.0, 1.0  # the robot this far behind what it was told, this long: it is not following
BEHIND_PER_SPEED = 0.4  # ...plus this much per degree a second: the soft motors lag more the faster they go
HOLD_S = 5.0
SETTLE_S = 0.7  # after a keypress: what is heard until then is thrown away


def speed_deg(axis: str) -> float:
    """Test speed, degrees a second. The body sticks and jumps when driven very slowly."""
    return 20.0 if axis == "body" else 30.0 if axis.startswith("antenna") else 15.0


def steps_for(axis: str, lo: float, hi: float, start: float = 0.0) -> list[float]:
    """Targets in degrees, small first, positive side then negative, each side ending where it began.

    The body's steps are measured from where it starts; the other axes start from the neutral posture, so theirs are fractions of the limit.
    """
    out: list[float] = []
    for end in (hi, lo):
        if axis == "body":
            sign = 1.0 if end >= start else -1.0
            out += [start + sign * d for d in BODY_STEPS_DEG if d <= abs(end - start)] + [start]
        else:
            out += [end * f for f in (HEAD_FRACTIONS if axis.startswith("head") else FRACTIONS)] + [0.0]
    return out


class Deaf:
    """No noise stop (operator, 2026-12-25: not one collision within the limits). Ctrl-C and the power button remain."""

    deaf = True
    level_dbfs = float("nan")

    class stop:  # noqa: N801 - what `Ears.stop` offers after a stop
        @staticmethod
        def reset() -> None:
            pass

    def pump(self, now: float) -> None:
        pass

    def flush(self, now: float) -> None:
        pass


class NotArmed(RuntimeError):
    pass


class Runner:
    """The sequence, free of hardware: `tick()` pumps the ears and sends one command; `ask` waits for the operator."""

    def __init__(self, governor: Governor, axis: str, ears, send: Callable[[dict], None], clock: Callable[[], float],
                 sleep: Callable[[float], None], ask: Callable[[str], str], tell: Callable[[str], None], record=lambda row: None,
                 present: Callable[[], float] | None = None, speed: float | None = None, head_trim=None) -> None:
        self.governor, self.axis, self.ears, self.send = governor, axis, ears, send
        self.clock, self.sleep, self.ask, self.tell, self.record = clock, sleep, ask, tell, record
        self.present, self._behind_since = present, None
        self.name = "body_yaw" if axis == "body" else axis
        self.speed = min(speed_deg(axis) if speed is None else speed, math.degrees(governor.speed_limit(self.name)))
        self.trim = Trim() if axis == "body" else None
        self.head_trim = head_trim  # (PoseTrim, a function giving every axis the robot reports)
        self.armed = False
        self.set_point = math.degrees(governor.positions[self.name])

    def _tick(self, goal: float | None) -> None:
        now = self.clock()
        self.ears.pump(now)
        if goal is not None and not self.governor.tripped:
            step = self.speed * self.governor.dt
            self.set_point += max(-step, min(step, goal - self.set_point))
            self.governor.set_targets({self.name: math.radians(self.set_point)}, now)
        positions = self.governor.step(now)
        actual = self.present() if self.present else None
        sent = self._command(positions, now, actual, goal)
        governed = math.degrees(positions[self.name])
        if actual is None or abs(actual - governed) <= BEHIND_DEG + BEHIND_PER_SPEED * self.speed:
            self._behind_since = None
        else:
            self._behind_since = now if self._behind_since is None else self._behind_since
            if now - self._behind_since >= BEHIND_S:
                self.governor.trip(f"the robot is not following: told {governed:.0f} deg, it reports {actual:.0f}")
        self.record((now, goal, self.set_point, governed, self.ears.level_dbfs, self.governor.trip_reason, actual, math.degrees(sent[self.name])))
        self.sleep(self.governor.dt)

    def _command(self, positions: dict, now: float, actual: float | None = None, goal: float | None = None) -> dict:
        """Send the pose, with the body's nudge past the goal. With no `actual` the nudge stays as it was."""
        if self.trim:
            if actual is not None:
                resting = goal is not None and abs(self.set_point - goal) < 0.05 and self._still()
                self.trim.update(now, positions[self.name], math.radians(actual), resting, self.governor.tripped or goal is None)
            positions = {**positions, self.name: positions[self.name] + self.trim.value}
        if self.head_trim:
            trim, everything = self.head_trim
            if actual is not None and goal is not None:
                resting = abs(self.set_point - goal) < 0.05 and self._still()
                trim.update(now, positions, everything(), resting, self.governor.tripped)
            positions = trim.apply(positions)
        self.send(positions)
        return positions

    def _ask(self, question: str) -> str:
        """Ask the operator. Only at rest: what was heard while waiting, the keypress included, is not judged."""
        answer = self.ask(question).strip().lower()
        for _ in range(int(SETTLE_S / self.governor.dt)):
            self.ears.flush(self.clock())
            self._command(self.governor.step(self.clock()), self.clock())
            self.sleep(self.governor.dt)
        return answer

    def _still(self) -> bool:
        return abs(self.governor.velocities[self.name]) < math.radians(0.1) and abs(self.governor.accelerations[self.name]) < math.radians(1.0)

    def _clear(self) -> bool:
        """After a stop: wait for rest, then for the operator. Returns False if the operator gives up."""
        while not self._still():
            self._tick(None)
        self.tell(f"STOPPED: {self.governor.trip_reason}")
        if self._ask("Enter to reset and carry on, q to quit: ") == "q":
            return False
        self.ears.stop.reset()
        self.governor.reset_trip()
        self.set_point = math.degrees(self.governor.positions[self.name])
        return True

    def arm(self, timeout_s: float = 60.0) -> None:
        """The stop proves itself before anything moves. Without a noise stop there is nothing to prove."""
        if getattr(self.ears, "deaf", False):
            self.armed = True
            return
        for _ in range(int(SETTLE_S / self.governor.dt)):
            self.ears.flush(self.clock())  # whatever was said or typed before now does not arm anything
            self.sleep(self.governor.dt)
        self.tell("Make a loud noise. Nothing moves until it has been heard.")
        end = self.clock() + timeout_s
        while not self.governor.tripped:
            self._tick(None)
            if self.clock() > end:
                raise NotArmed("no loud noise was heard")
        reason = self.governor.trip_reason or ""
        if not reason.startswith("loud noise"):
            raise NotArmed(reason)
        self.tell("Heard it.")
        if not self._clear():
            raise NotArmed("given up")
        self.armed = True

    def move(self, goal: float, timeout_s: float = 60.0) -> bool:
        """Go to `goal` degrees at test speed and hold. False if something stopped it."""
        if not self.armed:
            raise NotArmed("arm() first")
        end, held = self.clock() + timeout_s, 0.0
        while held < HOLD_S:
            self._tick(goal)
            if self.governor.tripped:
                return False
            if abs(math.degrees(self.governor.positions[self.name]) - goal) < 0.5 and self._still():
                held += self.governor.dt
            elif self.clock() > end:
                self.governor.trip("it did not get there")
        return True

    def run(self, goals: list[float]) -> None:
        self.arm()
        i = 0
        while i < len(goals):
            if self._ask(f"next: {self.axis} to {goals[i]:+.0f} deg. Enter to go, q to quit: ") == "q":
                return
            if self.move(goals[i]):
                if self.present:
                    self.tell(f"  asked for {goals[i]:+.1f}, the robot reports {self.present():+.1f} deg")
                i += 1
            elif not self._clear():
                return


def body_sender(mini, joints) -> Callable[[dict], None]:
    """Turn the body by its joint angle, holding the head's six motors at `joints[1:]`. No solver is involved, so nothing else moves."""
    hold = [float(v) for v in joints]
    sent = [hold[0]]

    def send(positions: dict) -> None:
        body = float(positions["body_yaw"])
        if abs(body - sent[0]) > 1e-4:
            mini._set_joint_positions(head_joint_positions=[body, *hold[1:]])
            sent[0] = body

    return send


def with_head_awake(mini, ask: Callable[[str], str], tell: Callable[[str], None], run: Callable[[], int], awake: bool = False) -> int:
    """Wake the head with Pollen's own move, run, and put it back to sleep. Switching the motors off anywhere else would drop it."""
    if awake:
        tell("The motors are already on: carrying on from where the head is, with no wake-up move.")
    else:
        tell("The head will WAKE with Pollen's own move (our collision filter does not cover it): it lifts to neutral, turns the body to face")
        tell("forward, makes a sound and tilts once. Afterwards it goes back to sleep the same way.")
    if ask("Hand by the power button, space clear around the robot, cables slack? type yes: ").strip().lower() != "yes":
        return 1
    try:
        if not awake:
            mini.enable_motors()
            mini.wake_up()
        code = run()
    except BaseException:
        tell("Stopped unexpectedly: the motors are left on, holding the head. Support it before switching them off.")
        raise
    if ask("Enter to put it to sleep (Pollen's move), or type hold to leave the motors on: ").strip().lower() == "hold":
        tell("motors left on")
        return code
    mini.goto_sleep()
    mini.disable_motors()
    tell("asleep, motors off")
    return code


def main() -> int:
    parser = argparse.ArgumentParser(prog="reachy_robot.steptest")
    parser.add_argument("axis", choices=AXES)
    parser.add_argument("--profile", default="first_run", choices=("first_run", "padded", "fast"))
    parser.add_argument("--speed", type=float, help="degrees a second; the profile's own speed limit still applies")
    parser.add_argument("--no-correct", action="store_true", help="head: no nudge past the goal, to measure the motors by themselves")
    parser.add_argument("--noise-stop", action="store_true", help="listen for a loud noise to stop, and ask for one before moving")
    parser.add_argument("--stop-level", type=float, help="the noise stop's threshold in dB below full scale, e.g. -4; higher needs a louder noise")
    args = parser.parse_args()
    if args.stop_level is not None and not -30.0 <= args.stop_level <= -1.0:
        parser.error("--stop-level is -30 to -1")
    if args.speed is not None and not 1.0 <= args.speed <= 80.0:
        parser.error("--speed is 1 to 80 degrees a second; for the body first_run allows 30, padded 60, fast 80")
    profile = load_profile(ROOT / "limits" / "reachy_mini_wireless.json", args.profile)
    log = ROOT / f"steptest-{args.axis}-{time.strftime('%Y%m%d-%H%M%S')}.csv"
    body_only = args.axis == "body"
    with robot() as mini:
        time.sleep(1.0)
        status = daemon_status()
        mode = (status.get("backend_status") or {}).get("motor_control_mode")
        if status.get("state") != "running" or mode not in (("disabled",) if body_only else ("disabled", "enabled")):
            print("start with the daemon running, and for the body all motors off", file=sys.stderr)
            return 2
        if not body_only:
            def run() -> int:
                time.sleep(1.0)
                problem = motor_problem(daemon_status())
                if problem:
                    print("not starting:", problem, file=sys.stderr)
                    return 2
                present = read_present(mini)
                try:
                    check_start(present, profile)
                except NotReady as e:
                    print("not starting:", e)
                    return 2
                link = MotorLink(mini, present)
                logs = ROOT / "logs"
                logs.mkdir(exist_ok=True)
                with open(logs / f"moves-{log.stem}.csv", "w", newline="") as f:
                    moves = MoveLog(f, profile.name)

                    def send(positions: dict) -> None:  # every joint, not just the one under test
                        link.send(positions)
                        moves.record(time.monotonic(), positions, read_present(mini).positions)

                    table = Clearance(ROOT / "limits" / "reachy_mini_head_body.clr")
                    head_trim = None
                    if args.axis.startswith("head") and not args.no_correct:
                        head_trim = (PoseTrim(PoseTrim.HEAD, profile.limits, table), lambda: read_present(mini).positions)
                    return _test(mini, args.axis, profile.limits, present.positions, profile.workspace_ok, profile, send, log,
                                 args.speed, args.stop_level, table, head_trim, args.noise_stop)

            return with_head_awake(mini, input, print, run, awake=mode == "enabled")
        # Only the body moves, so only the body has to be inside its limits; the head lies where it lies.
        limits = {"body_yaw": profile.limits["body_yaw"]}
        initial = {"body_yaw": read_present(mini).positions["body_yaw"]}
        print("ALL motors will be switched on, each holding exactly where it is now. Only the body will be told to move.")
        if input("Hand by the power button, space clear around the robot? type yes: ").strip().lower() != "yes":
            return 1
        mini.enable_motors()
        try:
            time.sleep(1.0)
            problem = motor_problem(daemon_status())
            if problem:
                print("not starting:", problem, file=sys.stderr)
                return 2
            joints = list(mini.get_current_joint_positions()[0])  # after switching on: what the motors are now holding
            initial = {"body_yaw": float(joints[0])}
            return _test(mini, args.axis, limits, initial, None, profile, body_sender(mini, joints), log, args.speed, args.stop_level,
                         noise_stop=args.noise_stop)
        finally:
            mini.disable_motors()
            print("motors off")


def _test(mini, axis, limits, initial, workspace, profile, send, log, speed=None, stop_level=None, clearance=None, head_trim=None, noise_stop=False) -> int:
    body_only = axis == "body"
    name = "body_yaw" if body_only else axis

    def present_deg() -> float:
        return math.degrees(read_present(mini).positions[name])

    governor = Governor(limits, profile.dt, profile.stale_after_s, initial, time.monotonic(), workspace, clearance)
    if noise_stop:
        ears = ears_for(mini, governor.trip, stop_level)
        print(f"calibrating: stay quiet ... threshold {ears.calibrate():.1f} dBFS")
    else:
        ears = Deaf()
        print("no noise stop: Ctrl-C stops (the head stays held), the power button is the emergency stop")
    governor.step(time.monotonic())
    lo, hi = (math.degrees(v) for v in governor.usable(name))
    with open(log, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("t", "goal_deg", "set_point_deg", "governed_deg", "mic_dbfs", "stopped", "present_deg", "sent_deg", "speed_deg_s", "profile"))
        def record(row) -> None:  # every tick: delay and lag need the detail
            writer.writerow((*row, runner.speed, profile.name))

        runner = Runner(governor, axis, ears, send, time.monotonic, time.sleep, input, print, record, present_deg, speed, head_trim)
        print(f"moving at {runner.speed:.0f} deg/s")
        try:
            runner.run(steps_for(axis, lo, hi, math.degrees(initial[name])))
        except NotArmed as e:
            print("not armed:", e)
            return 1
        finally:
            governor.hold()
    print("log:", log)
    return 0


if __name__ == "__main__":
    sys.exit(main())
