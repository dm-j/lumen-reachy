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

from reachy_governor.governor import Governor
from reachy_governor.limits import load_profile

from .link import MotorLink, _matrix, check_start, daemon_status, motor_problem, read_present
from .session import ears_for, robot

ROOT = Path(__file__).resolve().parents[2]
AXES = ("body", "head_pitch", "head_roll", "head_yaw", "antenna_left", "antenna_right")
FRACTIONS = (0.25, 0.5, 0.75, 1.0)
BODY_FIRST_DEG = (5.0, 10.0, 20.0)  # before the fractions of the limit: small first
HOLD_S = 5.0
SETTLE_S = 0.7  # after a keypress: what is heard until then is thrown away


def speed_deg(axis: str) -> float:
    return 10.0 if axis.startswith("antenna") else 5.0


def steps_for(axis: str, lo: float, hi: float) -> list[float]:
    """Targets in degrees, small first, positive side then negative, each side starting and ending at zero."""
    out: list[float] = []
    for end in (hi, lo):
        side = [math.copysign(d, end) for d in BODY_FIRST_DEG if d < abs(end) * FRACTIONS[0]] if axis == "body" else []
        out += side + [end * f for f in FRACTIONS] + [0.0]
    return out


class NotArmed(RuntimeError):
    pass


class Runner:
    """The sequence, free of hardware: `tick()` pumps the ears and sends one command; `ask` waits for the operator."""

    def __init__(self, governor: Governor, axis: str, ears, send: Callable[[dict], None], clock: Callable[[], float],
                 sleep: Callable[[float], None], ask: Callable[[str], str], tell: Callable[[str], None], record=lambda row: None) -> None:
        self.governor, self.axis, self.ears, self.send = governor, axis, ears, send
        self.clock, self.sleep, self.ask, self.tell, self.record = clock, sleep, ask, tell, record
        self.name = "body_yaw" if axis == "body" else axis
        self.armed = False
        self.set_point = math.degrees(governor.positions[self.name])

    def _tick(self, goal: float | None) -> None:
        now = self.clock()
        self.ears.pump(now)
        if goal is not None and not self.governor.tripped:
            step = speed_deg(self.axis) * self.governor.dt
            self.set_point += max(-step, min(step, goal - self.set_point))
            self.governor.set_targets({self.name: math.radians(self.set_point)}, now)
        positions = self.governor.step(now)
        self.send(positions)
        self.record((now, goal, self.set_point, math.degrees(positions[self.name]), self.ears.level_dbfs, self.governor.trip_reason))
        self.sleep(self.governor.dt)

    def _ask(self, question: str) -> str:
        """Ask the operator. Only at rest: what was heard while waiting, the keypress included, is not judged."""
        answer = self.ask(question).strip().lower()
        for _ in range(int(SETTLE_S / self.governor.dt)):
            self.ears.flush(self.clock())
            self.send(self.governor.step(self.clock()))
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
        """The stop proves itself before anything moves."""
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
                i += 1
            elif not self._clear():
                return


def body_sender(mini, start: float, matrix=_matrix) -> Callable[[dict], None]:
    """Turn the body. The head's target turns with it: its motors are off, but the daemon's solver limits how far the two may differ."""
    pose = [[float(v) for v in row] for row in mini.get_current_head_pose()]
    sent = [start]

    def send(positions: dict) -> None:
        body = float(positions["body_yaw"])
        if abs(body - sent[0]) <= 1e-4:
            return
        c, s = math.cos(body - start), math.sin(body - start)
        turned = [[c * a - s * b for a, b in zip(pose[0], pose[1])], [s * a + c * b for a, b in zip(pose[0], pose[1])], pose[2], pose[3]]
        mini.set_target(head=matrix(turned), body_yaw=body)
        sent[0] = body

    return send


def main() -> int:
    parser = argparse.ArgumentParser(prog="reachy_robot.steptest")
    parser.add_argument("axis", choices=AXES)
    parser.add_argument("--profile", default="first_run", choices=("first_run", "padded"))
    args = parser.parse_args()
    profile = load_profile(ROOT / "limits" / "reachy_mini_wireless.json", args.profile)
    log = ROOT / f"steptest-{args.axis}-{time.strftime('%Y%m%d-%H%M%S')}.csv"
    body_only = args.axis == "body"
    with robot() as mini:
        time.sleep(1.0)
        if body_only:
            status = daemon_status()
            if status.get("state") != "running" or (status.get("backend_status") or {}).get("motor_control_mode") != "disabled":
                print("body stage starts with all motors off and the daemon running", file=sys.stderr)
                return 2
        else:
            problem = motor_problem(daemon_status())
            if problem:
                print("not starting:", problem, file=sys.stderr)
                return 2
        present = read_present(mini)
        if body_only:
            # Only the body moves, so only the body has to be inside its limits; the head lies where it lies.
            limits = {"body_yaw": profile.limits["body_yaw"]}
            initial = {"body_yaw": present.positions["body_yaw"]}
            workspace = None
        else:
            check_start(present, profile)
            limits, initial, workspace = profile.limits, present.positions, profile.workspace_ok
        governor = Governor(limits, profile.dt, profile.stale_after_s, initial, time.monotonic(), workspace)
        ears = ears_for(mini, governor.trip)
        print(f"calibrating: stay quiet ... threshold {ears.calibrate():.1f} dBFS")
        governor.step(time.monotonic())
        if body_only:
            send = body_sender(mini, initial["body_yaw"])

            print("The body motor will be switched on. It holds where it is until you have armed the stop.")
            if input("Hand by the power button, space clear around the robot? type yes: ").strip().lower() != "yes":
                return 1
            mini.enable_motors(ids=["body_rotation"])
        else:
            send = MotorLink(mini, present).send
        lo, hi = (math.degrees(v) for v in governor.usable("body_yaw" if body_only else args.axis))
        with open(log, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(("t", "goal_deg", "set_point_deg", "governed_deg", "mic_dbfs", "stopped", "present_deg"))
            last = [0.0]

            def record(row) -> None:
                if row[0] - last[0] >= 0.1:
                    last[0] = row[0]
                    present_now = math.degrees(read_present(mini).positions["body_yaw" if body_only else args.axis])
                    writer.writerow((*row, round(present_now, 2)))

            runner = Runner(governor, args.axis, ears, send, time.monotonic, time.sleep, input, print, record)
            try:
                runner.run(steps_for(args.axis, lo, hi))
            except NotArmed as e:
                print("not armed:", e)
                return 1
            finally:
                governor.hold()
                if body_only:
                    mini.disable_motors(ids=["body_rotation"])
                    print("body motor off")
        print("log:", log)
    return 0


if __name__ == "__main__":
    sys.exit(main())
