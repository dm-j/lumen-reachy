"""Try the whole robot by typing at it (operator-run, on the robot):

    python -m reachy_robot.console --detector http://HOST:8765 [--profile padded] [--noise-stop]

It wakes the head, then takes commands: find cup, find all chair, point cup, list, stop, reset, quit. Quitting puts the head to sleep.
"""
from __future__ import annotations

import argparse
import queue
import sys
import threading
import time
from dataclasses import replace
from typing import Callable

from reachy_governor.limits import load_profile

HELP = "find <thing or name> | find all <thing> | point <thing, person or forward> | list | express [name] | threshold <0.2-0.95> | stop | reset | quit"


class Lines:
    """The keyboard, read on its own thread so that the control loop never waits for it. One reader for the whole program."""

    def __init__(self, stream) -> None:
        self._queue: queue.Queue = queue.Queue()

        def read() -> None:
            for line in stream:
                self._queue.put(line.strip())
            self._queue.put("quit")

        threading.Thread(target=read, daemon=True).start()

    def waiting(self):
        try:
            return self._queue.get_nowait()
        except queue.Empty:
            return None

    def ask(self, question: str) -> str:
        print(question, end="", flush=True)
        return self._queue.get()


class Unattended:
    """Answers the two questions asked around the motors: yes to waking, and go to sleep afterwards."""

    def ask(self, question: str) -> str:
        return "yes" if "type yes" in question else ""

    def waiting(self):
        return None


def command(body, line: str, number: int, tell: Callable[[str], None]) -> bool:
    """Carry out one typed line. False to end."""
    words = line.split()
    if not words:
        return True
    verb, rest = words[0].lower(), " ".join(words[1:])
    if verb in ("quit", "q", "exit"):
        return False
    if verb == "stop":
        body.hold()
        tell("stopped, holding")
    elif verb == "reset":
        tell("ready" if body.reset() else "cannot reset yet")
    elif verb == "list":
        entries = sorted(body.world.entries.values(), key=lambda e: -body.world.belief(e, body.now))
        tell("\n".join(f"  best {e.score:.2f}  last {e.latest:.2f}  seen {e.sightings:>3}x   {body.world.describe(e, body.now)}"
                       for e in sorted(entries, key=lambda e: -e.score)) or "  nothing remembered yet")
    elif verb == "threshold":
        try:
            value = float(rest)
            if not 0.2 <= value <= 0.95:
                raise ValueError
        except ValueError:
            tell(f"threshold is {body.world.config.min_confidence:.2f}; give a number from 0.2 to 0.95")
        else:
            body.world.config = replace(body.world.config, min_confidence=value)
            body.world.entries.clear()
            body.world.gone.clear()
            tell(f"threshold {value:.2f} for things you have not asked for; memory cleared")
    elif body.governor.tripped:
        tell(f"stopped ({body.governor.trip_reason}): type reset first")
    elif verb == "express":
        names = body.library.names if body.library else []
        if not rest:
            tell("  " + ", ".join(names) if names else "no recordings on this machine")
        elif not body.expression(rest):
            tell(f"no expression called {rest}")
    elif verb == "find" and rest:
        everything = rest.lower().startswith("all ")
        body.find(str(number), rest[4:] if everything else rest, everything)
        tell("looking...")
    elif verb == "point" and rest:
        body.point(str(number), rest, None, None)
    else:
        tell(HELP)
    return True


def converse(rig, lines, dt: float, tell: Callable[[str], None] = print, clock: Callable[[], float] = time.monotonic,
             sleep: Callable[[float], None] = time.sleep) -> None:
    body, number, started, failures, tripped = rig.body, 0, 0.0, 0, False
    tell(HELP)
    while True:
        line = lines.waiting()
        now = clock()
        if line is not None:
            number += 1
            body.now = now
            if not command(body, line, number, tell):
                body.hold()
                return
            started = now
        rig.before(now)
        rig.after(now, body.step(now))
        for done in body.poll():
            if done["t"] == "find_done":
                tell(f"{done['result']} after {now - started:.0f} s: " + ("; ".join(m["text"] for m in done["matches"]) or "no match"))
            else:
                tell(f"point {done['result']}: {done['text']}")
        if body.governor.tripped and not tripped:
            tell(f"STOPPED: {body.governor.trip_reason}. Type reset, or quit.")
        tripped = body.governor.tripped
        if rig.eyes.failures > failures:
            if failures == 0 or rig.eyes.failures // 20 > failures // 20:
                tell(f"camera or detector trouble: {rig.eyes.error}")
            failures = rig.eyes.failures
        sleep(dt)


def run_awake(lines: Lines, session: Callable) -> int:
    """Open the robot, wake the head, run `session(mini, lines)`, put the head to sleep."""
    from .link import NotReady, daemon_status, motor_problem
    from .session import robot
    from .steptest import with_head_awake

    with robot() as mini:
        time.sleep(1.0)
        status = daemon_status()
        mode = (status.get("backend_status") or {}).get("motor_control_mode")
        if status.get("state") != "running" or mode not in ("disabled", "enabled"):
            print("start with the daemon running", file=sys.stderr)
            return 2

        def run() -> int:
            time.sleep(1.0)
            problem = motor_problem(daemon_status())
            if problem:
                print("not starting:", problem, file=sys.stderr)
                return 2
            try:
                return session(mini, lines)
            except NotReady as e:
                print("not starting:", e)
                return 2
            except KeyboardInterrupt:
                return 0

        return with_head_awake(mini, lines.ask, print, run, awake=mode == "enabled")


def main() -> int:
    parser = argparse.ArgumentParser(prog="reachy_robot.console")
    parser.add_argument("--detector", required=True)
    parser.add_argument("--profile", default="fast", choices=("first_run", "padded", "fast"))
    parser.add_argument("--noise-stop", action="store_true", help="also stop on a loud noise")
    args = parser.parse_args()
    from .rig import LIMITS, Rig
    from .eyes import Detector

    profile = load_profile(LIMITS, args.profile)
    try:
        print("detector knows:", ", ".join(Detector(args.detector).people()) or "no people yet")
    except Exception as e:
        print("the detector does not answer:", e, file=sys.stderr)
        return 2

    def session(mini, lines) -> int:
        rig = Rig(mini, profile, args.detector, args.noise_stop)
        rig.start()
        try:
            converse(rig, lines, profile.dt)
        finally:
            rig.close()
        return 0

    return run_awake(Lines(sys.stdin), session)


if __name__ == "__main__":
    sys.exit(main())
