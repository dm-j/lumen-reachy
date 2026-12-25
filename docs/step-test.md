# Step test: moving the robot toward its limits, slowly, with a human watching

Status: **not yet run.** The runner is `python -m reachy_robot.steptest` (on the robot); it has only been tested against a pretend robot. This document says what the first real movement must look like, so the software is built to allow exactly that and nothing looser. It runs only on the
operator's explicit go-ahead for that day, and Claude does not run it (the operator, at the robot, does).

Design rules it serves: `docs/reachy.md` S1 to S11. Limits: `limits/reachy_mini_wireless.json` (proposed, not yet measured).

## The principle (operator, 2026-12-23)
The best collision detector is the operator watching the robot. A loud noise from the operator stops it. The automatic signals are recorded for later and are not
what the test relies on, with one exception: a hardware error reported by the motors stops the test, because the operator cannot see that.

## Stage one: the body alone (operator, 2026-12-25)
`python -m reachy_robot.steptest body`. Turning the body cannot bring the head into the body, so it goes first. Only the body motor is switched on; the head stays
resting as it lies, and Pollen's wake-up move (outside our filter) is not needed. Pollen's software sends nothing to any motor unless all are switched on, so all
are, each holding exactly where it is; only the body is then told to move, by its joint angle. Steps: 10, 20 and 40 degrees from where it starts, each way, at
20 degrees/s (slower, it sticks and jumps; `--speed` changes it: up to 30 with `first_run`, 60 with `--profile padded`, 80 with `--profile fast`; step up 20, 40, 60, 80, stopping it by noise once at each). At rest the command is nudged up to 10 degrees past the goal until the robot reports it has arrived. If the robot does not follow, the test stops and says so. The same arming by noise, keypress per step and noise to stop apply. The motors are switched off at the end. Watch for a snagged cable or something on
the desk, and whether the resting head stays put as it turns.

**The noise stop is off in the tests** (operator, 2026-12-25, after body and head runs within the limits without a collision): no calibration,
no arming noise. `--noise-stop` brings both back. Ctrl-C and the power button remain. The sections below about the noise describe that option.
The running bridge keeps its noise stop.

## Before anything moves (all must be true)
1. Closing the daemon to loopback only (S1, S2) is **deferred** by the operator (2026-12-25): still developing, from any machine on the tailnet.
2. Profile is **`first_run`** (positions x0.75, dynamics x0.5 of padded). `padded` is used only after `first_run` has passed, and nothing goes beyond `padded`.
3. The operator's hand is within reach of the **power button**. The robot is on its desk with clear space, nobody else near it, cables clear.
4. The robot is not speaking and nothing else is making sound (its own speaker would trip the stop). Nobody talks during the test.
5. **Calibrate the noise stop** with the robot moving at the test speed in the quiet room: at least one second of audio (more is better). The calibration refuses a dead
   microphone or a room too loud for a noise to stand out. Write down the threshold it chose.
6. **Test the stop before relying on it** (next section). Only then approach a limit.

## Test the stop first
**The test starts with the noise (operator, 2026-12-23).** The robot is armed but **does not move until the loud noise has been heard and the detector has reported it**
(it shows a "heard it" state and stays still). So a detector that does not work means the test never begins. Each repetition below starts the same way: noise, then the
small move, then noise again to stop it. (To build: `NoiseStop` gains an arming gate the runner waits on; a test that moves without the gate must fail.)

With the robot moving a small, safe amount at the test speed, the operator makes the loud noise. Record how long the motion takes to stop (from the log: trip time to
velocity zero). Pass: it stops by controlled deceleration, within the governor's stopping margin, and it **stays stopped** (latched) until the operator resets it by hand.
Repeat three times. If it ever fails to trip, stop the whole test and fix the detector (lower margin, move the microphone, re-calibrate).

## The approach
After the body, one axis at a time, in this order: head pitch, head roll, head yaw, then antennas (`steptest head_pitch` and so on; start with all
motors off). The runner asks, wakes the head with Pollen's own move (not covered by our filter), tests at 15 degrees/s with the self-collision table
applied, and puts it back to sleep with Pollen's move. Combined moves are a later test.

For each axis, for each step of **25, 50, 75 and 100 percent** of the profile's limit (positive side, then negative):
1. The operator says "go" (a keypress, not a timer: no step starts by itself).
2. The axis moves to that position at a speed within the profile's cap (15 degrees/s; for antennas 30: slower sticks and jumps).
3. It holds for **at least five seconds** while the operator looks at it, with a hand near the power button.
4. The operator either says "next" or makes the noise.

The robot never goes to the next step on its own, and never past the profile's limit.

## What is recorded at every step (for later, not for deciding)
Commanded position and present position, their difference, the motor temperatures and any hardware error flags (read through the daemon), the microphone level against
the calibrated baseline, the time of every command. The operator reads these afterwards. A growing difference between commanded and present position, a temperature
rise, or a change in the motors' sound at one step is a reason to stop and investigate before the next test, even though the test did not abort.

## What stops the test
* The operator makes the loud noise. Latched; controlled deceleration; the operator resets by hand after looking.
* A hardware error reported by the motors. Same stop.
* The microphone goes silent, or audio stops arriving (the detector trips: a dead safeguard is a failure).
* The operator presses the power button (the emergency stop; the head will fall, so this is for a real emergency).

## Pass criteria
Every axis reaches 100 percent of `first_run` in both directions, at every step the operator saw nothing wrong, the logged position error stays small and does not grow,
temperatures stay flat, and the stop test passed three times. Then, and only then, the same approach with `padded`, ending the test there.

## What this does not prove
That the numbers are right for another unit, that combined motion is safe (this test does not turn the body; its limits are proposed and need their own step), that the robot survives a collision, or that the noise
stop works in a noisy room. It checks that this robot, in this room, reaches the proposed limits without touching anything and stops when asked.
