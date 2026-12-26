# Hitting a pose accurately: measure the machine, then aim off (planned, not built)

Operator, 2026-12-25: work out the physical characteristics of the robot and use them to hit poses despite friction and imperfections.

## What we know
The body motor is position-controlled with P gain only (200, no I or D), so it stops short by whatever friction and the cable need to be
overcome: 2 to 3 degrees towards centre, 4 to 5 away from it, 8 at -86 degrees (one run, slow moves). Today's remedy is `Trim`
(`reachy_robot/link.py`): once at rest, push the set point past the goal until the motor reads right. It corrects after the miss.

## What to measure, per motor
Sweeps over the whole range in both directions, at a few speeds, with stops along the way; log set point and present position.
* Shortfall against angle, separately for each direction of approach (friction gives the gap between the two, the cable or gravity the slope).
* Delay, and lag against speed.
* The smallest step that moves at all, and whether it repeats from day to day and with the cable placed differently.

## How to use it
Set point = goal + offset(goal, direction of approach, speed), from a small fitted table; `Trim` stays for what is left, and should shrink to
almost nothing. Arriving from the same side every time is the simple alternative where the table is not good enough.

## Head
Six motors that move one head. Measure each as above, and check the head itself with the IMU and the camera: the motor encoders cannot see
play between motor and head. Needs the head step tests first.

## Also possible
Raising the motor's gains or adding integral action in the motor itself. Not checked whether the daemon exposes it; it changes how hard the
robot pushes on contact, so it would be its own decision.

## Data
Recorded every control tick (from 2026-12-25): `steptest-*.csv` (goal, governed, sent including the nudge, present, speed, profile) and, from the
running bridge, `logs/moves-*.csv` (sent and present for every axis, while anything changes). Both stay out of git; copies are kept in `logs/` on the
development machine. The nine runs before that have samples only every 0.1 s and lack the nudge in the set point.

## Head, first runs (2026-12-25, correction off)
Pitch: 1 degree past to 4 short (gravity makes nose-down easy). Roll: 0.4 to 2.6 short going out, 4 to 6 coming back. Yaw: 3 to 6 short both ways
(friction). Returning to 0 leaves each axis 2 to 6 degrees off on the side it came from. Now corrected at rest by `PoseTrim` (up to 8 degrees,
dropped where the commanded pose would be within 4 mm of the body); `steptest ... --no-correct` measures without it.

## The correction (2026-12-25, second version)
Creeping at 10 degrees/s overshot by about 2 degrees (the motor answers about 0.14 s late) and going faster hunted. Now: once the motor has stopped,
add 0.9 of the shortfall at once, wait 0.25 s, look again. Simulated: within 0.7 degrees in 0.5 to 0.8 s, overshoot at most 0.5.
