# lumen-reachy

Design for giving Lumen (a Hive agent) a body: a Reachy Mini Wireless as a voice channel, a camera, and motion, with a governor that makes the robot own its physical limits.

Status: **design, plus the first piece of code: the motion governor.** Nothing here touches a robot, a Pi or a server. Design: [docs/reachy.md](docs/reachy.md).

The design is maintained alongside the Hive infrastructure repository (`hive-infra`, branch `reachy-design`), where it links to Hive's decisions, privacy and status documents.

## The governor (`src/reachy_governor`)

Pure Python, no dependencies, no clock of its own, no hardware access. It is the only thing that should decide where the motors go next (design rules S3 to S8).

* Commands are **targets**; velocity, acceleration and jerk are state, so a reversal decelerates through zero instead of whipping.
* **No default limits.** Real numbers must come from the robot's hardware configuration and measurement. The limits in the tests are synthetic.
* Targets outside the limits are clamped, never obeyed; non-finite or unknown input refuses the whole update; silence, a stalled caller or bad time gives a controlled stop (a deceleration, not a wall).
* Limits can only be **tightened**, and only when the axis is already inside the new limits with room to stop.
* An optional combined-workspace check scales a target back toward the current pose (the head's axes are coupled; the real check needs the robot's kinematics and is not written yet).

```
python -m pytest        # 217 tests, including adversarial fuzzing of every hard limit on the real profiles, the latching stop and the noise detector
```

### Attention (`src/reachy_attention`)
Deterministic controller for where the robot looks: the operator's weighted point list (centre fixed at index 0, a picked corner moves to the end, odds 57.7 / 23.9 / 18.4 percent), a primary anchor (a person, with hysteresis), Lumen's one-shot transient `look at` (turn, settle, capture, return), an idle object cycle, and a halt that overrides everything. It outputs a point in the camera frame; the servo and the governor are elsewhere. Seedable, with a caller-supplied clock.

### Self-collision (`src/reachy_governor/clearance.py`)
Give the governor a `Clearance` table and it only takes a step from which it could still brake without the head coming within `margin_m` (3 mm) of the upper body. The table (`limits/reachy_mini_head_body.clr`, built by `tools/build_clearance.py` from Pollen's collision shapes) covers head orientation relative to the body. In the model, the 106 official emotion and dance animations replayed through it (rotation only) never come closer than 4.3 mm; without it 11 overlap.

**Not covered or not proven:** the antennas; head translation (held at neutral; the table is wrong if it is used); the body turning under its own power (it does not change clearance, but its motor, cables and weight are untested); the real robot, whose printed parts and joint play differ from the model; the sleep posture, which the model shows 9 mm inside the body; the cost on the Pi (0.4 ms median, 1.7 ms p99 per 10 ms tick on a desktop CPU, unmeasured on a CM4).

### Look here (`src/reachy_governor/aim.py`)
`LookHere` turns a bearing into a safe posture (turns under 20 degrees are the head's alone, larger ones go to the body), drives the governor there, takes one detour (level, turn, tip) if the direct way is blocked, and reports `centred`, `in_view`, `out_of_reach` or `stopped`. Not yet connected to the bridge.

A noise stop or hold slows the body to rest without swinging back; the body can coast about 5 degrees first (2.4 on `first_run`).

### Search (`src/reachy_governor/search.py`)
`Search` answers "where is it?": the present view, then where it was last seen, then stations from the nearer end to the other (about 123 degrees of gaze either side, 160 with the camera's view), then back tipped down about 21 degrees (the body alone, so about 130 either side). At each it holds still and takes two pictures, then moves on without waiting for recognition. A target sighted in two pictures makes it turn back and stop there; `find_all` finishes both passes and lists every match, plus anything remembered and not seen again. No picture for 3 s, or no answer for 4 s, and it gives up. The two passes cover about 45 degrees below level and 24 above. Tested against a simulated scene, not a real detector.

### Bridge and pretend robot (`src/reachy_bridge`)
`body.py` puts the governor, search, look-here and memory behind the bridge protocol (which gained `find` and `point`). `python -m reachy_bridge.sim` (needs the `sim` extra) is a pretend robot on loopback for trying the host side: real control code, made-up motors, camera and room. No pictures, speech or noise stop yet.

### World memory (`src/reachy_world`)
A pixel and the head pose at capture give a bearing from the base (`geometry.py`, with Pollen's calibration for the Wireless camera); `memory.py` keeps what was seen in which direction. Out of view, belief only fades with age (a chair over hours, a person over seconds); in view and not found in three sharp frames, it plummets to a fifth (and is forgotten after three more). A remembered bearing only has to bring the thing into view: the live picture takes over from there. Direction only, no distance, so "gone" and "hidden" look the same; it does not yet notice the robot being moved; the half-lives and gates are chosen, not tuned. Not yet connected to the bridge or a detector.

### The stop path
`Governor.trip(reason)` (any thread) latches a controlled stop; `NoiseStop` (`noise_stop.py`) trips it on a loud noise and fails closed on a dead microphone. The plan for the first real movement is `docs/step-test.md`. Nothing here is connected to a robot.

### Limits (`limits/reachy_mini_wireless.json`)
Proposed limits derived from Pollen's docs and code, with a source for every number (loaded by `reachy_governor.limits`). Profiles: `padded` and `first_run`. **Not measured on the operator's robot.** The body turns slowly to start with (20 deg/s), to be raised after watching the real robot. `head_yaw` is relative to the body, and `automatic_body_yaw` must be off. The antenna range and all accelerations and jerks are chosen, not documented.

### What is NOT proven yet
* The test limits are synthetic; the real file is proposed, not measured. Nothing has run against the daemon's simulator (`--sim`) or the robot.
* The combined-workspace check is only exercised with a toy circle.
* Mutation checks (breaking the governor on purpose) show the jerk limit, the stopping margin (via `tighten`), and the stale-input stop are caught by the tests. The velocity-cap shaping in the acceleration bound is not shown to be necessary by these tests: it is kept as defence in depth.

## Branches
`dev` is the merge target for now (operator, 2026-12-23): work lands there, not on `main`. `dev` is unprotected. `main` holds only the initial design commit until the operator says otherwise.

## On the robot (`src/reachy_robot`)

Copied to `~/lumen-reachy` on the Pi and run with Pollen's apps environment (`PYTHONPATH=src /venvs/apps_venv/bin/python -m ...`):

* `reachy_robot.check --detector URL`: look, listen, report. Sends no movement.
* `reachy_robot.steptest body`: the first movement, run by the operator (docs/step-test.md).
* `reachy_robot --detector URL`: the bridge with the real motors. Refuses unless the motors are on and the posture is neutral.

### Trying it on the robot (`reachy_robot.console`)
`python -m reachy_robot.console --detector http://HOST:8765` on the robot wakes the head, takes typed commands (`find cup`, `find all chair`,
`point cup`, `list`, `stop`, `reset`, `quit`) and puts the head to sleep on the way out. `python -m reachy_robot` is the same machinery behind the
bridge, for a host. Both take `--noise-stop` for debugging.
