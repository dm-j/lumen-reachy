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
python -m pytest        # 41 tests, including adversarial fuzzing of every hard limit
```

### What is NOT proven yet
* The limits are test values. Nothing has run against the daemon's simulator (`--sim`) or the robot.
* The combined-workspace check is only exercised with a toy circle.
* Mutation checks (breaking the governor on purpose) show the jerk limit, the stopping margin (via `tighten`), and the stale-input stop are caught by the tests. The velocity-cap shaping in the acceleration bound is not shown to be necessary by these tests: it is kept as defence in depth.

## Branches
`dev` is the merge target for now (operator, 2026-12-23): work lands there, not on `main`. `dev` is unprotected. `main` holds only the initial design commit until the operator says otherwise.
