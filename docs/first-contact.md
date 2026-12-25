# Robot day: first contact (read before touching the robot)

Written 2026-12-23. Everything up to the end of section 2 is **read-only**. Sections 3 onward move the robot and each needs the operator present, hand near the power button,
and a go-ahead for that step. Rules: `docs/reachy.md` S1-S11. Stepped limit test: `docs/step-test.md`.

## 1. Look, don't touch (from the operator's PC; GET requests only)

Use the robot's tailnet name. Record every answer in `notes/first-contact-<date>.md` (the findings go to Claude).

| Question | Command | Why it matters |
|---|---|---|
| Daemon version, mode, is it running | `curl -s http://<robot>:8000/api/daemon/status` | Our simulator checks were against SDK 1.16.0. A different version means the IK and limits evidence must be re-read. |
| Camera intrinsics | `curl -s http://<robot>:8000/api/camera/specs` | Needed to turn a pixel into a head angle. |
| Present pose, antennas, body | `.../api/state/present_head_pose`, `.../present_antenna_joint_positions`, `.../present_body_yaw` | **The robot's resting pose.** The governor refuses a start outside its profile (antennas read about 175 degrees asleep). |
| Is the API open to the tailnet (it should not be, later) | the fact that the above worked from the PC | Confirms S1 is a real fix, not a theory. |
| Mic direction | `.../api/state/doa` | Whether speech detection is exposed. |

Do **not** call `wake_up`, `set_target`, `goto`, any `move` or `motors` endpoint, or open the `ws/raw` socket. Nothing in this section may change the robot.

## 2. Things to find out on the Pi (needs ssh to the robot; read-only)

* `reachy-mini` package version, Python version, free disk and RAM, CPU temperature.
* How the daemon is started (service unit and arguments): where `--fastapi-host` would be set to loopback (S1) and what restarts it.
* Whether `tailscale` runs on the Pi and whether `tailscale serve` is available (the bridge's only door).
* Whether the microphone can be read by a second program while the daemon runs (the noise stop needs it): the SDK's media API, not a guess.
* Does the SDK's `media.get_frame_jpeg()` work with the daemon running, and at what frame rate.

## 3. First move (operator present; one step at a time)

1. Power on with the head and antennas free to move, a hand on the power button, nothing within reach of the head.
2. Run `tools/sim_run.py` style checks against the real daemon **only through the governor**, `first_run` profile, loopback, sign check first (5 degrees on one axis, ask the operator to confirm the direction and that the unit is right), then each axis, then the 20 s streaming run. `automatic_body_yaw` OFF. The governor is given the clearance table. Before wide moves: approach a pose the table puts at 3 mm, slowly, and see how much room the real head has. The body turn is moved last, on its own, watching the cables. For body and head alike the test is the same: the operator watches and makes a loud noise on, or just before, contact; note the pose each time.
3. The noise stop must be calibrated and tested before any wide move: clap, see it stop and latch, `reset`, see it stay still.
4. Only then `docs/step-test.md`: each step to the next limit is approved by a keypress; any hardware error stops the test.
5. Results go into the limits file's evidence block as **measured**, and `padded` is accepted, tightened or loosened only by the operator.

## 4. What is ready in this repo today

Governor and limits, self-collision table, look-here planner, world memory, noise stop, attention controller, wake engine, protocol core (`reachy_bridge`), simulator harness. **Not written yet:** the socket transport, the real-robot adapter
(daemon HTTP and the camera and mic), the detector, STT and TTS, the host channel adapter and the shim tools. Each needs something only the robot can tell us (section 2), which is the point of today.

## 5. Stop conditions for the whole day

A motor error, an unexpected movement, a smell, a noise, an antenna that does not stop where expected, or the operator's unease: **stop, power off, write down what happened.** The day ends well if we learn the truth, not if we finish the list.
