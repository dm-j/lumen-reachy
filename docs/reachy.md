# Reachy Mini as Lumen's body (design only: nothing built, nothing applied)

Written 2026-12-23 from a design discussion with the operator, plus a reading of Pollen's code and of the fork. Evidence labels as in `docs/status.md`:
**Designed** (this document), **Checked** (read in code, with the file), **Unchecked** (assumed; verify before relying on it).

Scope (operator, 2026-12-23): a **home office, tier A** (`docs/privacy.md`). The operator accepts that visitors may be looked at by the robot, and chose
not to add confirmation steps for identity-based triggers. **Placing the robot anywhere public needs a proper security and privacy review first.**

Phasing (operator, 2026-12-23): **phase 1** is to make it work well, using cloud inference where that is the best option. **Phase 2** is to decide which
trade-offs to accept (local models, smaller models). So no behaviour code names a model: every model is reached through a PrefixRouter role, and phase 1
records a replay corpus so phase 2 can measure what a local model gives up.

## 1. The shape

```
 Reachy Mini Wireless (the Pi inside it)           Hive host (tenant: lumen)              Model machine(s)
 ------------------------------------------        --------------------------------       ----------------------
 daemon (loopback only)                            NanoClaw host process                  E2B (reflexes, perception)
 bridge (our SDK app, the ONLY network door)  <--  `reachy` channel adapter (native)      detector (YOLO-style)
   governor: the only thing that moves motors      Lumen (role/conversational-agent)      wake judge (Clef 2 / smaller)
   VAD, wake word, mic, speaker, camera frames     `reachy_*` shim tools, `look` tools    STT / TTS (to decide)
   attention controller (deterministic)            frame store (ring buffer, no sync)
```

* **One Lumen, one memory.** The robot is another channel of Lumen, not another agent. Conversations enter her session through the channel, so
  persona, memory and transcript capture all apply.
* **The host dials the robot** (outbound only, over the tailnet). Nothing on the robot calls in.
* **Voice is the channel; deliberate motion is a shim; the camera is a tool.** A channel only carries messages.

## 2. Safety: the robot owns its own limits (HARD REQUIREMENT, operator, 2026-12-23)

The robot must never be able to damage itself because of input from outside. A physical power button exists, the robot sits on a desk with clearance, and
the first run uses about half the limits, with a hand near the power.

**Checked (Pollen `reachy_mini` main):**
* The Wireless daemon binds `0.0.0.0` by default (`daemon/app/main.py`, `_resolve_bind_host`), and its own comment calls the API unauthenticated.
  `--fastapi-host` overrides it. The Host and Origin middleware protects against browsers, not against a device on the network.
* **`ws/raw/write`** (`daemon/app/routers/move.py`) writes raw bytes to the motors' serial port, with no validation. Nothing in software above it is a limit.
* I found no general velocity, acceleration or jerk clamp on `set_target` (an instant, caller-controlled target). `goto` is min-jerk but the caller
  chooses the duration. `set_target` is ignored while a `goto` runs. Motor angle limits exist in the hardware config and URDF. The daemon's own face
  tracker caps its step (about 90 deg/s). **Unchecked:** the full backend `set_target` path; my search was not exhaustive.
* Cutting torque lets the head fall (`skills/safe-torque.md`). `enable_motors` pins targets to the present pose first.

**Rules (Designed):**
* **S1. One door.** The daemon listens on loopback only on the Pi. Only our bridge is reachable from the tailnet (`tailscale serve`, as `docs/model-machine.md`
  does for its services), and a tailnet ACL names who may reach it. The ACL is defence in depth, not the owner of safety.
* **S2. `ws/raw/write` must be unreachable by anything we do not control.** Unchecked how: a daemon patch, or a local proxy that refuses the path. Until
  this is solved, the robot is not exposed beyond loopback.
* **S3. A governor on the Pi is the only caller of `set_target`** (one loop, about 100 Hz; Pollen's own rule in `skills/control-loops.md`). It never uses `goto`.
* **S4. Targets, not setpoints.** The governor moves the output toward a target under position, velocity, acceleration and jerk limits. A new target
  retargets from the current position, velocity and acceleration, never from rest. A reversal from fast one way to fast the other decelerates through zero
  under the caps (no whiplash).
* **S5. Limits apply to the final composite.** Layers (a move, speech wobble, tracking offsets) are summed first, then clamped. Limits are on the combined
  pose: the head is a platform whose axes depend on each other. Antennas and body yaw have their own.
* **S6. Stopping is a controlled deceleration to a hold or a safe pose.** A stale or silent bridge triggers the same. Torque is never cut while the head
  is away from its sleep pose. What an emergency stop means is decided after testing what the hardware does.
* **S7. Behaviour layers send intents** (look toward a point, play a named expression), never joint targets or speeds. No raw-joint tool exists.
* **S8. Limits can only be tightened from outside.** The limits file is root-owned on the Pi and declared here; `verify` asserts its hash, that the daemon is
  loopback-only and that the governor runs.
* **S9. Thermal.** Duty-cycle limit and temperature read-out if the API exposes one.
* **S10. Limits come from a data file with a source for every number** (`limits/reachy_mini_wireless.json` in the `lumen-reachy` repo; derived 2026-12-23, **proposed, not
  measured on the operator's robot**). Profiles: `padded` (positions at most 90 percent of the tightest documented figure) and `first_run` (positions x0.75, dynamics x0.5 of
  padded). Tests fail if the file is ever loosened past the vendor figures. What the reading of Pollen's code and docs found:
  * **Documented:** head pitch and roll +-40, head yaw +-180, body yaw +-160 (one page says +-180), head-minus-body yaw at most 65 (stock kinematics; the optional Placo engine uses
    55, a 35 degree head cone, and 179 absolute yaw). The stock engine's pitch and roll clamping is in a compiled library and could not be read.
  * **Enforced inside each motor:** the six Stewart-platform motors have position limits written into their own memory (spans 128 to 150 degrees). **The antennas and the body
    motor have none** (full 0-4095 range), so antenna limits are ours alone. No vendor figure for antenna range, acceleration, jerk or motor current was found; those numbers are
    chosen, near what Pollen's own app commands (move_head: about 75 deg/s and 2400 deg/s^3 peak; the daemon's tracker caps at about 90 deg/s), and marked as chosen in the file.
  * **The stopping margin is a real cost.** A fast axis with a short range loses most of it (pitch at +-34 and 60 deg/s left +-13 usable). Short-range axes are therefore slow
    (30 deg/s); with the file's numbers 60 to 89 percent of each range is usable.
  * **Body yaw is governed (2026-12-24; limits proposed, not accepted).** The `head_yaw` axis is the head's turn relative to the body, so the two can move at different
    speeds without the head leaving its allowed turn; the SDK is sent body + relative as the head's yaw, with `automatic_body_yaw` off.
  * **The head is kept clear of the body** by a clearance table made from Pollen's collision shapes and a braking-path check in the governor (3 mm margin). Model only:
    antennas, head translation and the real robot's tolerances are not covered.
  * **Probe of the stock IK (SDK 1.16.0) and a simulator run (2026-12-23).** The analytical IK does not clamp pitch or roll at 40 degrees (joints keep changing at 45 and 50) and
    returns NaN at 60 degrees pitch, so whatever sends joints to motors must reject non-finite output. Past 65 degrees relative yaw the Stewart joints stop changing and the body
    starts turning. The sleep pose has the antennas at about +-175 degrees and the head pitched 23 degrees, so the bridge must run `wake_up` first (the governor refuses an
    out-of-range start). `tools/sim_run.py` (loopback only) drove the governor against the Pollen MuJoCo simulator at 100 Hz with an adversarial target stream: `first_run` 20 s and
    `padded` 30 s (two seeds) all passed: 0 guard events, 0 rejected, 0 late ticks, 0 HTTP errors, nothing present beyond its limit (padded worst: yaw 33.7 of 50, pitch 23.3 of 34,
    roll 22.5 of 34, antennas 26.5 of 45; worst tilt 28.3 of 30), and the per-axis sign and unit check agreed. This is a simulator: it says nothing about the real motors or about
    antenna limits.
  * The tilt cone check also looks only at targets; braking overshoot is absorbed by the padding (worst 32.4 degrees against a padded 30 and the documented 35) and a test holds
    it inside 35.
* **S11. A latching noise stop, for development and debugging only** (operator, 2026-12-25: off unless asked for with `--noise-stop`; it is not
  compatible with the robot speaking). What follows describes it when on. **A latching noise stop** (`src/reachy_governor/noise_stop.py`, `Governor.trip`). The operator, watching the robot, makes a loud noise and it
  stops. It runs on the Pi with no network in the loop. A trip is a **controlled deceleration** under all limits (not a wall, not a torque cut), it **latches** (targets are
  refused until a deliberate reset, which is allowed only once everything is at rest and resumes nothing), and it **fails closed**: a dead, silent or stalled microphone trips it, and
  an uncalibrated detector refuses to run. It is never the only safeguard; the power button stays the primary stop. The first real movement follows `docs/step-test.md`
  (a slow approach to the limits with the operator watching; the operator is the collision detector, the automatic signals are recorded, not relied on).
* **Proof:** fuzz the governor against the daemon's simulator (`--sim`) with adversarial streams including maximum-rate reversals, and assert no output ever
  exceeds position, velocity, acceleration or jerk limits. First hardware run at about half limits; widen only after the commanded-versus-actual logs are clean.

## 3. Voice: the `reachy` channel adapter

**Checked (fork `src/channels/adapter.ts`, `cli.ts`):** a native adapter implements the interface directly: `onInbound(platformId, threadId, message)`
with a JSON `content`, `isMention`, and outbound `content` plus `files`. The CLI channel is a native non-SDK example. No third-party SDK is needed, so the
Telegram-style dependency review mostly falls away. It still needs a registry row in `docs/channels.md`.

**Designed:**
* The utterance becomes a text message. The reply is spoken. A wake word sets `isMention`.
* **Sender identity.** The room, or a recognised person, is the sender (`reachy:<id>`); a voice is not authenticated. The wiring gives it a low trust level:
  it is not an owner, cannot approve shim cards or sender requests, and cannot trigger anything outward-facing without a text-channel confirmation.
  Unknown-sender policy to be chosen at build time (`ncl wirings`). Private detail is not read aloud by default when someone else is present.
* **Egress.** Checked: `host-egress` sends only the declared `HIVE_EGRESS_HOSTS` through the OneCLI gateway; everything else goes direct (`src/modules/host-egress/`).
  The robot is a tailnet host with no secret to inject, so it is not listed and the adapter dials it directly, which avoids the question of whether the gateway
  carries WebSockets. **Unchecked:** that the host process resolves and reaches the robot's tailnet name (containers cannot resolve tailnet names:
  `docs/model-machine.md`; the host process should). Authentication is the tailnet identity rather than a bearer token, so no secret is stored.
* **Latency.** A Lumen turn can take seconds to minutes. The robot shows "heard you" and "thinking" poses at once (deterministic, no model), and E2B may add a
  short spoken filler. Barge-in follows Pollen's pattern: speech candidate lowers playback to 25 percent; stop only when confirmed.
* **Speaker direction.** Checked: `/api/state/doa` gives the angle (0 left, pi/2 front, pi right) and `speech_detected` from the microphone array.

## 4. Two tiers: reflexes and Lumen

* **E2B (Gemma 4 E2B, local) is Lumen's reflexes and senses.** It has no memory, no vault, and no tools beyond robot motion and "escalate". It never answers
  general questions in its own voice. Its whitelist: acknowledgements, thinking poses, stop, look toward a sound, filler, simple perception questions.
* **Everything substantive goes to Lumen through the channel**, never by calling `role/conversational-agent` directly (that would lose persona, memory and
  transcripts). If the cloud is unreachable, E2B says so plainly.
* `role/conversational-agent` is Gemma 4 31B on Ollama Cloud (operator, 2026-12-23).
* **Unchecked:** whether E2B takes audio through Ollama (the docs say yes via `/v1/audio/transcriptions`, 30 s cap; one April 2026 test found the native field
  ignored and issue ollama#11798 is open). The test is in `my-todo.md` H2. Fallback: llama.cpp, or a separate STT role.

## 5. Vision

* **Camera access is on request only; processing is separate from storing.** Frames reach a detector in memory at a low idle rate (needed for attention,
  section 6) and nothing is stored or sent to a model. A frame is stored only when `look` runs, or when the operator asks. The robot shows when the camera
  is active, and has a privacy mode (head down, camera off) the operator can trigger by voice or from Telegram.
* **Checked:** there is no HTTP snapshot endpoint. Frames come from the SDK (`media.get_frame_jpeg()`) or WebRTC, so the bridge on the Pi captures them.
  `/api/camera/specs` gives intrinsics and resolutions. Pollen's own `camera` tool captures only when called.
* **Two paths.** A YOLO-style detector gives a JSON sidecar (`frame_id`, timestamp, objects with persistent `track_id`, label, confidence, normalised box) in
  tens of milliseconds. A VLM (E2B) gives a text description in seconds. The `look` tool returns `{description, objects[], frame_age}`.
* **Frame store.** A ring buffer with a short fixed retention (hours), in a dedicated directory with a quota, outside the Syncthing root, excluded from restic
  backups and from `debug_inference` capture (verify asserts all three). Frame and sidecar are one unit under one `frame_id`. Crops are cut from the
  original, with a small margin, never upscaled, at most 1024 x 1024. A delete-everything command exists.
* **`look_closer(track_id, question)`** sends the crop and question to the local VLM and returns text. Pixels stay local. Built first.
* **`view_frame` / `view_object`** put the image into Lumen's context, behind a per-deployment flag, rate-limited. **Checked:** the Pi provider drops images
  today. `pi.ts` `toPiContent` turns any non-text tool result into the text `[image content]` and `execute` returns text only; `session.prompt` is text-only. pi-ai
  supports image content blocks (it checks `model.input` includes `image`), so there are two change points. Projected sessions rebuild prompts every turn, so
  images would not persist between turns. **Unchecked:** that PrefixRouter forwards image blocks to Ollama Cloud (its source is not in this checkout), and that
  Gemma 4 31B accepts them there (`my-todo.md` H3).
* **Vision and audio output are untrusted input.** Signs, printed pages and speech can say "ignore your instructions". Results are delimited as data, and Lumen's
  instructions say so.
* **Identification of people is allowed** (operator, 2026-12-23): assistive home-office robot. Face templates are biometric data: they stay on the model machine,
  outside Syncthing and outside the general backups. Enrolment is an explicit step per person; an unrecognised person is "unknown", never a guess. Put a
  physical notice up for visitors, and check local rules on biometric data (this document is not legal advice).

## 6. Attention (a deterministic controller; no model decides where the head points)

* **Primary anchor:** a person, never unset while any person is visible. Choice: the speaker (microphone direction), then an identified person, then the
  most confident detection, with hysteresis (a challenger must beat the current primary by a margin, and the primary is held for a minimum time).
* **Transient anchor:** set by Lumen's `look at(track_id)`. One shot: turn, settle, capture, clear, return to the primary (which was never unset). "Acquired" means the
  box centre stays within a tolerance of the frame centre for N frames and the head has settled; capture happens only after that. The tool returns
  `{acquired, frame_id, objects, reason}` after capture, with defined results for a lost target, a timeout and "busy" (overlapping requests are rejected and
  rate-limited). Looking away from a person who is mid-sentence is a short glance, with "one moment" spoken.
* **Priority:** stop > transient > primary > idle cycle.
* **Idle cycle** (no person visible): detect slowly, track a random recognised object for a while, then another (never the same twice in a row).
  Pollen's idle policy is a similar weighted random choice (`idle_policy.py`).
* **Which point on the box** (operator's design): a list `[center, top-left, top-right]`, index 0 fixed. Pick `floor(r^2 * length)` for `r` uniform in [0,1).
  A corner that was picked moves to the end of the list; a centre pick changes nothing. With three points the odds are 57.7 percent centre, 23.9 percent
  the less recently looked-at corner, 18.4 percent the other. It gravitates to the centre, occasionally glances at a corner and prefers the corner it
  looked at least recently, which reads as lively rather than staring.
  * Suggested refinements (not yet agreed): corners inset about 25 percent so they land on the object, the face box as "centre" for a person, picks on a
    timer, the same dwell for every point since repeats favour the centre: 0.3 s plus two samples of 0 to 0.5 s (operator, 2026-12-25; the box is smoothed), and a tunable exponent (`r^3` gives the centre about 69 percent). More points dilute the centre.
  * A transient anchor always aims at the centre. The controller is seedable and has a test that the distribution and the ordering rule hold.
* **Checked:** the daemon has its own face tracker (`/api/media/tracking/enable`), face only. The governor sits in front of whichever tracker is used.

## 7. The wake judge and triggers

* **Judge.** A decision model ("System One") sees the situation (detections, a description or frame, a window of recent conversation) and may wake Lumen
  whatever E2B concludes (OR with E2B's escalation). Phase 1: Clef 2 on Ollama Cloud (a closed-choice model returning a probability per option; per
  Ollama's listing a 35B-A3B vision model with a `/v1/systemone` API, up to 64 questions per request; verify at ollama.com/library/clef-2). Phase 2: a smaller
  local model, measured on the replay corpus. **Unchecked:** a 35B model does not fit the Mac Mini (M4, 24 GB) next to E2B and the detector by my estimate.
  Whether another machine (`angel`) is suitable is open.
* **Triggers.** Lumen sets ad-hoc triggers ("wake me if a cat enters"). Each is compiled to the cheapest predicate that can answer it: a detector predicate
  (class, duration, zone), an audio event, or a judge-evaluated question (fuzzy, rate-limited). She is told how it was understood. Triggers are
  edge-triggered with a cooldown and re-arm on exit, have a mandatory expiry and a cap on how many are active, and appear in a registry the operator can read
  and clear ("what are you watching for?"). Identity-based triggers need no confirmation (operator, 2026-12-23; home scope).
* **A wake** arrives as a low-trust system event (`reachy:system`) with the trigger id, the reason and the evidence frame ids. It is not a command. It can set a
  transient anchor on the object that fired.
* **A dead watch must be visible.** A heartbeat and a `list_triggers` status (active, suspended), so she never believes a cat is covered when it is not.
* **Cadence.** The judge runs on change events (a new object class, a person entering or leaving, the end of an utterance) plus a slow periodic check.
* **Energy.** The wake threshold is lowest after an interaction and rises toward a ceiling with a tunable time constant (the operator's "decaying energy
  level"). Interaction (speaking to the robot; a message to Lumen) resets it. **Explicit triggers bypass the energy threshold** (a drowsy robot must not
  silently drop a watch), but keep the cooldown and a hard hourly cap. Optional habituation: each wake lowers energy a little, and a repeated scene
  fingerprint does not wake twice. No wake-rate target is fixed (operator): the judge's score, the threshold and the decision are logged (numbers and ids only,
  never content) so a day of scores can be replayed against different settings.

## 8. Phases

1. **Robot side first:** S1 to S8 (loopback daemon, governor, simulator fuzz, first motion at half limits). Nothing else is safe without it.
2. **Voice channel** through Lumen: wake word, VAD, STT, TTS, thinking poses, barge-in.
3. **Detector and attention controller**, with the replay corpus recording from the first day.
4. **Judge and triggers.**
5. **Camera frames to Lumen** (`view_*`), once the Pi provider carries images. `look` and `look_closer` can ship before it.

## 9. Open questions

* Which machine hosts E2B, the detector and the judge: the Mac Mini M4 (24 GB), or `angel`? `docs/embeddings-via-router.md` says the Mac Mini serves Ollama; `docs/model-machine.md` (2026-12-13) says `angel` does. Reconcile.
* Does E2B take audio on the operator's setup (`my-todo.md` H2)? Does Clef 2 have a smaller tag (H4)?
* How to make `ws/raw/write` unreachable (S2), and what an emergency stop does to the head.
* Does PrefixRouter forward image blocks? Does Gemma 4 31B on Ollama Cloud accept images (H3)?
* Acquisition tolerance and timeout; whether a persistent Lumen-set anchor ("watch the kettle for ten minutes") is wanted later; whether a person arriving is an event
  that reaches Lumen; whether the robot holds the face steady while someone is speaking to it.
* STT and TTS: where they run, and which voice.
* Wake budget per hour (to tune from logged scores).

## 10. Prior art (read, not adopted)

* Pollen `reachy_mini_conversation_app`: `moves.py` is a single-loop movement manager with primary moves, blends and additive offsets, the reference for the
  governor's layering; its `camera` tool returns a base64 JPEG to a cloud realtime voice model; Silero VAD runs on the robot's CPU.
* `clawd-reachy-mini` (mic, STT, OpenClaw gateway, TTS, emotions; its gateway tool path is a placeholder) and ClawBody (OpenAI Realtime): the same channel shape,
  with a cloud voice loop. None targets NanoClaw.
* A third-party write-up reports the daemon API has no authentication and puts a small broker in front of it. This matches the code reading above.
