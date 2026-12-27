# Bridge protocol (host `reachy` channel adapter <-> Pi bridge)

Status: **Designed, 2026-12-23. Nothing implements it yet.** Version `1`. Companion to `docs/reachy.md` (safety rules S1-S11, attention, triggers).
The bridge is the only network door on the robot; this document is its whole surface.

## 1. Transport and identity

* One WebSocket, `wss://<robot>.<tailnet>.ts.net/bridge/v1`, published by `tailscale serve` from the Pi (the bridge itself listens on loopback). The Pollen daemon
  also listens on loopback only (S1), on a different port. **There is no second door and no HTTP control API.**
* **The host dials the robot.** The robot never calls out to the host.
* Identity: the bridge reads the tailnet identity headers that `tailscale serve` adds (`Tailscale-User-Login`, plus the node name) and accepts only the one
  node and login in its config. A tailnet ACL allows the host to reach the port; that is defence in depth, not the owner of safety. No shared secret exists, so none
  is stored anywhere. (Unchecked: that these headers are present on a WebSocket upgrade through `serve`. Test before relying on it; the fallback is the bridge asking
  `tailscale whois` for the peer address.)
* One host connection at a time. A second connection is refused while the first is alive; a connection that stops answering pings is dropped after 5 s and the
  next one is accepted.
* Text frames are JSON, one object per frame. Binary frames carry audio and images (section 6). Maximum text frame 64 KiB; a larger one closes the socket.
* Every JSON message has `"t"` (type), `"v"` (protocol version, handshake only) and, where it asks for something, `"id"` (a host-chosen string up to 32 characters,
  echoed in the answer). Unknown `t`: ignored if from the robot, answered with `error` `unknown_type` if from the host. Unknown fields are ignored. Missing or
  badly typed fields: `error` `bad_request`; nothing moves.

## 2. Principles

1. **The host sends intents. The robot decides.** No message carries a joint angle, a motor speed, a torque or an angle limit. The robot may refuse any intent.
2. **Every state-changing message is idempotent or has an `id`.** A repeat after a reconnect must not do it twice.
3. **Silence is a stop.** If no message from the host arrives for `hb_timeout_s` (default 3), the bridge holds the head (S6) and says so; it resumes only when the
   host sends a fresh intent. Heartbeats count.
4. **Nothing in these messages grants authority** over anything on the Pi except what the message names.
5. **Content from the robot is untrusted input** (audio transcripts, image text, names). The host treats it as data, never as instructions.

## 3. Handshake and liveness

```
host -> robot   {"t":"hello","v":1,"host":"<node name>","want":["audio","state","frames_on_request"]}
robot -> host   {"t":"welcome","v":1,"robot":"<name>","caps":{...},"limits_sha256":"<hex>","profile":"padded",
                 "bridge":"<version>","clock":<robot monotonic seconds>}
```

* Version mismatch: `{"t":"error","code":"version","max":1}` and close.
* `limits_sha256` is the hash of the limits file the governor loaded. `verify` on the host compares it with the declared one and fails the check if it differs.
  The robot reports; it does not accept a new file from the host (S8).
* **Startup order on the robot, before `welcome` is sent:** daemon healthy and loopback-only, `wake_up` finished, present pose read and inside the loaded
  profile (the governor refuses an out-of-range start), microphone calibrated for the noise stop when it is in use. If any step fails the bridge answers `welcome` with
  `"ready":false,"why":"<code>"` and accepts only `status`, `stop` and `ping`.
* Both sides send `{"t":"ping","n":<int>}` at least every 1 s; the other answers `{"t":"pong","n":<same>}`. The host's pings are its heartbeat for principle 3.
* Clocks: durations are relative (`ttl_s`, `after_s`). Timestamps are the sender's monotonic seconds and are never compared across machines.

## 4. Robot -> host

| `t` | Fields | Meaning |
|---|---|---|
| `utterance` | `id`, `text`, `lang`, `conf` (0-1), `speaker` (`track_id` or null), `identity` (name or null), `id_conf` | One finished piece of speech heard, after VAD and STT. Becomes an inbound message on the channel. |
| `state` | `seq`, `mode` (`idle`/`tracking`/`looking`/`speaking`/`held`/`tripped`), `gaze` (`{az,el}` degrees, head frame), `tracks` (list of `{track_id, kind, conf, identity?, box:[x0,y0,x1,y1]}` normalised 0-1), `doa` (degrees or null), `speech` (bool), `temp_c` | Sent at most 5 per second and on every change of `mode`. Numbers and ids only; no image. |
| `signal` | `name` (`person_seen`, `person_left`, `identity_seen`, `object_seen`, `loud_noise`, ...), `track_id`, `conf` | Cheap detector events the host's trigger engine uses as predicates. |
| `look_done` | `id`, `result` (`ok`/`halted`/`busy`/`rate_limited`/`unknown_track`/`timeout`), `frame` (a `frame_id` or null) | Answer to `look`. The frame itself is sent separately (section 6). |
| `find_done` | `id`, `what`, `result` (`found`/`swept`/`not_found`/`stopped`/`blind`/`superseded`), `matches` (list of `{text, az, el, seen_now}`) | Answer to `find`, when the search ends (up to about 40 s). |
| `point_done` | `id`, `result` (`centred`/`in_view`/`out_of_reach`/`unknown`/`stopped`/`superseded`), `text` | Answer to `point`. |
| `speech_done` | `id`, `result` (`done`/`interrupted`/`refused`) | Answer to `say`. |
| `stopped` | `reason` (`host_stop`, `noise`, `silence`, `mic_dead`, `hardware_error`, `power`), `latched` (bool) | The robot stopped. Always sent, never rate limited. See section 8. |
| `status` | answer to `get_status` (section 7) | |
| `error` | `code`, `id` (if any), `detail` (short, no secrets) | |
| `pong` | `n` | |

`utterance` is the only robot message that carries words. If the robot is `held` or `tripped` it still reports `utterance`s (hearing is not motion) unless
`mic_dead`.

## 5. Host -> robot

| `t` | Fields | Effect |
|---|---|---|
| `say` | `id`, `text` (up to 1000 chars), `voice` (a name from `caps.voices`, optional), `interrupt` (bool, default false) | Speak. Speech wobble is added by the robot below the governor. Refused (`speech_done` `refused`) while the speaker is muted. |
| `look` | `id`, `track_id` (or `target`: `{"box":[...]}` in the last frame), `capture` (bool, default true) | Sets the **transient anchor** (reachy.md section 6). The robot turns, settles, captures, clears the anchor and returns to the primary. One at a time; at most 1 per `look_min_gap_s` (default 2). |
| `find` | `id`, `what` (a kind of thing or a person's name, up to 64 chars), `all` (bool) | Search: the present view, where it was last seen, then two passes, stopping to take pictures (`reachy_governor.search`). Stops at the first sighting unless `all`. A newer `find` or `point` supersedes it. |
| `point` | `id`, and either `what` (remembered) or `az`, `el` (degrees from the base, left and up positive) | Turn to it. No capture. |
| `expression` | `id`, `name` (from `caps.expressions`), | A named, robot-defined gesture. The robot decides how; limits still apply. |
| `attend` | `id`, `mode` (`auto`/`hold`) | `hold` stops attention moves and keeps the head where it is (still governed). `auto` is the default. |
| `get_frame` | `id`, `kind` (`scene`/`crop`), `track_id` (for `crop`), `max_px` (clamped to 1024) | Capture on request. Counts towards the frame ring buffer (section 6). |
| `watch` | `id`, `signals` (list of signal names to send) | Subscribes. Default is none except `loud_noise`. |
| `stop` | `id` | Controlled stop: the governor decelerates to a hold and **latches** (S6, S11). |
| `reset` | `id` | Clears a latched stop. Refused unless the robot is at rest and `ready`. Resumes nothing; the host must send a fresh intent. |
| `get_status` | `id` | |
| `set_mute` | `id`, `mic` (bool), `speaker` (bool) | The robot honours it at once and reports it in `state`. |
| `ping` | `n` | |

Deliberately absent: any pose, joint, speed, torque, limit, profile or file message; any message that runs code; any message that reads the daemon's raw API.
`look`, `find`, `point` and `expression` are the only motion intents, and attention is the robot's own business.

## 6. Binary frames: audio and images

Binary frames start with a 12-byte header: `magic "RB"`, `kind` (u8: 1 mic audio, 2 speaker audio, 3 jpeg), `flags` (u8), `seq` (u32 LE), `len` (u32 LE), then
`len` bytes. Anything not matching is dropped and counted.

* **Mic audio is not streamed by default.** The robot runs VAD and wake word on the Pi and sends `utterance` text if STT runs on the Pi, or one audio clip (kind 1,
  16 kHz mono 16-bit, at most 30 s) per utterance if STT runs on a model machine (**open: where STT lives**, reachy.md section 9). The host asks for clips with `want`.
* **Speaker audio (kind 2)** is used only if TTS runs off the Pi: 24 kHz mono 16-bit chunks, with `say`'s `id` in `flags`-selected metadata sent as a JSON frame
  just before. Playback starts after a short buffer; a `stop` or `say` with `interrupt` clears it.
* **Images (kind 3)** are sent only in answer to `look` (when `capture` is true) or `get_frame`, preceded by a JSON `{"t":"frame","frame_id","id","kind","w","h","track_id"}`.
  JPEG, longest side at most 1024 px. The bridge never sends frames unasked, and keeps nothing: **the host owns the frame ring buffer** (outside Syncthing, restic
  and inference capture; reachy.md section 5). Idle detection runs on frames in the robot's memory only and they are dropped.
* Frames and clips are untrusted input. Text recognised inside an image is data.

## 7. Status and capabilities

`caps`: `voices`, `expressions`, `max_frame_px`, `audio` (what the robot can do on the Pi: `vad`, `wake_word`, `stt`, `tts`), `signals` (names it can raise).
`status`: `ready`, `why`, `mode`, `latched`, `limits_sha256`, `profile`, `guard_events` (**must be 0**), `rejected`, `late_ticks`, `noise_stop` (`ok`/`dead`/`uncalibrated`/`absent`),
`mic_muted`, `speaker_muted`, `temp_c`, `uptime_s`, `bridge`. The host's `verify` fails on `guard_events > 0`. The noise stop is a debugging safeguard and normally `absent`.

## 8. Stopping

* **Order of authority:** physical power button > noise stop > `stop` from the host > the governor's own limits > everything else. The first three stop motion; the
  last is always on.
* The robot **latches** after any stop. A latched robot ignores motion intents (`look`, `expression`, `attend`) with `error` `latched`; hearing and speech continue.
* `stop` and the noise stop decelerate under the same limits as any move (no whiplash). Torque stays on. A `hardware_error` (a motor reports a fault) also stops
  and latches, and `reset` is refused until the fault clears.
* **Silence** (no host message for `hb_timeout_s`) is a hold that does not latch: fresh host traffic resumes it. If the host stays silent for `silence_stop_s`
  (default 30) the bridge latches as well, because nobody is watching.
* Any stop is reported once per cause with `stopped`; the host surfaces it to Lumen as a channel notice and to the operator as an alert.

## 9. Failure behaviour

| Situation | Robot | Host |
|---|---|---|
| Connection drops | Hold, then latch after `silence_stop_s`. Keeps listening and logging locally only if the operator enabled it (default off). | Reconnect with backoff (1 s doubling to 30 s), repeat `hello`. Does not replay motion intents. |
| Host sends garbage | `error`, nothing moves. 5 bad frames in 10 s: close the socket. | Treat as a bug. |
| Daemon unhealthy | `ready:false`, hold. | Alert. |
| `NaN` or out-of-range joint solution from IK | Rejected inside the bridge; counted in `rejected`; the target is not used. | Nothing; visible in `status`. |
| Bridge restarts | Runs the startup order again, including `wake_up`; starts latched until the host sends `reset`. | Sees a new `welcome`; sends `reset` only if the operator is happy (a setting). |

## 10. Host side: how it maps into NanoClaw

* A **native channel adapter** (`src/channels/reachy.ts`, not the Chat SDK bridge): `utterance` becomes an inbound message with the speaker as sender and the room as a
  single chat; outbound text from Lumen becomes `say`. It dials the robot directly: the robot is a tailnet host with no secret, so it stays out of `HIVE_EGRESS_HOSTS`.
  New registry row in `docs/channels.md`; installed through the `hive-add-channel` procedure, not by hand.
* `look`, `get_frame`, `expression`, `stop` and the trigger tools are **shim tools** (`hive-add-shim`), not channel messages. Frames reach Lumen as image attachments,
  which needs the Pi provider's image support.
* The wake engine (`src/reachy_wake`) runs on the host or the model machine, fed by `signal`, `state` and judge scores, and decides when Lumen is woken
  (reachy.md section 7). The attention controller and governor run on the **Pi**, never on the host.

## 11. Tests this spec implies (before any real robot)

1. A fake host that sends every message type, valid and malformed, against the bridge running on the simulator: nothing moves on malformed input; `guard_events` stays 0.
2. Kill the host mid-move: hold within `hb_timeout_s`, latch after `silence_stop_s`.
3. `stop` during a reversal: velocity passes through zero under the caps.
4. A replayed `look` with the same `id` does not turn twice.
5. A second host connecting is refused while the first is alive.
6. The message table above is compared mechanically with the handler table: a message the code accepts that this file does not list fails the test.

## 12. Open

* Where STT and TTS run (decides which audio frames exist).
* Whether the headers in section 1 survive the WebSocket upgrade under `tailscale serve`.
* Whether a person arriving is an event to Lumen, and whether the face holds still while someone speaks (reachy.md section 9).
* The exact `silence_stop_s`, `look_min_gap_s` and `hb_timeout_s`, to tune on the simulator first.

## Following (the primary anchor)

Looking at a person (`point` at a person, or a `find` for one that finds them) makes them the anchor: the robot keeps facing them. Looking at anything else is a glance: it looks, waits `HOME_AFTER_S` (3 s), and returns to the anchor, or to the front if there is none. An expression returns to the anchor at once. Another person replaces the anchor.

Let go: `point` with `what` = `forward` (or `ahead`, `front`, `neutral`, `nobody`), or with `az` 0 and `el` 0. `stop` and a hold also let go (`stop` also latches, as before).

Following is by place, not by face: the person nearest the last bearing, within 25 degrees; after 3 s out of sight, a sole person in view. No pictures are kept for it, and two people who cross can be swapped.

## Finding

`find` with `what` = `everything` (or `anything`, `all`, `things`) sweeps the whole range and lists one of each kind seen, the surest first. When looking for a person and a picture cuts their head off, the search takes another look tipped up.

`labels` (`add`, `remove`: up to 10 words each; both empty just lists) changes the detector's custom labels; `labels_done` answers with the list. A new word is found once the detector has rebuilt its model, under a minute.

## Pictures on request

`picture` (`what`, or `az` and `el`, all optional) is how the agent sees. With a thing or a direction the robot first turns there (a person becomes the anchor, as with `point`), then answers `picture` with the first sharp frame taken after arriving: `data` (base64 JPEG, as taken) and `text`, which gives the thing's box as fractions, or says it was not recognised there now. With neither, the latest view (no older than 10 s). If the robot is stopped it does not move and answers from the frame the thing was last seen in. One answer per request. Pictures do not depend on the detector: if it has not answered 1.5 s after arriving, the picture goes without saying where the thing is in it.

## Resting

`rest {id}` (a movement intent): the head is straightened, turned forward and bowed, the antennas folded back, and the camera stops taking
pictures; the held pictures are dropped. Answered by `rest_done {id, result}` with `done`, `out_of_reach`, `stopped` or `superseded`.
The next `find`, `point`, `picture` or `expression` first does Pollen's wake-up move (silent, at our speeds), then what was asked. Motors stay on.

After 10 minutes with no `find`, `point`, `picture`, `expression`, `labels` or `rest`, the robot rests by itself, with no message. A stopped
(latched) robot stays as it is.
