import json
import pytest
from reachy_bridge import Bridge, BridgeConfig


class FakeBody:
    def __init__(self):
        self.ready, self.why = True, ""
        self.calls = []
        self.look_result = 1
        self.at_rest = True

    def _c(self, *a):
        self.calls.append(a)

    def look(self, track_id, capture): self._c("look", track_id, capture); return self.look_result
    def expression(self, name): self._c("expression", name); return True
    def find(self, id_, what, find_all): self._c("find", what, find_all)
    def point(self, id_, what, az, el): self._c("point", what, az, el)
    def poll(self): return []
    def attend(self, mode): self._c("attend", mode)
    def say(self, text, voice, interrupt): self._c("say", text); return True
    def get_frame(self, kind, track_id, max_px): self._c("get_frame", kind, track_id, max_px); return True
    def set_mute(self, mic, speaker): self._c("mute", mic, speaker)
    def halt(self): self._c("halt")
    def hold(self): self._c("hold")
    def release_hold(self): self._c("release")
    def reset(self): self._c("reset"); return self.at_rest
    def status(self): return {"mode": "idle", "guard_events": 0, "clock": 12.0}
    def caps(self): return {"expressions": ["nod", "shake"], "voices": []}

    def n(self, name): return sum(1 for c in self.calls if c[0] == name)


def mk(**kw):
    b = FakeBody()
    br = Bridge(b, BridgeConfig(**kw), 0.0)
    return b, br


def greeted(**kw):
    b, br = mk(**kw)
    r = br.on_message({"t": "hello", "v": 1}, 0.0)
    assert r[0]["t"] == "welcome"
    return b, br


def test_handshake_and_version():
    b, br = mk()
    r = br.on_message(json.dumps({"t": "hello", "v": 1}), 0)
    assert r[0]["t"] == "welcome" and r[0]["ready"] is True and r[0]["caps"]["expressions"]
    b2, br2 = mk()
    r = br2.on_message({"t": "hello", "v": 2}, 0)
    assert r == [{"t": "error", "code": "version", "max": 1}] and br2.should_close


def test_nothing_before_hello():
    b, br = mk()
    r = br.on_message({"t": "look", "id": "a", "track_id": 1}, 0)
    assert r[0]["code"] == "no_hello" and b.calls == []


def test_not_ready_robot_welcomes_but_refuses_motion():
    b, br = mk()
    b.ready, b.why = False, "pose_out_of_range"
    w = br.on_message({"t": "hello", "v": 1}, 0)[0]
    assert w["ready"] is False and w["why"] == "pose_out_of_range"
    assert br.on_message({"t": "look", "id": "a", "track_id": 1}, 1)[0]["code"] == "not_ready"
    assert br.on_message({"t": "get_status", "id": "s"}, 1)[0]["t"] == "status"
    assert b.n("look") == 0


@pytest.mark.parametrize("raw", ["not json", "[]", "{}", '{"t": 5}', b"\x00\x01", '{"t":"look"}', '{"t":"look","id":""}',
                                 json.dumps({"t": "look", "id": "x" * 33}), json.dumps({"t": "look", "id": 7})])
def test_malformed_never_moves(raw):
    b, br = greeted()
    r = br.on_message(raw, 1)
    assert r[0]["t"] == "error" and b.calls == []


def test_unknown_type_is_refused():
    b, br = greeted()
    assert br.on_message({"t": "set_joint", "id": "a", "angle": 99}, 1)[0]["code"] == "unknown_type"
    assert b.calls == []


def test_five_bad_frames_in_window_close_but_spread_out_do_not():
    b, br = greeted()
    for i in range(4):
        br.on_message("junk", i)
    assert not br.should_close
    br.on_message("junk", 4)
    assert br.should_close
    b2, br2 = greeted()
    for i in range(10):
        br2.on_message("junk", i * 3)
    assert not br2.should_close


def test_oversized_frame_closes():
    b, br = greeted()
    r = br.on_message('{"t":"ping","pad":"' + "x" * 70000 + '"}', 1)
    assert r[0]["code"] == "too_big" and br.should_close


def test_look_validation_and_results():
    b, br = greeted()
    assert br.on_message({"t": "look", "id": "a", "track_id": "3"}, 1)[0]["code"] == "bad_request"
    assert br.on_message({"t": "look", "id": "b", "track_id": True}, 1)[0]["code"] == "bad_request"
    assert b.n("look") == 0
    assert br.on_message({"t": "look", "id": "c", "track_id": 3}, 1) == []
    b.look_result = "busy"
    r = br.on_message({"t": "look", "id": "d", "track_id": 3}, 2)
    assert r == [{"t": "look_done", "id": "d", "result": "busy", "frame": None}]


def test_repeated_id_acts_once_and_gets_the_same_answer():
    b, br = greeted()
    b.look_result = "busy"
    r1 = br.on_message({"t": "look", "id": "a", "track_id": 3}, 1)
    r2 = br.on_message({"t": "look", "id": "a", "track_id": 3}, 2)
    assert r1 == r2 and b.n("look") == 1
    br.on_message({"t": "stop", "id": "s"}, 3)
    br.on_message({"t": "stop", "id": "s"}, 4)
    assert b.n("halt") == 1


def test_dedupe_memory_is_bounded():
    b, br = greeted(dedupe_size=4)
    for i in range(10):
        br.on_message({"t": "say", "id": f"i{i}", "text": "hi"}, i * 0.1)
    assert len(br._seen) == 4


def test_stop_latches_and_blocks_motion_but_not_speech_or_status():
    b, br = greeted()
    r = br.on_message({"t": "stop", "id": "s"}, 1)
    assert r[0]["t"] == "stopped" and r[0]["latched"] and b.n("halt") == 1
    for m in ({"t": "look", "id": "a", "track_id": 1}, {"t": "expression", "id": "b", "name": "nod"}, {"t": "attend", "id": "c", "mode": "auto"}):
        assert br.on_message(m, 2)[0]["code"] == "latched"
    assert b.n("look") == b.n("expression") == b.n("attend") == 0
    assert br.on_message({"t": "say", "id": "d", "text": "hello"}, 2) == []
    assert br.on_message({"t": "get_status", "id": "e"}, 2)[0]["latched"] is True


def test_reset_only_when_at_rest_and_resumes_nothing():
    b, br = greeted()
    br.on_message({"t": "stop", "id": "s"}, 1)
    b.at_rest = False
    assert br.on_message({"t": "reset", "id": "r1"}, 2)[0]["code"] == "not_at_rest"
    assert br.latched
    b.at_rest = True
    r = br.on_message({"t": "reset", "id": "r2"}, 3)
    assert r[0]["t"] == "status" and r[0]["latched"] is False
    assert b.n("look") == 0  # nothing was resumed
    b.ready = False
    br.on_message({"t": "stop", "id": "s2"}, 4)
    assert br.on_message({"t": "reset", "id": "r3"}, 5)[0]["code"] == "not_ready"


def test_silence_holds_then_latches_each_reported_once():
    b, br = greeted(hb_timeout_s=3, silence_stop_s=30)
    assert br.tick(2.9) == []
    assert br.tick(3.1) == [{"t": "stopped", "reason": "silence", "latched": False}]
    assert br.tick(10) == [] and b.n("hold") == 1
    out = br.tick(31)
    assert out == [{"t": "stopped", "reason": "silence", "latched": True}] and br.latched and b.n("halt") == 1
    assert br.tick(100) == []


def test_pings_keep_it_alive_and_fresh_intent_ends_a_hold():
    b, br = greeted(hb_timeout_s=3)
    for t in (2, 4, 6, 8):
        br.on_message({"t": "ping", "n": t}, t)
        assert br.tick(t + 1) == []
    assert br.tick(12) != [] and br.held
    br.on_message({"t": "ping", "n": 1}, 13)
    assert br.held                                      # a heartbeat alone does not resume motion
    br.on_message({"t": "look", "id": "a", "track_id": 1}, 14)
    assert not br.held and b.n("release") == 1


def test_robot_side_stop_latches_and_is_reported():
    b, br = greeted()
    assert br.note_stopped("noise") == [{"t": "stopped", "reason": "noise", "latched": True}]
    assert br.on_message({"t": "look", "id": "a", "track_id": 1}, 1)[0]["code"] == "latched"


def test_expression_must_be_in_caps():
    b, br = greeted()
    assert br.on_message({"t": "expression", "id": "a", "name": "backflip"}, 1)[0]["code"] == "bad_request"
    assert br.on_message({"t": "expression", "id": "b", "name": "nod"}, 1) == []
    assert b.n("expression") == 1


def test_say_and_frame_bounds():
    b, br = greeted()
    assert br.on_message({"t": "say", "id": "a", "text": "  "}, 1)[0]["code"] == "bad_request"
    assert br.on_message({"t": "say", "id": "b", "text": "x" * 1001}, 1)[0]["code"] == "bad_request"
    assert br.on_message({"t": "get_frame", "id": "c", "kind": "crop"}, 1)[0]["code"] == "bad_request"
    assert br.on_message({"t": "get_frame", "id": "d", "kind": "scene", "max_px": 0}, 1)[0]["code"] == "bad_request"
    assert br.on_message({"t": "get_frame", "id": "e", "kind": "scene", "max_px": 99999}, 1) == []
    assert b.calls[-1] == ("get_frame", "scene", None, 1024)


def test_config_validation():
    with pytest.raises(ValueError):
        BridgeConfig(hb_timeout_s=30, silence_stop_s=3)
