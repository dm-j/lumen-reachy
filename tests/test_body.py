import asyncio
import json

import pytest

from reachy_bridge import Bridge, BridgeConfig
from reachy_bridge.sim import make_body, serve


class Rig:
    def __init__(self):
        self.said = []
        self.body, self.dt = make_body(say=self.said.append)
        self.bridge = Bridge(self.body, BridgeConfig(), 0.0)
        self.now = 0.0
        self.send({"t": "hello", "v": 1})

    def send(self, m):
        return self.bridge.on_message(m, self.now)

    def run(self, seconds, until=None):
        out = []
        for i in range(int(seconds / self.dt)):
            self.now += self.dt
            self.body.step(self.now)
            if i % 100 == 0:
                out += self.send({"t": "ping", "n": i})
            out += self.bridge.tick(self.now)
            if until and any(m["t"] == until for m in out):
                break
        return out


def done(out, kind):
    [m] = [m for m in out if m["t"] == kind]
    return m


def test_find_answers_when_the_search_ends_and_memory_serves_point():
    r = Rig()
    assert r.send({"t": "find", "id": "f", "what": "Alex"}) == []
    got = done(r.run(60, "find_done"), "find_done")
    assert got["result"] == "found" and got["matches"][0]["az"] == pytest.approx(-70, abs=4) and "Alex" in got["matches"][0]["text"]
    r.send({"t": "point", "id": "p", "what": "monitor"})  # seen in passing
    assert done(r.run(30, "point_done"), "point_done")["result"] == "centred"
    r.send({"t": "point", "id": "q", "what": "giraffe"})
    assert done(r.run(5, "point_done"), "point_done")["result"] == "unknown"
    r.send({"t": "point", "id": "r", "az": 80, "el": 0})
    assert done(r.run(30, "point_done"), "point_done")["result"] == "centred"


def test_the_last_request_wins_and_a_stop_stops():
    r = Rig()
    r.send({"t": "find", "id": "a", "what": "giraffe"})
    r.run(3)
    r.send({"t": "find", "id": "b", "what": "giraffe"})
    assert done(r.run(3, "find_done"), "find_done") == {"t": "find_done", "id": "a", "what": "giraffe", "result": "superseded", "matches": []}
    r.send({"t": "stop", "id": "s"})
    assert done(r.run(3, "find_done"), "find_done")["result"] == "stopped"
    r.run(2)  # the body coasts a few degrees as it slows
    before = dict(r.body.governor.positions)
    r.run(3)
    assert r.body.governor.positions == pytest.approx(before, abs=0.01)
    assert r.send({"t": "find", "id": "c", "what": "cup"})[0]["code"] == "latched"
    assert r.send({"t": "reset", "id": "z"})[0]["latched"] is False


def test_a_silent_host_stops_the_search_for_good():
    r = Rig()
    r.send({"t": "find", "id": "a", "what": "giraffe"})
    r.run(2)
    out = []
    for _ in range(600):
        r.now += r.dt
        r.body.step(r.now)
        out += r.bridge.tick(r.now)
    assert done(out, "find_done")["result"] == "stopped"
    at = dict(r.body.governor.positions)
    for _ in range(300):
        r.now += r.dt
        r.body.step(r.now)
    assert r.body.governor.positions == pytest.approx(at, abs=0.02)


@pytest.mark.parametrize("m", [{"t": "find", "id": "a"}, {"t": "find", "id": "b", "what": "x" * 65}, {"t": "point", "id": "c"},
                               {"t": "point", "id": "d", "az": 200}, {"t": "point", "id": "e", "az": float("nan")},
                               {"t": "point", "id": "f", "what": "cup", "az": 3}])
def test_bad_requests_move_nothing(m):
    r = Rig()
    assert r.send(m)[0]["code"] == "bad_request"
    assert r.body.status()["mode"] == "idle"


def test_over_a_real_socket():
    pytest.importorskip("websockets")
    from websockets.asyncio.client import connect

    async def go():
        ready = asyncio.Event()
        server = asyncio.create_task(serve(8799, ready, typed=False))
        await ready.wait()
        try:
            async with connect("ws://127.0.0.1:8799/bridge/v1") as ws:
                await ws.send(json.dumps({"t": "hello", "v": 1}))
                assert json.loads(await ws.recv())["t"] == "welcome"
                async with connect("ws://127.0.0.1:8799/bridge/v1") as second:
                    with pytest.raises(Exception):
                        await asyncio.wait_for(second.recv(), 3)
                await ws.send(json.dumps({"t": "say", "id": "s", "text": "hello"}))
                await ws.send(json.dumps({"t": "find", "id": "f", "what": "monitor"}))
                while True:
                    m = json.loads(await asyncio.wait_for(ws.recv(), 10))
                    if m["t"] == "find_done":
                        return m
        finally:
            server.cancel()

    assert asyncio.run(go())["result"] == "found"
