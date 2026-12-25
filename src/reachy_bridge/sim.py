"""A pretend robot on this computer, for trying the host side: the real bridge, governor, search and memory; made-up motors, camera and ears.

    python -m reachy_bridge.sim [--port 8770]          # type a line to "say" something to the robot's microphone

The room is a few things at fixed bearings. Listens on loopback only and does not check who connects: it moves nothing real.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import threading
import time
from pathlib import Path

from reachy_governor.clearance import Clearance
from reachy_governor.governor import Governor
from reachy_governor.limits import load_profile
from reachy_world.geometry import Camera, bearing_to_pixel
from reachy_world.memory import Sighting

from .body import RobotBody
from .bridge import Bridge, BridgeConfig

ROOT = Path(__file__).resolve().parents[2]
ROOM = (("chair", 100.0, -5.0, None), ("cup", 30.0, -35.0, None), ("chair", -150.0, 0.0, None), ("monitor", 0.0, 5.0, None),
        ("person", -70.0, 10.0, "Alex"))


def make_see(camera: Camera, room=ROOM):
    radius = camera.max_radius()

    def see(head, now):
        out = []
        for label, az, el, name in room:
            at = bearing_to_pixel(camera, head, az, el, radius)
            if at:
                u, v = at[0] / camera.width, at[1] / camera.height
                out.append(Sighting(label, 0.8, (max(0, u - 0.05), max(0, v - 0.08), min(1, u + 0.05), min(1, v + 0.08)), name))
        return out

    return see


def make_body(say=lambda text: print(f"robot says: {text}", flush=True), now: float = 0.0) -> tuple[RobotBody, float]:
    profile = load_profile(ROOT / "limits" / "reachy_mini_wireless.json", "padded")
    table = Clearance(ROOT / "limits" / "reachy_mini_head_body.clr")
    governor = Governor(profile.limits, profile.dt, profile.stale_after_s, {n: 0.0 for n in profile.limits}, now, profile.workspace_ok, table)
    camera = Camera.wireless()
    body = RobotBody(governor, table, camera, make_see(camera), say)
    body.now = now
    return body, profile.dt


async def serve(port: int, ready: asyncio.Event | None = None, typed: bool = True) -> None:
    from websockets.asyncio.server import serve as ws_serve

    body, dt = make_body(now=time.monotonic())
    current: dict = {}

    async def send(ws, messages):
        for m in messages:
            await ws.send(json.dumps(m))

    async def control():
        while True:
            now = time.monotonic()
            body.step(now)
            ws, bridge = current.get("ws"), current.get("bridge")
            if ws:
                try:
                    await send(ws, bridge.tick(now))
                except Exception:
                    pass  # the reader notices a dead connection
            await asyncio.sleep(dt)

    async def connection(ws):
        if current:
            await ws.close(1013, "another host is connected")
            return
        bridge = Bridge(body, BridgeConfig(robot_name="sim"), time.monotonic())
        current.update(ws=ws, bridge=bridge)
        try:
            async for raw in ws:
                await send(ws, bridge.on_message(raw, time.monotonic()))
                if bridge.should_close:
                    break
        finally:
            body.hold()  # nobody is watching
            current.clear()

    def keyboard(loop):
        for n, line in enumerate(sys.stdin):
            if line.strip() and current:
                said = {"t": "utterance", "id": f"u{n}-{int(time.time())}", "text": line.strip(), "lang": "en", "conf": 1.0, "speaker": None, "identity": None}
                asyncio.run_coroutine_threadsafe(send(current["ws"], [said]), loop)

    async with ws_serve(connection, "127.0.0.1", port, max_size=64 * 1024):
        print(f"pretend robot on ws://127.0.0.1:{port}/bridge/v1", flush=True)
        if typed:
            threading.Thread(target=keyboard, args=(asyncio.get_running_loop(),), daemon=True).start()
        if ready:
            ready.set()
        await control()


def main() -> None:
    parser = argparse.ArgumentParser(prog="reachy_bridge.sim")
    parser.add_argument("--port", type=int, default=8770)
    try:
        asyncio.run(serve(parser.parse_args().port))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
