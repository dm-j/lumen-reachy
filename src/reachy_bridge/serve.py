"""The websocket door around a Body: one host at a time, loopback only, and a control loop that runs whether or not anyone is connected.

Published to the tailnet by `tailscale serve`, which adds the caller's identity as a header; with `allow_login` set, anyone else is refused.
"""
from __future__ import annotations

import asyncio
import json
import time
from typing import Callable, Optional

from .bridge import Bridge, BridgeConfig


async def serve(body, dt: float, port: int, cfg: BridgeConfig, before: Optional[Callable[[float], None]] = None,
                after: Optional[Callable[[float, dict], None]] = None, allow_login: str = "", ready: Optional[asyncio.Event] = None,
                current: Optional[dict] = None) -> None:
    from websockets.asyncio.server import serve as ws_serve

    current = {} if current is None else current

    async def send(ws, messages):
        for m in messages:
            await ws.send(json.dumps(m))

    async def control():
        was_tripped = False
        while True:
            now = time.monotonic()
            if before:
                before(now)
            positions = body.step(now)
            if after:
                after(now, positions)
            ws, bridge = current.get("ws"), current.get("bridge")
            tripped = body.governor.tripped
            if ws:
                try:
                    out = bridge.tick(now)
                    if tripped and not was_tripped and not bridge.latched:  # the robot stopped itself: say so
                        out += bridge.note_stopped(body.governor.trip_reason or "tripped")
                    await send(ws, out)
                except Exception:
                    pass  # the reader notices a dead connection
            was_tripped = tripped
            await asyncio.sleep(dt)

    async def connection(ws):
        if allow_login and ws.request.headers.get("Tailscale-User-Login") != allow_login:
            await ws.close(1008, "not allowed")
            return
        if current:
            await ws.close(1013, "another host is connected")
            return
        bridge = Bridge(body, cfg, time.monotonic())
        bridge.latched = body.governor.tripped
        current.update(ws=ws, bridge=bridge)
        try:
            async for raw in ws:
                await send(ws, bridge.on_message(raw, time.monotonic()))
                if bridge.should_close:
                    break
        finally:
            body.hold()  # nobody is watching
            current.clear()

    async with ws_serve(connection, "127.0.0.1", port, max_size=64 * 1024):
        if ready:
            ready.set()
        await control()
