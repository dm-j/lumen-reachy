"""Load a limits profile from a JSON file (limits/reachy_mini_wireless.json). Strict: a missing or unknown field is an error, there is no fallback.

The file is DATA the operator confirms; this module only reads and converts it (degrees to radians). It supplies no numbers of its own.

Frames and signs: `head_yaw` is RELATIVE TO THE BODY, `body_yaw` is the body's turn from the base, `head_pitch`, `head_roll` are the head pose angles, and
the antennas are the two antenna joint angles. The SDK takes the head pose in the base frame: send yaw = body_yaw + head_yaw, with body_yaw alongside, and
`automatic_body_yaw` OFF (it is on by default and would choose its own body angle). Governed this way the head cannot stray from the body however the two
move. Check the signs and frames against the SDK before the first run.
The workspace check (a tilt cone) looks at TARGETS only; the stopping margin and the profile's padding absorb braking overshoot (see tests/test_limits.py).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping

from .governor import AxisLimits

AXES = ("head_yaw", "head_pitch", "head_roll", "body_yaw", "antenna_left", "antenna_right")  # translation is held at neutral (see the limits file)
_AXIS_FIELDS = {"lo", "hi", "vmax", "amax", "jmax", "source"}
_WORKSPACE_FIELDS = {"max_tilt"}


@dataclass(frozen=True)
class Profile:
    name: str
    limits: Mapping[str, AxisLimits]
    dt: float
    stale_after_s: float
    workspace_ok: Callable[[Mapping[str, float]], bool]


def load_profile(path: str | Path, name: str) -> Profile:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("schema") != 1:
        raise ValueError("unsupported limits file schema")
    try:
        profile = data["profiles"][name]
    except KeyError:
        raise ValueError(f"no profile named {name!r} in the limits file") from None
    if set(profile) != {"axes", "workspace"}:
        raise ValueError("a profile needs exactly 'axes' and 'workspace'")
    axes = profile["axes"]
    if set(axes) != set(AXES):
        raise ValueError(f"profile axes must be exactly {sorted(AXES)}")
    limits: dict[str, AxisLimits] = {}
    for axis, spec in axes.items():
        if set(spec) != _AXIS_FIELDS:
            raise ValueError(f"axis {axis} needs exactly the fields {sorted(_AXIS_FIELDS)}")
        if not str(spec["source"]).strip():
            raise ValueError(f"axis {axis} has no source: every number must say where it came from")
        r = math.radians
        limits[axis] = AxisLimits(r(spec["lo"]), r(spec["hi"]), r(spec["vmax"]), r(spec["amax"]), r(spec["jmax"]))
    ws = profile["workspace"]
    if set(ws) != _WORKSPACE_FIELDS:
        raise ValueError(f"workspace needs exactly {sorted(_WORKSPACE_FIELDS)}")
    max_tilt = math.radians(float(ws["max_tilt"]))
    if not max_tilt > 0:
        raise ValueError("workspace limits must be positive")

    def workspace_ok(p: Mapping[str, float]) -> bool:
        return math.hypot(p["head_pitch"], p["head_roll"]) <= max_tilt

    dt, stale = float(data["dt"]), float(data["stale_after_s"])
    return Profile(name, limits, dt, stale, workspace_ok)
