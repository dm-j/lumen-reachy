"""Build limits/reachy_mini_head_body.clr: head-to-body distance for every whole degree of yaw, pitch and roll.

    git clone https://github.com/pollen-robotics/reachy_mini && (cd reachy_mini && git lfs pull --include="src/reachy_mini/descriptions/reachy_mini/mjcf/**")
    uv run --no-project --with mujoco==4.2.0 --with numpy python tools/build_clearance.py reachy_mini
"""
from __future__ import annotations

import json
import multiprocessing as mp
import subprocess
import sys
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from head_body import HeadBody  # noqa: E402

YAW, PITCH, ROLL = range(-65, 66), range(-40, 41), range(-40, 41)
FLOOR_MM, UNIT_MM = -10.0, 0.25
DETAIL = "fine"  # stricter than "coarse" near the limits
_model = None


def _init(repo):
    global _model
    _model = HeadBody(Path(repo), DETAIL)


def _slab(yaw):
    mm = np.array([1000 * _model.clearance(yaw, p, r) for p in PITCH for r in ROLL])
    return np.clip(np.floor((mm - FLOOR_MM) / UNIT_MM), 0, 255).astype(np.uint8).tobytes()  # floor: never more clearance than computed


def main(repo: str) -> None:
    model = HeadBody(Path(repo), DETAIL)
    commit = subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    with mp.Pool(initializer=_init, initargs=(repo,)) as pool:
        table = b"".join(pool.map(_slab, YAW))
    header = {"schema": 1, "yaw": [YAW[0], YAW[-1]], "pitch": [PITCH[0], PITCH[-1]], "roll": [ROLL[0], ROLL[-1]], "floor_mm": FLOOR_MM, "unit_mm": UNIT_MM,
              "reach_mm": round(1000 * model.reach + 0.5), "model": f"pollen-robotics/reachy_mini {commit}, {DETAIL} collision shapes, mujoco"}
    out = Path(__file__).resolve().parent.parent / "limits" / "reachy_mini_head_body.clr"
    out.write_bytes(json.dumps(header).encode() + b"\n" + zlib.compress(table, 9))
    print(out, out.stat().st_size, "bytes", header)


if __name__ == "__main__":
    main(sys.argv[1])
