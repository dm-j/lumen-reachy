"""Distance between the head and the upper body, from Pollen's simplified collision shapes (needs mujoco and numpy; runs on a computer, not the robot).

The head is rigid, so only its pose relative to the body matters: no linkage is solved. Head pose as the SDK gives it: metres and degrees from the
neutral head, rotated Rz(yaw) Ry(pitch) Rx(roll). The model's own resting posture (all motors at zero) has the head 27 mm BELOW neutral, so the head shape
is placed from the neutral height in the kinematics data, not from where the model draws it.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import mujoco
import numpy as np

DESCRIPTION = "src/reachy_mini/descriptions/reachy_mini/mjcf/reachy_mini.xml"
KINEMATICS = "src/reachy_mini/assets/kinematics_data.json"
CUTOFF_M = 0.060  # distances beyond this are reported as this


def rotation(yaw: float, pitch: float, roll: float) -> np.ndarray:
    cy, sy, cp, sp, cr, sr = (f(np.radians(a)) for a in (yaw, pitch, roll) for f in (np.cos, np.sin))
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


class HeadBody:
    def __init__(self, reachy_mini: Path, detail: str = "coarse"):
        xml = Path(reachy_mini) / DESCRIPTION
        text = xml.read_text(encoding="utf-8").replace("collision/coarse/", f"collision/{detail}/")
        tmp = xml.with_name(f"_{detail}_{os.getpid()}.xml")  # beside the original: it finds its meshes by relative path
        tmp.write_text(text, encoding="utf-8")
        try:
            self.m = mujoco.MjModel.from_xml_path(str(tmp))
        finally:
            tmp.unlink()
        self.d = mujoco.MjData(self.m)
        mujoco.mj_forward(self.m, self.d)
        solid = [g for g in range(self.m.ngeom) if self.m.geom_contype[g]]
        name = lambda g: mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_MESH, self.m.geom_dataid[g])
        [self.head] = [g for g in solid if name(g).startswith("head")]
        self.body = [g for g in solid if g != self.head]
        assert self.body and all(name(g).startswith("body") for g in self.body), "the model's collision shapes changed"
        site = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, "head")
        at, turn = self.d.site_xpos[site].copy(), self.d.site_xmat[site].reshape(3, 3).copy()
        self.in_head_p = turn.T @ (self.d.geom_xpos[self.head] - at)
        self.in_head_r = turn.T @ self.d.geom_xmat[self.head].reshape(3, 3)
        self.neutral = np.array([0.0, 0.0, json.loads((Path(reachy_mini) / KINEMATICS).read_text())["head_z_offset"]])
        mesh = self.m.geom_dataid[self.head]
        start, n = self.m.mesh_vertadr[mesh], self.m.mesh_vertnum[mesh]
        geom_p, geom_r = self.d.geom_xpos[self.head], self.d.geom_xmat[self.head].reshape(3, 3)
        points = self.m.mesh_vert[start:start + n] @ geom_r.T + geom_p
        self.reach = float(np.linalg.norm((points - at) @ turn, axis=1).max())  # farthest point of the head from its centre of rotation

    def clearance(self, yaw=0.0, pitch=0.0, roll=0.0, xyz=(0.0, 0.0, 0.0), body_yaw=0.0, matrix=None) -> float:
        """Metres between head and body (negative: overlapping). `matrix` is an SDK 4x4 head pose instead of angles and xyz."""
        r = rotation(yaw, pitch, roll) if matrix is None else np.asarray(matrix)[:3, :3]
        t = np.asarray(xyz) if matrix is None else np.asarray(matrix)[:3, 3]
        back = rotation(-body_yaw, 0, 0)  # the body turns under the head; the colliders stay put here
        self.d.geom_xpos[self.head] = back @ (self.neutral + t + r @ self.in_head_p)
        self.d.geom_xmat[self.head] = (back @ r @ self.in_head_r).ravel()
        fromto = np.zeros(6)
        return min(mujoco.mj_geomDistance(self.m, self.d, self.head, g, CUTOFF_M, fromto) for g in self.body)
