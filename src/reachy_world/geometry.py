"""Pixels and bearings.

Frames: the base frame is x forward, y left, z up (the Reachy Mini SDK's). The camera frame is x right, y down, z forward.
A bearing is (azimuth, elevation) in degrees from the base: azimuth positive to the robot's left, elevation positive up.
It is a direction only: one camera gives no distance. The camera sits a few centimetres off the head's centre of rotation, so the same object
seen from two poses can differ by a few degrees when it is close.

A head pose is the 3x3 rotation of the head in the base frame (the upper left of the SDK's 4x4 `get_current_head_pose()`), taken when the frame
was captured, not when it was processed.

Camera numbers: pollen-robotics/reachy_mini, commit 67514b7 (2026-12-17), `media/camera_constants.py` (ReachyMiniWirelessCamSpecs) and
`vision/look_at.py` (head to camera, from CAD). They are the maker's, not measured on this robot: pass the SDK's own K and D when it is here.
"""
from __future__ import annotations

import math
from bisect import bisect_left
from collections import deque
from dataclasses import dataclass
from typing import Optional, Sequence

Matrix = tuple[tuple[float, float, float], ...]

# optical axes in head axes: columns are the camera's x (right), y (down), z (forward)
HEAD_FROM_CAMERA: Matrix = ((0.0, 0.0, 1.0), (-1.0, 0.0, 0.0), (0.0, -1.0, 0.0))

_WIRELESS_K = (1942.2627885868615, 1939.1616353790337, 2316.3799201486063, 1285.0119532534134)  # fx, fy, cx, cy on the 4608x2592 sensor
_WIRELESS_D = (-1.2851617689670671, 0.9313270874670934, -0.0008573330485092698, 0.0005203732230589112, -0.07929089938673839,
               -1.2369194088623883, 0.825886806712851, -0.014028218838688168)  # k1 k2 p1 p2 k3 k4 k5 k6
_WIRELESS_FOCAL_MEASURED = 1.13  # the real robot's picture moves this much more than _WIRELESS_K says (docs/camera-measurement.md)
_WIRELESS_CROP = (768, 432, 3072, 1728)  # the part of the sensor the daemon's 1280x720 stream shows


@dataclass(frozen=True)
class Camera:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    distortion: tuple[float, ...] = (0.0,) * 8  # OpenCV order: k1 k2 p1 p2 [k3 [k4 k5 k6]]

    @classmethod
    def wireless(cls, width: int = 1280, height: int = 720) -> "Camera":
        """The Wireless model's camera, for frames that are the daemon's stream resized to width x height (not cropped or padded)."""
        fx, fy, cx, cy = _WIRELESS_K
        x, y, w, h = _WIRELESS_CROP
        sx, sy = width / w, height / h
        k = _WIRELESS_FOCAL_MEASURED
        return cls(width, height, fx * sx * k, fy * sy * k, (cx - x) * sx, (cy - y) * sy, _WIRELESS_D)

    def distort(self, x: float, y: float) -> tuple[float, float]:
        k1, k2, p1, p2, k3, k4, k5, k6 = (tuple(self.distortion) + (0.0,) * 8)[:8]
        r2 = x * x + y * y
        radial = (1 + r2 * (k1 + r2 * (k2 + r2 * k3))) / (1 + r2 * (k4 + r2 * (k5 + r2 * k6)))
        return (x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x), y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y)

    def undistort(self, u: float, v: float) -> tuple[float, float]:
        """The ray (x, y, 1) in the camera frame that lands on pixel (u, v). Newton's method: the lens is too curved for fixed-point iteration."""
        tx, ty = (u - self.cx) / self.fx, (v - self.cy) / self.fy
        x, y, e = tx, ty, 1e-6
        for _ in range(30):
            dx, dy = self.distort(x, y)
            rx, ry = dx - tx, dy - ty
            if rx * rx + ry * ry < 1e-18:
                break
            ax, ay = self.distort(x + e, y)
            bx, by = self.distort(x, y + e)
            a, b, c, d = (ax - dx) / e, (bx - dx) / e, (ay - dy) / e, (by - dy) / e
            det = a * d - b * c
            if abs(det) < 1e-12:
                break
            x, y = x - (d * rx - b * ry) / det, y - (a * ry - c * rx) / det
        return x, y

    def max_radius(self) -> float:
        """How far off-axis the picture reaches (the corners). Beyond it the lens model is not calibrated and must not be used."""
        return max(math.hypot(*self.undistort(u, v)) for u in (0, self.width) for v in (0, self.height))


def head_rotation(yaw: float = 0.0, pitch: float = 0.0, roll: float = 0.0) -> Matrix:
    """Degrees, in the SDK's convention (Rz(yaw) Ry(pitch) Rx(roll)): positive yaw turns left, positive pitch looks down."""
    cy, sy, cp, sp, cr, sr = (f(math.radians(a)) for a in (yaw, pitch, roll) for f in (math.cos, math.sin))
    return ((cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr),
            (sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr),
            (-sp, cp * sr, cp * cr))


def _apply(m: Sequence[Sequence[float]], v: Sequence[float]) -> list[float]:
    return [sum(m[i][j] * v[j] for j in range(3)) for i in range(3)]


def _apply_transposed(m: Sequence[Sequence[float]], v: Sequence[float]) -> list[float]:
    return [sum(m[j][i] * v[j] for j in range(3)) for i in range(3)]


def pixel_to_bearing(camera: Camera, head: Sequence[Sequence[float]], u: float, v: float) -> tuple[float, float]:
    x, y = camera.undistort(u, v)
    bx, by, bz = _apply(head, _apply(HEAD_FROM_CAMERA, (x, y, 1.0)))
    return math.degrees(math.atan2(by, bx)), math.degrees(math.atan2(bz, math.hypot(bx, by)))


def bearing_to_pixel(camera: Camera, head: Sequence[Sequence[float]], az: float, el: float,
                     max_radius: Optional[float] = None) -> Optional[tuple[float, float]]:
    """Where a bearing appears in the picture at this pose, or None if it is not in it."""
    a, e = math.radians(az), math.radians(el)
    ray = (math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e))
    x, y, z = _apply_transposed(HEAD_FROM_CAMERA, _apply_transposed(head, ray))
    if z <= 1e-6:
        return None
    x, y = x / z, y / z
    if math.hypot(x, y) > (camera.max_radius() if max_radius is None else max_radius) + 1e-9:
        return None  # the rational lens model folds back on itself far outside the picture
    dx, dy = camera.distort(x, y)
    u, v = camera.fx * dx + camera.cx, camera.fy * dy + camera.cy
    return (u, v) if -1e-6 <= u <= camera.width + 1e-6 and -1e-6 <= v <= camera.height + 1e-6 else None


class PoseHistory:
    """Recent head poses by time, so a frame is read with the pose it was taken at."""

    def __init__(self, keep: int = 500, tolerance_s: float = 0.05) -> None:
        self.tolerance_s = tolerance_s
        self._poses: deque[tuple[float, Matrix]] = deque(maxlen=keep)

    def add(self, t: float, head: Matrix) -> None:
        if not self._poses or t > self._poses[-1][0]:
            self._poses.append((t, head))

    def at(self, t: float) -> Optional[Matrix]:
        """The nearest recorded pose, or None if there is none close enough (then the frame cannot be placed: drop it)."""
        i = bisect_left([p[0] for p in self._poses], t)
        near = [self._poses[j] for j in (i - 1, i) if 0 <= j < len(self._poses)]
        best = min(near, key=lambda p: abs(p[0] - t), default=None)
        return best[1] if best and abs(best[0] - t) <= self.tolerance_s else None
