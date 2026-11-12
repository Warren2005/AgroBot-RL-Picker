"""Pinhole camera model matching MuJoCo's camera (SPEC.md section 8).

Pixel coordinates are continuous: pixel (i, j) covers [i, i+1) x [j, j+1); u grows right, v grows
down. MuJoCo camera frame: x right, y up, camera looks along -z. `depth` is z-depth (distance along
the optical axis), which is what MuJoCo's depth render returns.
"""
from __future__ import annotations

import mujoco
import numpy as np


class PinholeCamera:
    def __init__(self, width: int, height: int, fovy_deg: float, pos: np.ndarray, rot: np.ndarray):
        self.width, self.height = width, height
        self.f = (height / 2.0) / np.tan(np.radians(fovy_deg) / 2.0)  # fx == fy (square pixels)
        self.cx, self.cy = width / 2.0, height / 2.0
        self.pos = np.asarray(pos, dtype=np.float64)  # camera position in the world/base frame
        self.rot = np.asarray(rot, dtype=np.float64).reshape(3, 3)  # columns: cam x, y, z in world

    @classmethod
    def from_mujoco(cls, model, data, name: str, width: int, height: int) -> "PinholeCamera":
        cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, name)
        return cls(width, height, float(model.cam_fovy[cid]), data.cam_xpos[cid], data.cam_xmat[cid])

    def deproject(self, u, v, depth) -> np.ndarray:
        """Pixel (u, v) with z-depth -> point in the world/base frame. Accepts arrays."""
        u, v, depth = np.broadcast_arrays(np.asarray(u, float), np.asarray(v, float), np.asarray(depth, float))
        p_cam = np.stack([(u - self.cx) * depth / self.f, -(v - self.cy) * depth / self.f, -depth], axis=-1)
        return self.pos + p_cam @ self.rot.T

    def project(self, p_world) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """World point(s) -> (u, v, depth)."""
        p_cam = (np.asarray(p_world, float) - self.pos) @ self.rot
        depth = -p_cam[..., 2]
        u = self.cx + self.f * p_cam[..., 0] / depth
        v = self.cy - self.f * p_cam[..., 1] / depth
        return u, v, depth
