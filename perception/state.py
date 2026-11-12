"""State extraction (SPEC.md section 8): crop the target box from the depth image, normalize,
resize to 64x64, and keep the mapping from crop coordinates back to full-image pixels.

Encoding of the stored observation (uint8, so the replay buffer stays small):
    d_n  = (clip(depth, near, far) - near) / (far - near)        in [0, 1]
    x    = d_n - median(d_n over the crop)                       roughly in [-0.5, 0.5]
    obs  = round(clip(127.5 + 255 * x, 0, 255))
Networks consume obs / 255.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from envs.sim_config import SimConfig
from perception.detector import Detection

STATE_SIZE = 64


@dataclass(frozen=True)
class CropTransform:
    """Integer crop window [u0, u0+w) x [v0, v0+h) of the full image, resized to size x size."""
    u0: int
    v0: int
    w: int
    h: int
    size: int = STATE_SIZE

    def crop_to_image(self, i: float, j: float) -> tuple[float, float]:
        """Continuous crop coords (i right, j down; pixel centres at +0.5) -> continuous image coords."""
        return self.u0 + i * self.w / self.size, self.v0 + j * self.h / self.size

    def image_to_crop(self, u: float, v: float) -> tuple[float, float]:
        return (u - self.u0) * self.size / self.w, (v - self.v0) * self.size / self.h


def crop_window(det: Detection, width: int, height: int) -> CropTransform:
    u0 = int(np.floor(det.u_c - det.x / 2))
    u1 = int(np.ceil(det.u_c + det.x / 2))
    v0 = int(np.floor(det.v_c - det.y / 2))
    v1 = int(np.ceil(det.v_c + det.y / 2))
    u0, u1 = max(0, u0), min(width, max(u1, u0 + 2))
    v0, v1 = max(0, v0), min(height, max(v1, v0 + 2))
    return CropTransform(u0, v0, u1 - u0, v1 - v0)


def extract_state(depth: np.ndarray, det: Detection, sim: SimConfig) -> tuple[np.ndarray, CropTransform]:
    """depth: float32 (H, W) in metres. Returns (obs uint8 (64, 64, 1), crop transform)."""
    h, w = depth.shape
    t = crop_window(det, w, h)
    crop = depth[t.v0:t.v0 + t.h, t.u0:t.u0 + t.w].astype(np.float32)
    dn = (np.clip(crop, sim.depth_near, sim.depth_far) - sim.depth_near) / (sim.depth_far - sim.depth_near)
    x = dn - np.median(dn)
    x = cv2.resize(x, (STATE_SIZE, STATE_SIZE), interpolation=cv2.INTER_LINEAR)
    obs = np.clip(np.rint(127.5 + 255.0 * x), 0, 255).astype(np.uint8)
    return obs[..., None], t
