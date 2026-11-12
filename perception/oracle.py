"""OracleDetector: the target's box taken from the simulator's segmentation mask (PLAN.md, M3).
Perfect boxes, in the same format as YOLO's, so RL bugs can be separated from detector bugs."""
from __future__ import annotations

import numpy as np

from perception.detector import Detection, Detector

MIN_PIXELS = 4


class OracleDetector(Detector):
    def detect(self, rgb, target_class: str | None = None, *, target_mask: np.ndarray | None = None, **kwargs):
        """`target_mask`: boolean (H, W) array, True on the target's pixels (from the env)."""
        if target_mask is None:
            raise ValueError("OracleDetector needs target_mask")
        vs, us = np.nonzero(target_mask)
        if us.size < MIN_PIXELS:
            return None
        u0, u1, v0, v1 = us.min(), us.max() + 1, vs.min(), vs.max() + 1  # [u0, u1) in continuous coords
        return Detection(target_class or "target", (u0 + u1) / 2.0, (v0 + v1) / 2.0, float(u1 - u0), float(v1 - v0))
