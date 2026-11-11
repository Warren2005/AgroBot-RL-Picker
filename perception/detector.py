"""The Detector interface (SPEC.md section 2). OracleDetector and YoloDetector implement it."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Detection:
    """Target bounding box in full-image pixels: centre (u_c, v_c), width x, height y."""
    cls: str
    u_c: float
    v_c: float
    x: float
    y: float


class Detector(ABC):
    @abstractmethod
    def detect(self, rgb: np.ndarray, target_class: str | None = None, **kwargs) -> Detection | None:
        """Return the target's box, or None when nothing is found.

        None is a defined outcome: the env treats it as a failed attempt (SPEC.md section 2).
        """
