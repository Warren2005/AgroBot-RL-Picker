"""FullImageDetector: the paper's Without_YOLO ablation (Table 2; PLAN.md, M6).

Returns a box covering the whole image whatever the target, so the state is the whole depth image resized to
64x64 and the action maps to the whole image (paper Eqs. 8-10 with the image as the box). Success still means
grasping the episode's target, so the policy has to find it among the distractors from depth alone."""
from __future__ import annotations

from perception.detector import Detection, Detector


class FullImageDetector(Detector):
    def __init__(self, width: int = 640, height: int = 480):
        self.width, self.height = width, height

    def detect(self, rgb, target_class: str | None = None, **kwargs) -> Detection:
        return Detection(target_class or "target", self.width / 2.0, self.height / 2.0,
                         float(self.width), float(self.height))
