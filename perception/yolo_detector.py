"""YoloDetector: the target's box from a YOLO model fine-tuned on rendered scenes (PLAN.md, M5; SPEC.md section 2).

Same output as OracleDetector. Of the boxes YOLO returns for the target class, the most confident one is used;
no box above `conf` means nothing was found, which the env treats as a failed attempt.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from perception.detector import Detection, Detector

# Detector classes, in label-index order. Distractors share one class.
CLASSES = ["block", "banana", "apple", "orange", "cup", "tomato", "lemon", "pear", "distractor"]


class YoloDetector(Detector):
    needs_rgb = True

    def __init__(self, weights: str | Path, conf: float = 0.25, device: str | None = None, imgsz: int = 640):
        from ultralytics import YOLO  # imported here so the oracle path never needs it
        self.model = YOLO(str(weights))
        self.conf, self.device, self.imgsz = conf, device, imgsz
        names = self.model.names
        self._index = {v: k for k, v in (names.items() if isinstance(names, dict) else enumerate(names))}

    def detect(self, rgb: np.ndarray, target_class: str | None = None, **kwargs) -> Detection | None:
        if rgb is None:
            raise ValueError("YoloDetector needs the RGB image")
        bgr = np.ascontiguousarray(rgb[..., ::-1])  # Ultralytics reads numpy images as BGR (OpenCV order)
        res = self.model.predict(bgr, conf=self.conf, imgsz=self.imgsz, device=self.device, verbose=False)[0]
        boxes = res.boxes
        if boxes is None or len(boxes) == 0:
            return None
        cls = boxes.cls.cpu().numpy().astype(int)
        conf = boxes.conf.cpu().numpy()
        keep = np.arange(len(cls)) if target_class is None else np.nonzero(cls == self._index.get(target_class, -1))[0]
        if keep.size == 0:
            return None
        i = keep[np.argmax(conf[keep])]
        u_c, v_c, w, h = boxes.xywh[i].cpu().numpy().tolist()
        return Detection(target_class or self.model.names[int(cls[i])], u_c, v_c, w, h)
