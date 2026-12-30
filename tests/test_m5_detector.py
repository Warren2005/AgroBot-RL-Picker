"""M5 plumbing: dataset labels equal oracle boxes, the env hands RGB to detectors that need it, YoloDetector's
box selection, and the natural-colour model. None of these need trained weights."""
import colorsys
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from envs.mujoco_grasp import MujocoGraspEnv
from envs.scene import NATURAL_HUE, SLOTS, appearance_rgba
from make_yolo_dataset import labels_for, render_scene
from perception.detector import Detection, Detector
from perception.oracle import OracleDetector
from perception.yolo_detector import CLASSES, YoloDetector


def test_dataset_labels_are_the_oracle_boxes():
    env = MujocoGraspEnv(stage="B", appearance_seed=4)
    rng = np.random.default_rng(0)
    names = ["banana", "apple", "pear", "d_box0", "d_sph1"]
    rgb, bodies = render_scene(env, env.random_layout(names, rng))
    assert rgb.shape == (480, 640, 3) and rgb.dtype == np.uint8
    labels = {CLASSES[int(l.split()[0])]: [float(x) for x in l.split()[1:]] for l in labels_for(env, bodies, names)
              if not l.startswith(str(CLASSES.index("distractor")))}
    oracle = OracleDetector()
    for n in ["banana", "apple", "pear"]:
        d = oracle.detect(None, n, target_mask=bodies == env._body[n])
        assert np.allclose(labels[n], [d.u_c / 640, d.v_c / 480, d.x / 640, d.y / 480], atol=1e-6)


def test_env_passes_rgb_only_to_detectors_that_need_it():
    seen = []

    class Spy(Detector):
        needs_rgb = True

        def detect(self, rgb, target_class=None, **kw):
            seen.append(None if rgb is None else rgb.shape)
            return OracleDetector().detect(None, target_class, target_mask=kw["target_mask"])

    env = MujocoGraspEnv(stage="B", detector=Spy(), appearance_seed=1)
    env.reset(seed=0)
    assert seen == [(480, 640, 3)]


def _fake_yolo(cls, conf, xywh):
    det = YoloDetector.__new__(YoloDetector)
    det.conf, det.device, det.imgsz = 0.25, "cpu", 640
    det._index = {c: i for i, c in enumerate(CLASSES)}
    class Boxes:  # the parts of an Ultralytics Boxes object the detector reads
        def __len__(self):
            return len(cls)

    boxes = Boxes()
    boxes.cls, boxes.conf = torch.tensor(cls, dtype=torch.float32), torch.tensor(conf)
    boxes.xywh = torch.tensor(xywh, dtype=torch.float32)
    det.model = SimpleNamespace(predict=lambda *a, **k: [SimpleNamespace(boxes=boxes)], names=dict(enumerate(CLASSES)))
    return det


def test_yolo_detector_returns_the_most_confident_box_of_the_target_class():
    det = _fake_yolo([1, 1, 8], [0.4, 0.9, 0.99], [[10, 20, 5, 6], [100, 200, 30, 40], [1, 1, 1, 1]])
    d = det.detect(np.zeros((480, 640, 3), np.uint8), "banana")
    assert d == Detection("banana", 100.0, 200.0, 30.0, 40.0)
    assert det.detect(np.zeros((480, 640, 3), np.uint8), "apple") is None  # no apple box at all


def test_natural_colours_stay_in_their_hue_range_and_others_stay_random():
    rng = np.random.default_rng(0)
    for name, modes in NATURAL_HUE.items():
        modes = modes if isinstance(modes, list) else [modes]
        for _ in range(50):
            r, g, b, a = appearance_rgba(name, rng.uniform(0.1, 1.0, 3))
            h = colorsys.rgb_to_hsv(r, g, b)[0]
            assert any(min(abs(h - c), 1 - abs(h - c)) <= half + 1e-6 for c, half in modes), name
    u = np.array([0.2, 0.5, 0.9])
    assert appearance_rgba("block", u) == (0.2, 0.5, 0.9, 1.0)
    assert set(NATURAL_HUE) <= set(SLOTS)


def test_apple_and_orange_hues_do_not_overlap():
    rng = np.random.default_rng(1)
    hue = lambda n: colorsys.rgb_to_hsv(*appearance_rgba(n, rng.uniform(0.1, 1.0, 3))[:3])[0]
    apples = [hue("apple") for _ in range(400)]
    oranges = [hue("orange") for _ in range(400)]
    assert not any(min(oranges) <= h <= max(oranges) for h in apples)
