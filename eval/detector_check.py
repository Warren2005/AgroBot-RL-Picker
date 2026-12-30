"""M5 gate check: YOLO boxes against oracle boxes in the RL scenes, and what they do to a scripted grasp.

Per target object, over unseen Stage B scenes (the same kind of scene the policy trains on), each with its own
size and colour draw:
- found: YOLO returned a box for the target's class;
- IoU of that box with the oracle box (mean over found);
- box-centre grasp success (action (0, 0), the scripted grasp; suction rule with physics) with the oracle box
  and with the YOLO box, counting "not found" as a failed grasp. The gate: YOLO within 5 points of the oracle.
Also prints the per-class mAP@0.5 on the rendered validation set.

    python eval/detector_check.py --weights runs/yolo/m5_yolo11n_s0/weights/best.pt
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from envs.mujoco_grasp import MujocoGraspEnv, action_to_pixel
from envs.scene import SLOTS
from envs.sim_config import SimConfig
from perception.oracle import OracleDetector
from perception.yolo_detector import CLASSES, YoloDetector

TARGETS = ["block", "banana", "apple", "orange", "cup", "tomato", "lemon", "pear"]


def iou(a, b) -> float:
    ax0, ay0, ax1, ay1 = a.u_c - a.x / 2, a.v_c - a.y / 2, a.u_c + a.x / 2, a.v_c + a.y / 2
    bx0, by0, bx1, by1 = b.u_c - b.x / 2, b.v_c - b.y / 2, b.u_c + b.x / 2, b.v_c + b.y / 2
    iw, ih = max(0.0, min(ax1, bx1) - max(ax0, bx0)), max(0.0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    return inter / (a.x * a.y + b.x * b.y - inter)


def check(weights: str, scenes: int, device: str) -> dict:
    yolo = YoloDetector(weights, device=device)
    oracle = OracleDetector()
    out = {}
    for t in TARGETS:
        # a new size and colour draw every scene, so the check covers the appearance range, not one draw
        env = MujocoGraspEnv(stage="B", targets=(t,), appearance_seed=777, sim=SimConfig(resample_every=1))
        found, ious, ok_oracle, ok_yolo = [], [], [], []
        for i in range(scenes):
            env.reset(seed=50_000 + i)
            mask = env._bodies == env._body[t]
            d_or = oracle.detect(None, SLOTS[t].cls, target_mask=mask)
            d_yo = yolo.detect(env.render_rgb(), SLOTS[t].cls)
            found.append(d_yo is not None)
            ok_oracle.append(env.grasp_at_pixel(*action_to_pixel(np.zeros(2), d_or))[0])
            if d_yo is None:
                ok_yolo.append(False)
                continue
            ious.append(iou(d_or, d_yo))
            ok_yolo.append(env.grasp_at_pixel(*action_to_pixel(np.zeros(2), d_yo))[0])
        out[t] = {"found": float(np.mean(found)), "iou": float(np.mean(ious)) if ious else 0.0,
                  "centre_grasp_oracle": float(np.mean(ok_oracle)), "centre_grasp_yolo": float(np.mean(ok_yolo))}
        out[t]["gap_points"] = 100 * (out[t]["centre_grasp_oracle"] - out[t]["centre_grasp_yolo"])
        print(f"{t:7s} found {out[t]['found']:.2f}  IoU {out[t]['iou']:.3f}  centre grasp: oracle "
              f"{out[t]['centre_grasp_oracle']:.2f} yolo {out[t]['centre_grasp_yolo']:.2f}  "
              f"gap {out[t]['gap_points']:+.1f} pts", flush=True)
    return out


def map50(weights: str, data: str, device: str) -> dict:
    from ultralytics import YOLO
    m = YOLO(weights).val(data=data, device=device, verbose=False, plots=False)
    per = {CLASSES[int(c)]: float(v) for c, v in zip(m.box.ap_class_index, m.box.ap50)}
    print("mAP@0.5 per class:", {k: round(v, 3) for k, v in per.items()}, " all:", round(float(m.box.map50), 3))
    return {"per_class": per, "all": float(m.box.map50)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="runs/yolo/m5_yolo11n_s0/weights/best.pt")
    ap.add_argument("--data", default="data/yolo_sim/data.yaml")
    ap.add_argument("--scenes", type=int, default=60)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="runs/yolo/m5_yolo11n_s0/detector_check.json")
    a = ap.parse_args()
    res = {"map50": map50(a.weights, a.data, a.device), "rl_scenes": check(a.weights, a.scenes, a.device)}
    Path(a.out).write_text(json.dumps(res, indent=2))
