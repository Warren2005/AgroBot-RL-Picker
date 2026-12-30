"""Render a synthetic detector dataset with YOLO labels taken from the segmentation masks (PLAN.md, M5).

Each image: 2 to 4 objects from the detector classes plus 2 to 5 distractors, random poses, sizes and colours
(resampled every `--resample` images), random light strength and direction, and a small camera position jitter
(the RL camera itself stays fixed). A label is the box of the object's visible pixels, the same box the
OracleDetector returns; objects with fewer than MIN_LABEL_PIXELS visible pixels are not labelled.

    python scripts/make_yolo_dataset.py --out data/yolo_sim --n 4000 --val 0.15 --seed 0
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import mujoco
import numpy as np

from envs.mujoco_grasp import MujocoGraspEnv
from envs.scene import DISTRACTORS, SLOTS
from perception.yolo_detector import CLASSES

MIN_LABEL_PIXELS = 20
TARGET_CLASSES = [c for c in CLASSES if c != "distractor"]


def render_scene(env: MujocoGraspEnv, layout: list[tuple]) -> tuple[np.ndarray, np.ndarray]:
    mujoco.mj_resetData(env.model, env.data)
    for n, x, y, yaw in layout:
        env._place(n, x, y, yaw)
    mujoco.mj_forward(env.model, env.data)
    for _ in range(env.sim.settle_steps):
        mujoco.mj_step(env.model, env.data)
    mujoco.mj_forward(env.model, env.data)
    _, bodies = env._render()
    return env.render_rgb(), bodies


def labels_for(env: MujocoGraspEnv, bodies: np.ndarray, names: list[str]) -> list[str]:
    h, w = bodies.shape
    out = []
    for n in names:
        vs, us = np.nonzero(bodies == env._body[n])
        if us.size < MIN_LABEL_PIXELS:
            continue
        u0, u1, v0, v1 = us.min(), us.max() + 1, vs.min(), vs.max() + 1
        cls = CLASSES.index("distractor" if SLOTS[n].cls == "distractor" else SLOTS[n].cls)
        out.append(f"{cls} {(u0 + u1) / 2 / w:.6f} {(v0 + v1) / 2 / h:.6f} {(u1 - u0) / w:.6f} {(v1 - v0) / h:.6f}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/yolo_sim")
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resample", type=int, default=20, help="images per size/colour draw")
    args = ap.parse_args()
    out = Path(args.out)
    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    env = MujocoGraspEnv(stage="B", appearance_seed=args.seed + 50_000)
    cam = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_CAMERA, "cam")
    counts = np.zeros(len(CLASSES), dtype=int)
    for i in range(args.n):
        if i % args.resample == 0:
            env._episodes = i // args.resample * env.sim.resample_every  # next size/colour block
            env._resample_appearance()
            cam = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_CAMERA, "cam")
            cam_pos0 = env.model.cam_pos[cam].copy()
            light_diffuse0 = env.model.light_diffuse.copy()
            light_dir0 = env.model.light_dir.copy()
        targets = list(rng.choice(TARGET_CLASSES, size=int(rng.integers(2, 5)), replace=False))
        names = targets + list(rng.choice(DISTRACTORS, size=int(rng.integers(2, 6)), replace=False))
        rng.shuffle(names)
        layout = env.random_layout(names, rng)
        env.model.cam_pos[cam] = cam_pos0 + rng.normal(0, 0.01, 3)
        env.model.light_diffuse[:] = light_diffuse0 * rng.uniform(0.5, 1.3)
        env.model.light_dir[:] = light_dir0 + rng.normal(0, 0.15, light_dir0.shape)
        rgb, bodies = render_scene(env, layout)
        env.model.cam_pos[cam] = cam_pos0
        lab = labels_for(env, bodies, names)
        split = "val" if i < int(round(args.val * args.n)) else "train"
        cv2.imwrite(str(out / "images" / split / f"{i:05d}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        (out / "labels" / split / f"{i:05d}.txt").write_text("\n".join(lab) + ("\n" if lab else ""))
        for line in lab:
            counts[int(line.split()[0])] += 1
        if (i + 1) % 500 == 0:
            print(f"{i + 1} images", flush=True)
    (out / "data.yaml").write_text(f"path: {out.resolve()}\ntrain: images/train\nval: images/val\nnames:\n"
                                   + "".join(f"  {k}: {c}\n" for k, c in enumerate(CLASSES)))
    print("labels per class:", dict(zip(CLASSES, counts.tolist())))


if __name__ == "__main__":
    main()
