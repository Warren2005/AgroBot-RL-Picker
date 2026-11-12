"""M3 gate report: success heatmaps, speed, and scripted baselines.

    python scripts/m3_gate.py [out_dir]      (default: runs/m3)
"""
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from envs.mujoco_grasp import MujocoGraspEnv, action_to_pixel
from eval.baselines import box_centre, random_in_box, run_episodes
from eval.heatmap import success_heatmap
from perception.state import crop_window


def heatmaps(out: Path) -> None:
    env = MujocoGraspEnv(stage="A")
    cases = [("block", 0.0, "block yaw 0"), ("block", 0.7, "block yaw 40deg"),
             ("banana", 0.0, "banana yaw 0"), ("banana", 0.9, "banana yaw 50deg"), ("banana", 2.0, "banana yaw 115deg")]
    fig, axes = plt.subplots(2, len(cases), figsize=(3.2 * len(cases), 6.4))
    print("\nSuccess heatmaps (fraction of box pixels where a grasp succeeds):")
    for k, (slot, yaw, label) in enumerate(cases):
        env.reset(seed=0, options={"objects": [(slot, 0.5, 0.0, yaw)], "target": slot})
        hm = success_heatmap(env)
        u0, v0, w, h = hm["window"]
        depth = env._depth[v0:v0 + h, u0:u0 + w]
        axes[0, k].imshow(depth, cmap="gray_r"); axes[0, k].set_title(label, fontsize=9)
        axes[1, k].imshow(hm["mask"], cmap="Greens", vmin=0, vmax=1)
        cu, cv = env._det.u_c - u0, env._det.v_c - v0
        axes[1, k].plot([cu], [cv], "r+", ms=10)  # the box centre = action (0, 0)
        axes[1, k].set_title(f"success {100 * hm['mask'].mean():.0f}% of box", fontsize=9)
        for r in (0, 1):
            axes[r, k].axis("off")
        print(f"  {label:20s} {100 * hm['mask'].mean():5.1f}%   box {w}x{h}px")
    fig.suptitle("Top: depth in the target box.  Bottom: green = suction succeeds; red + = box centre (action 0,0)")
    fig.tight_layout()
    fig.savefig(out / "heatmaps.png", dpi=110)
    print(f"  saved {out / 'heatmaps.png'}")


def speed() -> None:
    env = MujocoGraspEnv(stage="B")
    rng = np.random.default_rng(0)
    env.reset(seed=0)
    n, t0 = 0, time.time()
    while n < 150:
        _, _, term, trunc, _ = env.step(rng.uniform(-1, 1, 2).astype(np.float32))
        n += 1
        if term or trunc:
            env.reset(seed=n)
    dt = time.time() - t0
    print(f"\nSpeed (Stage B, random policy, oracle detector, render included): {n / dt:.1f} attempts/s")


def baselines() -> None:
    print("\nScripted baselines, Stage B layouts, 60 episodes per row (cap 100 attempts):")
    for name, pol in (("box centre", box_centre), ("random pixel in box", random_in_box)):
        for tgt in ("block", "banana"):
            env = MujocoGraspEnv(stage="B", targets=(tgt,))
            out = run_episodes(env, pol, 60, seed=1)
            print(f"  {name:20s} {tgt:7s} first-try {100 * out['first_try_rate']:5.1f}%  "
                  f"mean attempts {out['mean_attempts']:6.2f}  mean return {out['mean_return']:6.2f}")


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/m3")
    out.mkdir(parents=True, exist_ok=True)
    heatmaps(out)
    speed()
    baselines()
