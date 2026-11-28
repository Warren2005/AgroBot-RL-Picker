"""Which mixture component does a trained policy use for each object, and how good is each component?

For unseen scenes of each target: the mixture weights, and for every component the chance that one sample from
that component alone hits (no physics). Shows whether the block regression comes from the policy giving weight
to a component that is only good for the banana.

    python eval/mixture_diagnosis.py runs/m4_stageB_oracle_mix_s0
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from envs.mujoco_grasp import MujocoGraspEnv, action_to_pixel
from envs.sim_config import SimConfig
from rl.sac import SAC
from train.config import Config


def main(run_dir: str, scenes: int = 16, samples: int = 100) -> None:
    cfg = Config.from_yaml(Path(run_dir) / "config.yaml")
    sac = SAC(device="cpu", in_channels=2 if cfg.memory else 1, modes=cfg.policy_modes)
    sac.load_networks(torch.load(Path(run_dir) / "final.pt", weights_only=False))
    env = MujocoGraspEnv(stage="B", appearance_seed=900 + cfg.seed, memory=cfg.memory,
                         sim=SimConfig(banana_tube=cfg.banana_tube))
    res = {"banana": [], "block": []}
    for i in range(400):
        obs, info = env.reset(seed=9000 + i)
        t = info["target"]
        if len(res[t]) >= scenes:
            if all(len(v) >= scenes for v in res.values()):
                break
            continue
        x = sac._prep(obs)
        with torch.no_grad():
            mean, log_std, logits = sac.actor(x)
        w = torch.softmax(logits, -1)[0].numpy()
        hits = []
        for k in range(sac.modes):
            u = mean[0, k] + log_std[0, k].exp() * torch.randn(samples, 2)
            acts = torch.tanh(u).numpy()
            hits.append(np.mean([env.grasp_at_pixel(*action_to_pixel(a, env._det), physics=False)[0] for a in acts]))
        res[t].append((w, np.array(hits)))
    name = Path(run_dir).name
    for t, rows in res.items():
        W = np.stack([r[0] for r in rows]); H = np.stack([r[1] for r in rows])
        mixed = (W * H).sum(1).mean()
        best = H.max(1).mean()
        print(f"{name:34s} {t:6s} mean weights {np.round(W.mean(0), 2)}  per-component p(hit) {np.round(H.mean(0), 2)}  "
              f"mixture p(hit) {mixed:.2f}  best-component-per-scene {best:.2f}  "
              f"scenes where top-weight comp is not the best: {int((W.argmax(1) != H.argmax(1)).sum())}/{len(rows)}")


if __name__ == "__main__":
    for d in sys.argv[1:]:
        main(d)
