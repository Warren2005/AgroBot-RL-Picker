"""Per-object success of a trained policy against two reference clickers, on unseen scenes.

For each target object (trained or never seen in training), over unseen Stage B scenes, the chance that one
action hits (suction rule, no physics):
- random: a uniformly random click inside the detector box;
- centre: the box-centre click (action (0, 0)), which needs no image at all;
- policy: one sample of the stochastic policy; det: its single most likely action.
Expected attempts per episode with a 100-attempt cap: (1 - (1 - p)^100) / p, averaged per scene.
A policy that reads the image should beat the centre click on objects whose good spot is not the box centre.

    python eval/per_target.py runs/m4_stageB_oracle_sh_s0 [--targets block banana apple orange tomato lemon pear cup]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from envs.mujoco_grasp import MujocoGraspEnv, action_to_pixel
from envs.scene import CROPS
from envs.sim_config import SimConfig
from train.config import Config
from train.train import make_detector, make_sac

CAP = 100
ALL = ["block", "banana", *CROPS, "cup"]


def exp_attempts(p: np.ndarray, floor: float) -> float:
    p = np.maximum(p, floor)
    return float(np.mean((1 - (1 - p) ** CAP) / p))


def run(run_dir: str, targets=ALL, scenes: int = 16, samples: int = 100) -> dict:
    cfg = Config.from_yaml(Path(run_dir) / "config.yaml")
    sac = make_sac(cfg, 2 if cfg.memory else 1, device="cpu")
    sac.load_networks(torch.load(Path(run_dir) / "final.pt", weights_only=False))
    trained = set(cfg.targets or ["block", "banana"])
    detector = make_detector(cfg)  # a full-system (YOLO) run is judged with YOLO boxes
    out = {"run": Path(run_dir).name}
    for t in targets:
        env = MujocoGraspEnv(stage="B", appearance_seed=900 + cfg.seed, memory=cfg.memory, targets=(t,),
                             sim=SimConfig(banana_tube=cfg.banana_tube), detector=detector)
        rng = np.random.default_rng(cfg.seed + 77)
        rows = []
        for i in range(scenes):
            obs, _ = env.reset(seed=9000 + i)
            if env._det is None:  # the detector missed the target: every click fails
                rows.append((0.0, 0.0, 0.0, 0.0))
                continue
            hit = lambda acts: np.mean([env.grasp_at_pixel(*action_to_pixel(a, env._det), physics=False)[0]
                                        for a in acts])
            rows.append((hit(rng.uniform(-1, 1, (samples, 2))), hit([np.zeros(2)]),
                         hit([sac.act(obs) for _ in range(samples)]), hit([sac.act(obs, deterministic=True)])))
        r = np.array(rows)
        floor = 0.5 / samples
        out[t] = {"trained": t in trained, "random": float(r[:, 0].mean()), "centre": float(r[:, 1].mean()),
                  "policy": float(r[:, 2].mean()), "det": float(r[:, 3].mean()),
                  "attempts_random": exp_attempts(r[:, 0], floor), "attempts_policy": exp_attempts(r[:, 2], floor)}
    return out


def fmt(res: dict) -> str:
    lines = [res["run"]]
    for t, v in res.items():
        if t == "run":
            continue
        lines.append(f"  {t:7s} {'trained ' if v['trained'] else 'held-out'}  hit: random {v['random']:.2f} "
                     f"centre {v['centre']:.2f} policy {v['policy']:.2f} det {v['det']:.2f} | expected attempts "
                     f"random {v['attempts_random']:5.1f} policy {v['attempts_policy']:5.1f}")
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--targets", nargs="+", default=ALL)
    ap.add_argument("--scenes", type=int, default=16)
    a = ap.parse_args()
    for d in a.runs:
        res = run(d, a.targets, a.scenes)
        print(fmt(res), flush=True)
        (Path(d) / "per_target.json").write_text(json.dumps(res, indent=2))
