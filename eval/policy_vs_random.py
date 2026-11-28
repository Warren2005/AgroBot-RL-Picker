"""Is a trained Stage B policy better than random clicks? Same unseen scenes, same measure for both.

For each target class, over unseen scenes: the probability that one sampled action hits (no physics, so it
is quick), for a uniformly random click in the box and for the trained policy, plus the expected attempts
per episode that probability implies for a retry loop capped at 100:  (1 - (1 - p)^100) / p.
Per-scene averaging matters: pooling attempts across episodes lets stuck scenes (100 attempts each)
dominate and makes any policy look worse than it is (SPEC.md, M4 findings).

The policy is evaluated on the first attempt of an episode (memory channel empty). Retries with memory are
measured by the real rollouts in summary.json (`eval.mean_attempts_by_target`).

    python eval/policy_vs_random.py runs/m4_stageB_oracle_s0 runs/m4_stageB_oracle_warm_s0
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from envs.mujoco_grasp import MujocoGraspEnv, action_to_pixel
from envs.sim_config import SimConfig
from rl.sac import SAC
from train.config import Config

CAP = 100


def p_hit(env, actions) -> float:
    hits = 0
    for a in actions:
        u, v = action_to_pixel(a, env._det)
        hits += env.grasp_at_pixel(u, v, physics=False)[0]
    return hits / len(actions)


def expected_attempts(p: float, floor: float) -> float:
    p = max(p, floor)  # a measured 0 only means "below the resolution of the sample"
    return (1 - (1 - p) ** CAP) / p


def run(run_dir: str, scenes: int = 24, samples: int = 150) -> dict:
    cfg = Config.from_yaml(Path(run_dir) / "config.yaml")
    sac = SAC(device="cpu", in_channels=2 if cfg.memory else 1, modes=cfg.policy_modes)
    sac.load_networks(torch.load(Path(run_dir) / "final.pt", weights_only=False))
    env = MujocoGraspEnv(stage="B", appearance_seed=900 + cfg.seed, memory=cfg.memory,
                          sim=SimConfig(banana_tube=cfg.banana_tube))
    rng = np.random.default_rng(cfg.seed + 77)
    res = {"banana": [], "block": []}
    for i in range(400):
        obs, info = env.reset(seed=9000 + i)
        t = info["target"]
        if len(res[t]) >= scenes:
            if all(len(v) >= scenes for v in res.values()):
                break
            continue
        res[t].append((p_hit(env, rng.uniform(-1, 1, (samples, 2))),
                       p_hit(env, [sac.act(obs) for _ in range(samples)]),
                       p_hit(env, [sac.act(obs, deterministic=True)])))
    out = {"run": Path(run_dir).name}
    floor = 0.5 / samples
    for t, v in res.items():
        a = np.array(v)
        out[t] = {"scenes": len(a), "p_random": float(a[:, 0].mean()), "p_policy": float(a[:, 1].mean()),
                  "p_policy_deterministic": float(a[:, 2].mean()),
                  "exp_attempts_random": float(np.mean([expected_attempts(p, floor) for p in a[:, 0]])),
                  "exp_attempts_policy": float(np.mean([expected_attempts(p, floor) for p in a[:, 1]])),
                  "scenes_policy_below_2pct": int((a[:, 1] < 0.02).sum()),
                  "scenes_policy_above_30pct": int((a[:, 1] > 0.30).sum())}
    (Path(run_dir) / "policy_vs_random.json").write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    a = ap.parse_args()
    for rd in a.runs:
        o = run(rd)
        for t in ("banana", "block"):
            r = o[t]
            print(f"{o['run']:34s} {t:6s} p(hit) random {100*r['p_random']:5.1f}% policy {100*r['p_policy']:5.1f}% "
                  f"(deterministic {100*r['p_policy_deterministic']:5.1f}%) | exp.attempts random {r['exp_attempts_random']:5.1f} "
                  f"policy {r['exp_attempts_policy']:5.1f} | stuck(<2%) {r['scenes_policy_below_2pct']}/{r['scenes']} "
                  f"good(>30%) {r['scenes_policy_above_30pct']}/{r['scenes']}")
