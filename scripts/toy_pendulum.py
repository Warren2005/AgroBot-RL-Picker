"""M2 gate: the SAC code solves Pendulum-v1 (return above -200) on every seed.

Uses the vector variant of the paper's networks. Pendulum is a long-horizon task, so this
run uses automatic alpha (not the grasp task's fixed 0.01); it checks the update rule,
not the grasp hyperparameters.
"""
import argparse
import json

import gymnasium as gym
import numpy as np
import torch

from rl.replay import ReplayBuffer
from rl.sac import SAC


def evaluate(sac, env, episodes=10, seed=1000):
    rets = []
    for i in range(episodes):
        o, _ = env.reset(seed=seed + i)
        done, total = False, 0.0
        while not done:
            o, r, term, trunc, _ = env.step(2.0 * sac.act(o.astype(np.float32), deterministic=True))
            total += r
            done = term or trunc
        rets.append(total)
    return float(np.mean(rets))


def run(seed: int, steps: int, warmup: int = 1000) -> list[tuple[int, float]]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    env, eval_env = gym.make("Pendulum-v1"), gym.make("Pendulum-v1")
    sac = SAC(act_dim=1, obs_dim=3, lr=1e-3, gamma=0.99, tau=0.005, auto_alpha=True, alpha=0.2)
    buf = ReplayBuffer(100_000, (3,), 1, obs_dtype=np.float32, seed=seed)
    o, _ = env.reset(seed=seed)
    curve = []
    for t in range(1, steps + 1):
        a = rng.uniform(-1, 1, 1).astype(np.float32) if t <= warmup else sac.act(o.astype(np.float32))
        o2, r, term, trunc, _ = env.step(2.0 * a)
        buf.add(o, a, r, o2, term)
        o = o2
        if term or trunc:
            o, _ = env.reset()
        if t > warmup:
            sac.update(buf.sample(64))
        if t % 2500 == 0:
            curve.append((t, evaluate(sac, eval_env)))
            print(f"seed {seed} step {t} eval return {curve[-1][1]:.0f}", flush=True)
    return curve


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=15_000)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args()
    res = {s: run(s, args.steps) for s in args.seeds}
    final = {s: c[-1][1] for s, c in res.items()}
    print(json.dumps(final))
    print("GATE", "PASS" if all(v > -200 for v in final.values()) else "FAIL")
