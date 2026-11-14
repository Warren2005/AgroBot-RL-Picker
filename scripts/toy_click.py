"""M2 gate: SAC learns the click-the-spot toy to over 90% first-try success.

Run at gamma=0.99 and gamma=0. The toy has no real future (the scene doesn't change),
so both should learn; a gap would point at the bootstrap code.
"""
import argparse
import json
import time

import numpy as np
import torch

from envs.click_toy import ClickToyEnv
from rl.replay import ReplayBuffer
from rl.sac import SAC


def first_try_success(sac, n=200, seed=10_000) -> float:
    env = ClickToyEnv()
    hits = 0
    for i in range(n):
        o, _ = env.reset(seed=seed + i)
        _, _, _, _, info = env.step(sac.act(o, deterministic=True))
        hits += info["success"]
    return hits / n


def run(gamma: float, seed: int, steps: int, device: str, warmup: int = 500):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    env = ClickToyEnv()
    sac = SAC(gamma=gamma, device=device)
    buf = ReplayBuffer(50_000, (64, 64, 1), 2, seed=seed)
    o, _ = env.reset(seed=seed)
    curve, t0 = [], time.time()
    for t in range(1, steps + 1):
        a = rng.uniform(-1, 1, 2).astype(np.float32) if t <= warmup else sac.act(o)
        o2, r, term, trunc, _ = env.step(a)
        buf.add(o, a, r, o2, term)
        o = env.reset()[0] if (term or trunc) else o2
        if t > warmup:
            sac.update(buf.sample(64, device))
        if t % 1000 == 0:
            curve.append((t, first_try_success(sac)))
            print(f"gamma {gamma} seed {seed} step {t} first-try {curve[-1][1]:.2f} ({time.time()-t0:.0f}s)", flush=True)
    return curve


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gammas", type=float, nargs="+", default=[0.99, 0.0])
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = ap.parse_args()
    final = {g: run(g, args.seed, args.steps, args.device)[-1][1] for g in args.gammas}
    print(json.dumps({str(k): v for k, v in final.items()}))
    print("GATE", "PASS" if all(v > 0.9 for v in final.values()) else "FAIL")
