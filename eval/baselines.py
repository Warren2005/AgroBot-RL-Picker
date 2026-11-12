"""Scripted baselines for comparison with the learned policy (PLAN.md, M3 and M6)."""
from __future__ import annotations

import numpy as np


def box_centre(obs, rng) -> np.ndarray:
    return np.zeros(2, dtype=np.float32)


def random_in_box(obs, rng) -> np.ndarray:
    return rng.uniform(-1.0, 1.0, size=2).astype(np.float32)


def run_episodes(env, policy, n_episodes: int, seed: int = 0, options_fn=None) -> dict:
    """Run full episodes (retries until success or the attempt cap). Returns summary statistics."""
    rng = np.random.default_rng(seed)
    returns, attempts, first_try = [], [], []
    for ep in range(n_episodes):
        obs, info = env.reset(seed=seed * 100_000 + ep, options=options_fn(ep) if options_fn else None)
        total, done = 0.0, False
        while not done:
            obs, r, term, trunc, info = env.step(policy(obs, rng))
            total += r
            done = term or trunc
        returns.append(total)
        attempts.append(info["attempt"])
        first_try.append(float(info["success"] and info["attempt"] == 1))
    return {"mean_return": float(np.mean(returns)), "mean_attempts": float(np.mean(attempts)),
            "first_try_rate": float(np.mean(first_try)), "returns": returns, "attempts": attempts}
