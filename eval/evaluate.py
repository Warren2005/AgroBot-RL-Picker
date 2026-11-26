"""Policy evaluation on scenes the training run never saw (SPEC.md section 11).

Two numbers, because the retry loop makes one number misleading:
- first-try success of the deterministic policy (a miss would just repeat the same action, so
  nothing past the first attempt is informative for it);
- mean attempts per episode of the stochastic policy, which is what training reports.
"""
from __future__ import annotations

import numpy as np


def evaluate(sac, env, episodes: int, seed: int) -> dict:
    first_try, attempts, solved, by_target, att_by_target = [], [], [], {}, {}
    for i in range(episodes):
        obs, info = env.reset(seed=seed + i)
        _, _, term, _, step_info = env.step(sac.act(obs, deterministic=True))
        first_try.append(float(step_info["success"]))
        by_target.setdefault(info.get("target", "all"), []).append(first_try[-1])

    for i in range(episodes):
        obs, info = env.reset(seed=seed + i)
        done = False
        while not done:
            obs, _, term, trunc, step_info = env.step(sac.act(obs))
            done = term or trunc
        attempts.append(step_info["attempt"])
        att_by_target.setdefault(info.get("target", "all"), []).append(attempts[-1])
        solved.append(float(step_info["success"]))

    return {
        "episodes": episodes,
        "first_try_success": float(np.mean(first_try)),
        "first_try_by_target": {k: float(np.mean(v)) for k, v in by_target.items()},
        "mean_attempts": float(np.mean(attempts)),
        "mean_attempts_by_target": {k: float(np.mean(v)) for k, v in att_by_target.items()},
        "solved_within_cap": float(np.mean(solved)),
    }
