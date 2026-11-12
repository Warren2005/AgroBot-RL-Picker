"""Success heatmap: evaluate the suction success rule at every pixel of the target's box (M3 gate)."""
from __future__ import annotations

import numpy as np

from perception.state import crop_window


def success_heatmap(env, physics: bool = False) -> dict:
    """Returns {'mask': bool (h, w), 'window': (u0, v0, w, h), 'reasons': (h, w) object array}."""
    t = crop_window(env._det, env.sim.width, env.sim.height)
    mask = np.zeros((t.h, t.w), dtype=bool)
    reasons = np.empty((t.h, t.w), dtype=object)
    for j in range(t.h):
        for i in range(t.w):
            ok, info = env.grasp_at_pixel(t.u0 + i + 0.5, t.v0 + j + 0.5, physics=physics)
            mask[j, i], reasons[j, i] = ok, info["reason"]
    return {"mask": mask, "window": (t.u0, t.v0, t.w, t.h), "reasons": reasons}


def action_grid_success(env, n: int = 33, physics: bool = False) -> np.ndarray:
    """Success of the grasp for every action on an n x n grid over [-1, 1]^2.
    Returns bool (n, n) indexed [i (a2 / v), j (a1 / u)]. This is the success map in the learner's
    own action space."""
    from envs.mujoco_grasp import action_to_pixel
    lin = np.linspace(-1.0, 1.0, n)
    out = np.zeros((n, n), dtype=bool)
    for i, a2 in enumerate(lin):
        for j, a1 in enumerate(lin):
            u, v = action_to_pixel((a1, a2), env._det)
            out[i, j] = env.grasp_at_pixel(u, v, physics=physics)[0]
    return out
