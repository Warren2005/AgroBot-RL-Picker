"""Click-the-spot toy (PLAN.md M2): the smallest image-in, pixel-out problem that looks like grasping.

A bright disc sits at a random place on a 64x64 image. The action in [-1,1]^2 maps linearly
to a pixel (Eq. 8-10 shape, without the box crop); it hits if within `radius` px of the disc
centre. Reward and termination follow Eq. 11, so the retry loop is the same as in grasping.
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from envs.common import episode_end, grasp_reward

SIZE = 64


class ClickToyEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, max_attempts: int = 20, radius: float = 6.0, disc_radius: int = 4):
        self.max_attempts, self.radius, self.disc_radius = max_attempts, radius, disc_radius
        self.observation_space = spaces.Box(0, 255, shape=(SIZE, SIZE, 1), dtype=np.uint8)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        self._attempt = 0
        self._centre = np.zeros(2)
        self._obs = np.zeros((SIZE, SIZE, 1), np.uint8)

    @staticmethod
    def action_to_pixel(action) -> np.ndarray:
        return (np.asarray(action, dtype=np.float64) + 1.0) / 2.0 * (SIZE - 1)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self._attempt = 0
        margin = self.disc_radius + 2
        self._centre = self.np_random.uniform(margin, SIZE - 1 - margin, size=2)  # (u, v)
        v, u = np.mgrid[0:SIZE, 0:SIZE]
        disc = (u - self._centre[0]) ** 2 + (v - self._centre[1]) ** 2 <= self.disc_radius ** 2
        self._obs = (disc[..., None] * 255).astype(np.uint8)
        return self._obs.copy(), {"attempt": 0}

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        assert action.shape == (2,) and np.all(np.abs(action) <= 1.0 + 1e-6), action
        self._attempt += 1
        pixel = self.action_to_pixel(action)
        success = bool(np.hypot(*(pixel - self._centre)) <= self.radius)
        terminated, truncated = episode_end(success, self._attempt, self.max_attempts)
        info = {"attempt": self._attempt, "success": success, "grasp_pixel": tuple(pixel)}
        return self._obs.copy(), grasp_reward(success, self._attempt), terminated, truncated, info
