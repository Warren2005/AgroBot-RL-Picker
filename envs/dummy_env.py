"""A stand-in GraspEnv with no physics: it exists so the training loop, logging and
checkpointing can be built and tested before the MuJoCo environment exists (PLAN.md, M1).

Observation: 64x64x1 uint8 "depth crop" (noise). Action: Box(-1, 1, (2,)).
A grasp "succeeds" when the action lands inside a hidden square, so a learner
could in principle improve on random play.
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from envs.common import MAX_ATTEMPTS, episode_end, grasp_reward


class DummyGraspEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, max_attempts: int = MAX_ATTEMPTS, success_half_width: float = 0.3):
        self.max_attempts = max_attempts
        self.success_half_width = success_half_width
        self.observation_space = spaces.Box(0, 255, shape=(64, 64, 1), dtype=np.uint8)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        self._attempt = 0
        self._target = np.zeros(2, dtype=np.float32)

    def _obs(self) -> np.ndarray:
        return self.np_random.integers(0, 256, size=(64, 64, 1), dtype=np.uint8)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self._attempt = 0
        self._target = self.np_random.uniform(-0.7, 0.7, size=2).astype(np.float32)
        return self._obs(), {"attempt": 0}

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        assert action.shape == (2,) and np.all(np.abs(action) <= 1.0 + 1e-6), action
        self._attempt += 1
        success = bool(np.all(np.abs(action - self._target) <= self.success_half_width))
        reward = grasp_reward(success, self._attempt)
        terminated, truncated = episode_end(success, self._attempt, self.max_attempts)
        info = {
            "attempt": self._attempt,
            "success": success,
            "grasp_pixel": (0.0, 0.0),
            "grasp_point_3d": (0.0, 0.0, 0.0),
        }
        return self._obs(), reward, terminated, truncated, info
