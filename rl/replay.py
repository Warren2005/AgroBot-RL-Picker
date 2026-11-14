"""Uniform replay buffer. Image observations are stored as uint8 (SPEC.md section 7)."""
from __future__ import annotations

import numpy as np
import torch


class ReplayBuffer:
    def __init__(self, capacity: int, obs_shape: tuple[int, ...], act_dim: int = 2,
                 obs_dtype=np.uint8, seed: int = 0):
        self.capacity = capacity
        self.obs = np.zeros((capacity, *obs_shape), dtype=obs_dtype)
        self.next_obs = np.zeros((capacity, *obs_shape), dtype=obs_dtype)
        self.act = np.zeros((capacity, act_dim), dtype=np.float32)
        self.rew = np.zeros(capacity, dtype=np.float32)
        self.done = np.zeros(capacity, dtype=np.float32)  # 1 only for `terminated`, never for truncation
        self.size = 0
        self._ptr = 0
        self._rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return self.size

    def add(self, obs, act, rew, next_obs, done) -> None:
        i = self._ptr
        self.obs[i], self.act[i], self.rew[i] = obs, act, rew
        self.next_obs[i], self.done[i] = next_obs, float(done)
        self._ptr = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, device="cpu") -> dict[str, torch.Tensor]:
        idx = self._rng.integers(0, self.size, size=batch_size)
        t = lambda x: torch.from_numpy(x[idx]).to(device)
        return {"obs": t(self.obs), "act": t(self.act), "rew": t(self.rew),
                "next_obs": t(self.next_obs), "done": t(self.done)}

    def state_dict(self) -> dict:
        n = self.size
        return {"obs": self.obs[:n], "next_obs": self.next_obs[:n], "act": self.act[:n],
                "rew": self.rew[:n], "done": self.done[:n], "ptr": self._ptr, "size": n}

    def load_state_dict(self, d: dict) -> None:
        n = int(d["size"])
        self.obs[:n], self.next_obs[:n], self.act[:n] = d["obs"], d["next_obs"], d["act"]
        self.rew[:n], self.done[:n] = d["rew"], d["done"]
        self.size, self._ptr = n, int(d["ptr"]) % self.capacity
