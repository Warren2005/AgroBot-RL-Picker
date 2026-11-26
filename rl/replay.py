"""Uniform replay buffer. Image observations are stored as uint8 (SPEC.md section 7)."""
from __future__ import annotations

import numpy as np
import torch


class ReplayBuffer:
    def __init__(self, capacity: int, obs_shape: tuple[int, ...], act_dim: int = 2,
                 obs_dtype=np.uint8, seed: int = 0, success_boost: float = 1.0, attempt_decay: float = 0.0):
        """success_boost / attempt_decay switch on unequal sampling (docs/stage_b_banana_options.md, option 2):
        weight = success_boost^(reward > 0) / attempt^attempt_decay. The defaults sample uniformly."""
        self.capacity = capacity
        self.success_boost, self.attempt_decay = success_boost, attempt_decay
        self.weight = np.ones(capacity, dtype=np.float64)
        self.attempt = np.ones(capacity, dtype=np.int32)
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

    def _weight_of(self, rew: float, attempt: int) -> float:
        return (self.success_boost if rew > 0 else 1.0) / float(max(attempt, 1)) ** self.attempt_decay

    def add(self, obs, act, rew, next_obs, done, attempt: int = 1) -> None:
        i = self._ptr
        self.attempt[i], self.weight[i] = attempt, self._weight_of(rew, attempt)
        self.obs[i], self.act[i], self.rew[i] = obs, act, rew
        self.next_obs[i], self.done[i] = next_obs, float(done)
        self._ptr = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, device="cpu") -> dict[str, torch.Tensor]:
        if self.success_boost == 1.0 and self.attempt_decay == 0.0:
            idx = self._rng.integers(0, self.size, size=batch_size)
        else:
            w = self.weight[:self.size]
            idx = self._rng.choice(self.size, size=batch_size, p=w / w.sum())
        t = lambda x: torch.from_numpy(x[idx]).to(device)
        return {"obs": t(self.obs), "act": t(self.act), "rew": t(self.rew),
                "next_obs": t(self.next_obs), "done": t(self.done)}

    def state_dict(self) -> dict:
        n = self.size
        return {"obs": self.obs[:n], "next_obs": self.next_obs[:n], "act": self.act[:n],
                "rew": self.rew[:n], "done": self.done[:n], "attempt": self.attempt[:n],
                "ptr": self._ptr, "size": n}

    def load_state_dict(self, d: dict) -> None:
        n = int(d["size"])
        self.obs[:n], self.next_obs[:n], self.act[:n] = d["obs"], d["next_obs"], d["act"]
        self.rew[:n], self.done[:n] = d["rew"], d["done"]
        if "attempt" in d:
            self.attempt[:n] = d["attempt"]
        self.weight[:n] = [self._weight_of(r, a) for r, a in zip(self.rew[:n], self.attempt[:n])]
        self.size, self._ptr = n, int(d["ptr"]) % self.capacity
