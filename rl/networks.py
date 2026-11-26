"""SAC networks (SPEC.md section 6, paper Figure 7).

Image variant: the paper's 64x64x1 conv encoder. Vector variant: the same FC stack
on a state vector, used only for the Pendulum sanity check.
Every network owns its encoder (Fig. 7 draws separate ones).
"""
from __future__ import annotations

import torch
from torch import nn

LOG_STD_MIN, LOG_STD_MAX = -20.0, 2.0
EPS = 1e-6


def conv_encoder(in_channels: int = 1) -> nn.Sequential:
    """64x64x1 -> 15x15x32 -> 6x6x64 -> 4x4x64 -> 1024. No padding."""
    return nn.Sequential(
        nn.Conv2d(in_channels, 32, 8, stride=4), nn.ReLU(),
        nn.Conv2d(32, 64, 4, stride=2), nn.ReLU(),
        nn.Conv2d(64, 64, 3, stride=1), nn.ReLU(),
        nn.Flatten(),
    )


ENCODER_OUT = 1024


def _encoder(obs_dim: int | None, in_channels: int = 1) -> tuple[nn.Module, int]:
    """obs_dim None -> image encoder; otherwise identity on a vector of that size."""
    if obs_dim is None:
        return conv_encoder(in_channels), ENCODER_OUT
    return nn.Identity(), obs_dim


class Actor(nn.Module):
    """Squashed-Gaussian policy: a = tanh(mu + sigma * eps)."""

    def __init__(self, act_dim: int = 2, obs_dim: int | None = None, in_channels: int = 1):
        super().__init__()
        self.encoder, feat = _encoder(obs_dim, in_channels)
        self.fc1 = nn.Linear(feat, 512)
        self.fc2 = nn.Linear(512, 64)
        self.fc3 = nn.Linear(64, 64)
        self.mean = nn.Linear(64, act_dim)
        self.log_std = nn.Linear(64, act_dim)

    def forward(self, obs: torch.Tensor):
        h = torch.relu(self.fc1(self.encoder(obs)))
        h = torch.relu(self.fc2(h))
        h = torch.relu(self.fc3(h))
        return self.mean(h), self.log_std(h).clamp(LOG_STD_MIN, LOG_STD_MAX)

    def sample(self, obs: torch.Tensor, deterministic: bool = False):
        """Return (action in [-1,1], log pi(action|obs) summed over action dims)."""
        mean, log_std = self(obs)
        if deterministic:
            return torch.tanh(mean), None
        u = mean + log_std.exp() * torch.randn_like(mean)  # reparameterized
        return torch.tanh(u), squashed_log_prob(u, mean, log_std)


def squashed_log_prob(u: torch.Tensor, mean: torch.Tensor, log_std: torch.Tensor) -> torch.Tensor:
    """log pi(a) for a = tanh(u), u ~ N(mean, std): Gaussian log-density minus log|da/du|."""
    std = log_std.exp()
    gauss = -0.5 * ((u - mean) / std) ** 2 - log_std - 0.5 * torch.log(torch.tensor(2 * torch.pi))
    a = torch.tanh(u)
    return (gauss - torch.log(1 - a ** 2 + EPS)).sum(-1)


class Critic(nn.Module):
    """Q(s, a). The action joins after FC1, as in Fig. 7."""

    def __init__(self, act_dim: int = 2, obs_dim: int | None = None, in_channels: int = 1):
        super().__init__()
        self.encoder, feat = _encoder(obs_dim, in_channels)
        self.fc1 = nn.Linear(feat, 512)
        self.fc2 = nn.Linear(512 + act_dim, 64)
        self.fc3 = nn.Linear(64, 64)
        self.q = nn.Linear(64, 1)

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.fc1(self.encoder(obs)))
        h = torch.relu(self.fc2(torch.cat([h, act], dim=-1)))
        h = torch.relu(self.fc3(h))
        return self.q(h).squeeze(-1)


def n_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())
