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


def conv_encoder(in_channels: int = 1, activation: str = "relu") -> nn.Sequential:
    """64x64x1 -> 15x15x32 -> 6x6x64 -> 4x4x64 -> 1024. No padding.

    activation "leaky" (slope 0.01) is the encoder-fix experiment: a ReLU unit whose input stays negative
    gets no gradient and is dead for good; a leaky unit can recover (docs/encoder_fix.md)."""
    act = nn.ReLU if activation == "relu" else (lambda: nn.LeakyReLU(0.01))
    return nn.Sequential(
        nn.Conv2d(in_channels, 32, 8, stride=4), act(),
        nn.Conv2d(32, 64, 4, stride=2), act(),
        nn.Conv2d(64, 64, 3, stride=1), act(),
        nn.Flatten(),
    )


ENCODER_OUT = 1024


def _encoder(obs_dim: int | None, in_channels: int = 1, activation: str = "relu") -> tuple[nn.Module, int]:
    """obs_dim None -> image encoder; otherwise identity on a vector of that size."""
    if obs_dim is None:
        return conv_encoder(in_channels, activation), ENCODER_OUT
    return nn.Identity(), obs_dim


class _HasEncoder(nn.Module):
    def features(self, obs: torch.Tensor) -> torch.Tensor:
        f = self.encoder(obs)
        return f.detach() if self.detach_encoder else f


class Actor(_HasEncoder):
    """Squashed-Gaussian policy: a = tanh(mu + sigma * eps)."""

    def __init__(self, act_dim: int = 2, obs_dim: int | None = None, in_channels: int = 1,
                 activation: str = "relu"):
        super().__init__()
        self.encoder, feat = _encoder(obs_dim, in_channels, activation)
        self.detach_encoder = False  # True when the encoder is shared and trained by the critic only
        self.fc1 = nn.Linear(feat, 512)
        self.fc2 = nn.Linear(512, 64)
        self.fc3 = nn.Linear(64, 64)
        self.mean = nn.Linear(64, act_dim)
        self.log_std = nn.Linear(64, act_dim)

    def forward(self, obs: torch.Tensor):
        h = torch.relu(self.fc1(self.features(obs)))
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


def mixture_log_prob(u: torch.Tensor, mean: torch.Tensor, log_std: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
    """log of  sum_k w_k N(u; mean_k, std_k)  for samples u [B, M, D], components [B, K, D], logits [B, K].

    Each of the M samples is scored under the whole mixture; returns [B, M]."""
    diff = (u.unsqueeze(2) - mean.unsqueeze(1)) / log_std.exp().unsqueeze(1)           # [B, M, K, D]
    gauss = (-0.5 * diff ** 2 - log_std.unsqueeze(1) - 0.5 * torch.log(torch.tensor(2 * torch.pi))).sum(-1)
    return torch.logsumexp(torch.log_softmax(logits, -1).unsqueeze(1) + gauss, dim=-1)


class MixActor(_HasEncoder):
    """Mixture of K squashed Gaussians: a = tanh(u), u ~ sum_k w_k N(mean_k, std_k). Can aim at several
    separate places at once, which one Gaussian cannot (experiment X5, docs/stage_b_banana_options.md)."""

    def __init__(self, act_dim: int = 2, obs_dim: int | None = None, in_channels: int = 1, modes: int = 3,
                 activation: str = "relu"):
        super().__init__()
        self.modes, self.act_dim = modes, act_dim
        self.encoder, feat = _encoder(obs_dim, in_channels, activation)
        self.detach_encoder = False  # True when the encoder is shared and trained by the critic only
        self.fc1 = nn.Linear(feat, 512)
        self.fc2 = nn.Linear(512, 64)
        self.fc3 = nn.Linear(64, 64)
        self.mean = nn.Linear(64, modes * act_dim)
        self.log_std = nn.Linear(64, modes * act_dim)
        self.logit = nn.Linear(64, modes)
        nn.init.zeros_(self.logit.weight)
        nn.init.zeros_(self.logit.bias)  # equal weights to start

    def forward(self, obs: torch.Tensor):
        h = torch.relu(self.fc1(self.features(obs)))
        h = torch.relu(self.fc2(h))
        h = torch.relu(self.fc3(h))
        b = h.shape[0]
        return (self.mean(h).view(b, self.modes, self.act_dim),
                self.log_std(h).clamp(LOG_STD_MIN, LOG_STD_MAX).view(b, self.modes, self.act_dim), self.logit(h))

    def _squash_correction(self, a: torch.Tensor) -> torch.Tensor:
        return torch.log(1 - a ** 2 + EPS).sum(-1)

    def sample(self, obs: torch.Tensor, deterministic: bool = False):
        """One action per state: pick a component, then sample inside it. Returns (action, log pi(action))."""
        mean, log_std, logits = self(obs)
        if deterministic:
            k = logits.argmax(-1)
            return torch.tanh(mean[torch.arange(mean.shape[0]), k]), None
        k = torch.distributions.Categorical(logits=logits).sample()
        idx = torch.arange(mean.shape[0])
        u = mean[idx, k] + log_std[idx, k].exp() * torch.randn_like(mean[idx, k])
        a = torch.tanh(u)
        return a, mixture_log_prob(u.unsqueeze(1), mean, log_std, logits).squeeze(1) - self._squash_correction(a)

    def sample_each(self, obs: torch.Tensor):
        """One reparameterised sample from every component: (actions [B,K,D], log pi [B,K], weights [B,K]).
        The actor loss then takes the exact expectation over components: sum_k w_k * (alpha log pi - Q)."""
        mean, log_std, logits = self(obs)
        u = mean + log_std.exp() * torch.randn_like(mean)
        a = torch.tanh(u)
        return a, mixture_log_prob(u, mean, log_std, logits) - self._squash_correction(a), torch.softmax(logits, -1)


class Critic(_HasEncoder):
    """Q(s, a). The action joins after FC1, as in Fig. 7."""

    def __init__(self, act_dim: int = 2, obs_dim: int | None = None, in_channels: int = 1,
                 activation: str = "relu"):
        super().__init__()
        self.encoder, feat = _encoder(obs_dim, in_channels, activation)
        self.detach_encoder = False  # True when the encoder is shared and trained by the critic only
        self.fc1 = nn.Linear(feat, 512)
        self.fc2 = nn.Linear(512 + act_dim, 64)
        self.fc3 = nn.Linear(64, 64)
        self.q = nn.Linear(64, 1)

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        """act [B, A] gives Q [B]; act [B, K, A] scores K actions per state (one encoder pass) and gives [B, K]."""
        h = torch.relu(self.fc1(self.features(obs)))
        if act.dim() == 3:
            h = h.unsqueeze(1).expand(-1, act.shape[1], -1)
        h = torch.relu(self.fc2(torch.cat([h, act], dim=-1)))
        h = torch.relu(self.fc3(h))
        return self.q(h).squeeze(-1)


def n_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())
