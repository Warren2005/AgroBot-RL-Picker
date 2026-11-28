"""Soft Actor-Critic (paper Eqs. 1-7; SPEC.md section 7).

One `update(batch)` does: critic step, actor step, (optional) alpha step, Polyak update.
"""
from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn.functional as F

from rl.networks import Actor, Critic, MixActor


class SAC:
    def __init__(self, act_dim: int = 2, obs_dim: int | None = None, *, lr: float = 1e-3,
                 gamma: float = 0.99, tau: float = 0.005, alpha: float = 0.01,
                 auto_alpha: bool = False, device: str = "cpu", in_channels: int = 1,
                 target_entropy: float | None = None, modes: int = 1,
                 obs_scale: float | None = None, shared_encoder: bool = False, activation: str = "relu",
                 encoder_lr_mult: float = 1.0):
        """obs_scale, shared_encoder, activation and encoder_lr_mult are the encoder-fix switches
        (docs/encoder_fix.md). Defaults are the paper's: obs / 255 input, one encoder per network, ReLU."""
        self.device = torch.device(device)
        self.image = obs_dim is None
        self.gamma, self.tau, self.auto_alpha = gamma, tau, auto_alpha
        self.obs_scale = obs_scale
        self.actor = (Actor(act_dim, obs_dim, in_channels, activation) if modes == 1
                      else MixActor(act_dim, obs_dim, in_channels, modes, activation)).to(self.device)
        self.modes = modes
        self.q1, self.q2 = (Critic(act_dim, obs_dim, in_channels, activation).to(self.device),
                            Critic(act_dim, obs_dim, in_channels, activation).to(self.device))
        self.shared_encoder = shared_encoder and self.image
        if self.shared_encoder:
            # One encoder for all three online networks, trained by the critic loss only; the actor reads
            # detached features (as in SAC-AE / DrQ). Each target critic keeps its own Polyak copy.
            self.q2.encoder = self.q1.encoder
            self.actor.encoder = self.q1.encoder
            self.actor.detach_encoder = True
        self.q1_t, self.q2_t = copy.deepcopy(self.q1), copy.deepcopy(self.q2)
        for p in [*self.q1_t.parameters(), *self.q2_t.parameters()]:
            p.requires_grad_(False)
        enc_ids = {id(p) for net in (self.actor, self.q1, self.q2) for p in net.encoder.parameters()}

        def groups(params):
            seen, enc, rest = set(), [], []
            for p in params:
                if id(p) in seen:
                    continue
                seen.add(id(p))
                (enc if id(p) in enc_ids else rest).append(p)
            out = [{"params": rest, "lr": lr}]
            if enc:
                out.append({"params": enc, "lr": lr * encoder_lr_mult})
            return out

        actor_params = [p for n, p in self.actor.named_parameters()
                        if not (self.shared_encoder and n.startswith("encoder."))]
        self.actor_opt = torch.optim.Adam(groups(actor_params), lr=lr)
        self.critic_opt = torch.optim.Adam(groups([*self.q1.parameters(), *self.q2.parameters()]), lr=lr)
        self.log_alpha = torch.tensor(float(np.log(max(alpha, 1e-8))), device=self.device, requires_grad=auto_alpha)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=lr) if auto_alpha else None
        self.target_entropy = -float(act_dim) if target_entropy is None else float(target_entropy)

    @property
    def alpha(self) -> float:
        return float(self.log_alpha.detach().exp())

    def _prep(self, obs) -> torch.Tensor:
        """uint8 HxWx1 (or batch of them) -> float NCHW in [0,1]; vectors pass through."""
        x = torch.as_tensor(obs, device=self.device)
        if not self.image:
            return x.float()
        # paper default: obs / 255 (inputs near 0.5, objects a few tens of levels away). obs_scale centres on
        # the median level (127.5) and divides by obs_scale, so a 6 cm block top is about +/-1.
        x = x.float() / 255.0 if self.obs_scale is None else (x.float() - 127.5) / self.obs_scale
        if x.dim() == 3:
            x = x.unsqueeze(0)
        return x.permute(0, 3, 1, 2)

    @torch.no_grad()
    def act(self, obs, deterministic: bool = False) -> np.ndarray:
        single = np.ndim(obs) == (3 if self.image else 1)
        x = self._prep(obs)
        if single and not self.image:
            x = x.unsqueeze(0)
        a, _ = self.actor.sample(x, deterministic)
        a = a.cpu().numpy()
        return a[0] if single else a

    def update(self, batch: dict[str, torch.Tensor]) -> dict[str, float]:
        s, a = self._prep(batch["obs"]), batch["act"].to(self.device)
        r, d = batch["rew"].to(self.device), batch["done"].to(self.device)
        s2 = self._prep(batch["next_obs"])
        alpha = self.log_alpha.exp().detach()

        with torch.no_grad():
            a2, logp2 = self.actor.sample(s2)
            q_t = torch.min(self.q1_t(s2, a2), self.q2_t(s2, a2)) - alpha * logp2
            y = r + self.gamma * (1.0 - d) * q_t
        q1, q2 = self.q1(s, a), self.q2(s, a)
        critic_loss = F.mse_loss(q1, y) + F.mse_loss(q2, y)
        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()

        # The actor step needs gradients through the critics to the action, not into their weights.
        self._critics_require_grad(False)
        if self.modes == 1:
            a_new, logp = self.actor.sample(s)
            q_new = torch.min(self.q1(s, a_new), self.q2(s, a_new))
            actor_loss = (alpha * logp - q_new).mean()
        else:  # exact expectation over mixture components
            a_new, logp_k, w = self.actor.sample_each(s)
            q_new = torch.min(self.q1(s, a_new), self.q2(s, a_new))
            actor_loss = (w * (alpha * logp_k - q_new)).sum(-1).mean()
            logp = (w * logp_k).sum(-1)
        self.actor_opt.zero_grad()
        actor_loss.backward()
        self.actor_opt.step()
        self._critics_require_grad(True)

        if self.auto_alpha:
            alpha_loss = -(self.log_alpha * (logp.detach() + self.target_entropy)).mean()
            self.alpha_opt.zero_grad()
            alpha_loss.backward()
            self.alpha_opt.step()

        self._polyak()
        return {"critic_loss": critic_loss.item(), "actor_loss": actor_loss.item(),
                "q_mean": q1.mean().item(), "entropy": -logp.mean().item(), "alpha": self.alpha}

    def _critics_require_grad(self, flag: bool) -> None:
        for p in [*self.q1.parameters(), *self.q2.parameters()]:
            p.requires_grad_(flag)

    @torch.no_grad()
    def _polyak(self) -> None:
        for net, tgt in ((self.q1, self.q1_t), (self.q2, self.q2_t)):
            for p, pt in zip(net.parameters(), tgt.parameters()):
                pt.mul_(1.0 - self.tau).add_(p, alpha=self.tau)

    def state_dict(self) -> dict:
        return {k: getattr(self, k).state_dict() for k in
                ("actor", "q1", "q2", "q1_t", "q2_t", "actor_opt", "critic_opt")} | {
            "log_alpha": self.log_alpha.detach().cpu()}

    def load_networks(self, d: dict) -> None:
        """Take only the five networks from a saved state (optimizers and alpha start fresh)."""
        for k in ("actor", "q1", "q2", "q1_t", "q2_t"):
            net = getattr(self, k)
            sd = dict(d[k])
            for name, p in net.state_dict().items():
                if name not in sd:  # a head the source does not have (the mixture's weights): keep its own start
                    sd[name] = p
                    continue
                src = sd[name]
                if k == "actor" and name.split(".")[0] in ("mean", "log_std") and src.shape != p.shape:
                    reps = p.shape[0] // src.shape[0]  # single-Gaussian head -> K copies (one per component)
                    sd[name] = src.repeat(reps, *([1] * (src.dim() - 1)))
                    if name.startswith("mean") and name.endswith("bias"):  # break the symmetry between components
                        sd[name] = sd[name] + 0.5 * torch.randn_like(sd[name])
                    continue
                if src.dim() == 4 and src.shape[1] < p.shape[1]:  # first conv gained input channels:
                    padded = torch.zeros_like(p)                  # old ones copied, new ones start at zero,
                    padded[:, :src.shape[1]] = src                # so the starting policy is unchanged
                    sd[name] = padded
            net.load_state_dict(sd)

    def load_state_dict(self, d: dict) -> None:
        for k in ("actor", "q1", "q2", "q1_t", "q2_t", "actor_opt", "critic_opt"):
            getattr(self, k).load_state_dict(d[k])
        self.log_alpha.data.copy_(d["log_alpha"])
