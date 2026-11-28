"""X5: the mixture actor (docs/stage_b_banana_options.md). Checks of the maths first, then of the plumbing."""
import numpy as np
import torch

from rl.networks import MixActor, mixture_log_prob, squashed_log_prob
from rl.replay import ReplayBuffer
from rl.sac import SAC


def test_mixture_log_prob_matches_hand_computation():
    u = torch.tensor([[[0.3, -0.2]]])
    mean = torch.tensor([[[0.0, 0.0], [1.0, 1.0]]])
    log_std = torch.log(torch.tensor([[[0.5, 0.5], [0.3, 0.8]]]))
    logits = torch.log(torch.tensor([[0.3, 0.7]]))

    def pdf(m, s):
        z = (u[0, 0].numpy() - np.array(m)) / np.array(s)
        return float(np.prod(np.exp(-0.5 * z ** 2) / (np.array(s) * np.sqrt(2 * np.pi))))

    want = np.log(0.3 * pdf([0, 0], [0.5, 0.5]) + 0.7 * pdf([1, 1], [0.3, 0.8]))
    assert abs(mixture_log_prob(u, mean, log_std, logits).item() - want) < 1e-5


def test_one_component_mixture_equals_the_single_gaussian():
    torch.manual_seed(0)
    mean, log_std = torch.randn(4, 2), torch.randn(4, 2) * 0.3
    u = mean + log_std.exp() * torch.randn(4, 2)
    mix = mixture_log_prob(u.unsqueeze(1), mean.unsqueeze(1), log_std.unsqueeze(1), torch.zeros(4, 1)).squeeze(1)
    single = squashed_log_prob(u, mean, log_std) + torch.log(1 - torch.tanh(u) ** 2 + 1e-6).sum(-1)
    assert torch.allclose(mix, single, atol=1e-5)


def test_mixture_density_integrates_to_one():
    """Monte Carlo: E_{u ~ uniform box}[density * box_volume] = 1 for a two-component mixture."""
    mean = torch.tensor([[[-1.0, 0.0], [1.5, 0.5]]])
    log_std = torch.log(torch.tensor([[[0.4, 0.4], [0.5, 0.3]]]))
    logits = torch.tensor([[0.2, -0.4]])
    u = (torch.rand(1, 200_000, 2) - 0.5) * 12.0
    dens = mixture_log_prob(u, mean, log_std, logits).exp()
    assert abs(dens.mean().item() * 144.0 - 1.0) < 0.03


def test_sample_each_shapes_and_weights():
    actor = MixActor(modes=3)
    a, logp, w = actor.sample_each(torch.rand(5, 1, 64, 64))
    assert a.shape == (5, 3, 2) and logp.shape == (5, 3) and w.shape == (5, 3)
    assert torch.allclose(w.sum(-1), torch.ones(5)) and a.abs().max() <= 1.0
    a1, lp1 = actor.sample(torch.rand(5, 1, 64, 64))
    assert a1.shape == (5, 2) and lp1.shape == (5,)
    ad, _ = actor.sample(torch.rand(5, 1, 64, 64), deterministic=True)
    assert ad.shape == (5, 2)


def _batch(n=16):
    rng = np.random.default_rng(0)
    buf = ReplayBuffer(100, (64, 64, 1), 2, seed=0)
    for _ in range(n):
        buf.add(rng.integers(0, 255, (64, 64, 1), dtype=np.uint8), rng.uniform(-1, 1, 2).astype(np.float32),
                -0.1, rng.integers(0, 255, (64, 64, 1), dtype=np.uint8), False)
    return buf.sample(n)


def test_mixture_update_runs_and_moves_every_head():
    sac = SAC(modes=3, auto_alpha=True, target_entropy=0.0)
    before = {n: p.detach().clone() for n, p in sac.actor.named_parameters() if n.startswith(("mean", "log_std", "logit"))}
    batch = _batch()
    for _ in range(3):
        stats = sac.update(batch)
    assert all(np.isfinite(v) for v in stats.values())
    assert sac.target_entropy == 0.0
    for n, p in sac.actor.named_parameters():
        if n in before:
            assert not torch.equal(p, before[n]), n


def test_stage_a_weights_tile_into_the_mixture():
    src = SAC()
    dst = SAC(modes=3)
    dst.load_networks({k: getattr(src, k).state_dict() for k in ("actor", "q1", "q2", "q1_t", "q2_t")})
    w_src, w_dst = src.actor.mean.weight, dst.actor.mean.weight
    for k in range(3):
        assert torch.equal(w_dst[2 * k:2 * k + 2], w_src)
    assert torch.equal(dst.actor.fc1.weight, src.actor.fc1.weight)
    assert torch.count_nonzero(dst.actor.logit.weight) == 0  # equal mixture weights to start


def test_stage_a_weights_tile_into_a_mixture_with_memory_channel():
    src = SAC()
    dst = SAC(modes=3, in_channels=2)
    dst.load_networks({k: getattr(src, k).state_dict() for k in ("actor", "q1", "q2", "q1_t", "q2_t")})
    assert torch.equal(dst.actor.encoder[0].weight[:, :1], src.actor.encoder[0].weight)
