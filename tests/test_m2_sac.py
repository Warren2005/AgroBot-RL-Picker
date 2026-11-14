"""M2: SAC networks, replay buffer and update rule (SPEC.md sections 6 and 7)."""
import numpy as np
import pytest
import torch

from rl.networks import Actor, Critic, conv_encoder, n_params, squashed_log_prob
from rl.replay import ReplayBuffer
from rl.sac import SAC


def test_encoder_shapes_and_param_count():
    enc = conv_encoder()
    x = torch.zeros(3, 1, 64, 64)
    h = x
    sizes = []
    for layer in enc:
        h = layer(h)
        sizes.append(tuple(h.shape[1:]))
    assert (32, 15, 15) in sizes and (64, 6, 6) in sizes and (64, 4, 4) in sizes
    assert h.shape == (3, 1024)
    assert n_params(enc) == 71_840


def test_network_param_counts_match_spec():
    assert n_params(Actor()) == 633_892
    assert n_params(Critic()) == 633_825


def test_actor_outputs_in_range_with_finite_logprob():
    torch.manual_seed(0)
    actor = Actor()
    obs = torch.rand(16, 1, 64, 64)
    a, logp = actor.sample(obs)
    assert a.shape == (16, 2) and logp.shape == (16,)
    assert a.abs().max() <= 1.0 and torch.isfinite(logp).all()
    det, none = actor.sample(obs, deterministic=True)
    assert none is None and det.abs().max() <= 1.0


def test_critic_shape():
    q = Critic()(torch.rand(5, 1, 64, 64), torch.rand(5, 2) * 2 - 1)
    assert q.shape == (5,)


def test_squashed_log_prob_matches_sample_histogram():
    """Density of a = tanh(u) from the formula must match the empirical density of samples."""
    torch.manual_seed(0)
    mean, log_std = torch.tensor([0.3]), torch.tensor([-0.4])
    u = mean + log_std.exp() * torch.randn(400_000, 1)
    a = torch.tanh(u).squeeze(-1).numpy()
    hist, edges = np.histogram(a, bins=40, range=(-0.9, 0.9), density=False)
    emp = hist / len(a) / (edges[1] - edges[0])
    centres = torch.from_numpy(0.5 * (edges[1:] + edges[:-1])).float().unsqueeze(-1)
    u_c = torch.atanh(centres)
    formula = squashed_log_prob(u_c, mean, log_std.expand_as(u_c)).exp().numpy()
    assert np.allclose(emp, formula, rtol=0.08, atol=0.01)


def test_log_prob_of_two_dims_is_a_sum():
    u, m, ls = torch.randn(4, 2), torch.zeros(4, 2), torch.zeros(4, 2)
    both = squashed_log_prob(u, m, ls)
    one = squashed_log_prob(u[:, :1], m[:, :1], ls[:, :1]) + squashed_log_prob(u[:, 1:], m[:, 1:], ls[:, 1:])
    assert torch.allclose(both, one, atol=1e-5)


def _filled_buffer(n=200, seed=0):
    rng = np.random.default_rng(seed)
    buf = ReplayBuffer(1000, (64, 64, 1), 2)
    for i in range(n):
        buf.add(rng.integers(0, 256, (64, 64, 1), dtype=np.uint8), rng.uniform(-1, 1, 2),
                rng.normal(), rng.integers(0, 256, (64, 64, 1), dtype=np.uint8), i % 7 == 0)
    return buf


def test_replay_stores_uint8_and_wraps():
    buf = ReplayBuffer(5, (4, 4, 1), 2)
    for i in range(8):
        buf.add(np.full((4, 4, 1), i, np.uint8), np.zeros(2), float(i), np.full((4, 4, 1), i, np.uint8), False)
    assert len(buf) == 5 and buf.obs.dtype == np.uint8
    assert sorted(buf.rew.tolist()) == [3.0, 4.0, 5.0, 6.0, 7.0]  # oldest three overwritten
    b = buf.sample(4)
    assert b["obs"].dtype == torch.uint8 and b["obs"].shape == (4, 4, 4, 1)


def test_replay_state_dict_roundtrip():
    buf = _filled_buffer(30)
    buf2 = ReplayBuffer(1000, (64, 64, 1), 2)
    buf2.load_state_dict(buf.state_dict())
    assert len(buf2) == 30 and np.array_equal(buf2.obs[:30], buf.obs[:30]) and buf2._ptr == buf._ptr


def test_target_nets_change_only_by_polyak():
    torch.manual_seed(0)
    sac = SAC(tau=0.1)
    batch = _filled_buffer().sample(16)
    before_t = [p.clone() for p in sac.q1_t.parameters()]
    before_q = [p.clone() for p in sac.q1.parameters()]
    sac.update(batch)
    for p, p_t0, p_q0 in zip(sac.q1_t.parameters(), before_t, before_q):
        assert not p.requires_grad and p.grad is None
    # target = (1 - tau) * old_target + tau * (critic AFTER its gradient step)
    for p_t, p_t0, p_q in zip(sac.q1_t.parameters(), before_t, sac.q1.parameters()):
        assert torch.allclose(p_t, 0.9 * p_t0 + 0.1 * p_q, atol=1e-6)
    assert any(not torch.equal(a, b) for a, b in zip(before_q, sac.q1.parameters()))  # critic did learn


def test_targets_start_equal_to_critics():
    sac = SAC()
    for a, b in zip(sac.q2.parameters(), sac.q2_t.parameters()):
        assert torch.equal(a, b)


def test_done_mask_blocks_bootstrap():
    """With done=1 the critic target is exactly the reward, whatever the target nets say."""
    torch.manual_seed(0)
    sac = SAC(obs_dim=4, lr=1e-2)
    buf = ReplayBuffer(64, (4,), 2, obs_dtype=np.float32)
    obs = np.ones(4, np.float32)
    for _ in range(64):
        buf.add(obs, np.array([0.2, -0.3]), 1.5, obs, True)
    batch = buf.sample(32)
    for _ in range(300):
        info = sac.update(batch)
    assert abs(info["q_mean"] - 1.5) < 0.1


def test_bootstrap_reaches_discounted_value():
    """Never-ending constant reward 1 with gamma 0.9 -> Q approaches 1 / (1 - 0.9) = 10."""
    torch.manual_seed(0)
    sac = SAC(obs_dim=4, lr=3e-3, gamma=0.9, tau=0.05, alpha=0.0)
    buf = ReplayBuffer(64, (4,), 2, obs_dtype=np.float32)
    obs = np.ones(4, np.float32)
    for _ in range(64):
        buf.add(obs, np.array([0.0, 0.0]), 1.0, obs, False)
    batch = buf.sample(32)
    for _ in range(1500):
        info = sac.update(batch)
    assert 8.5 < info["q_mean"] < 11.0, info["q_mean"]


def test_act_shapes():
    sac = SAC()
    obs = np.zeros((64, 64, 1), np.uint8)
    assert sac.act(obs).shape == (2,)
    assert sac.act(np.stack([obs, obs])).shape == (2, 2)
    assert np.abs(sac.act(obs, deterministic=True)).max() <= 1.0


def _fast_device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cpu"


def test_overfit_one_state():
    """One fixed image, reward peaks at a hidden action: the policy mean must move there.

    Full-size image networks; runs on MPS when present (about 20 s), CPU otherwise (minutes).
    """
    torch.manual_seed(0)
    dev = _fast_device()
    rng = np.random.default_rng(0)
    obs = rng.integers(0, 256, (64, 64, 1), dtype=np.uint8)
    best = np.array([0.5, -0.5], np.float32)
    sac = SAC(lr=1e-3, gamma=0.0, alpha=0.01, device=dev)
    buf = ReplayBuffer(2000, (64, 64, 1), 2)
    for _ in range(500):
        a = rng.uniform(-1, 1, 2).astype(np.float32)
        buf.add(obs, a, 1.5 - 3 * float(np.sum((a - best) ** 2)), obs, True)
    for _ in range(1100):
        sac.update(buf.sample(64, dev))
    a = sac.act(obs, deterministic=True)
    assert np.abs(a - best).max() < 0.3, a


def test_overfit_one_state_vector_variant():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    obs = np.array([0.3, -0.2, 0.9], np.float32)
    best = np.array([0.5, -0.5], np.float32)
    sac = SAC(obs_dim=3, lr=1e-3, gamma=0.0, alpha=0.01)
    buf = ReplayBuffer(2000, (3,), 2, obs_dtype=np.float32)
    for _ in range(500):
        a = rng.uniform(-1, 1, 2).astype(np.float32)
        buf.add(obs, a, 1.5 - 3 * float(np.sum((a - best) ** 2)), obs, True)
    for _ in range(3000):
        sac.update(buf.sample(64))
    assert np.abs(sac.act(obs, deterministic=True) - best).max() < 0.3


def test_checkpoint_roundtrip():
    sac, sac2 = SAC(), SAC()
    sac2.load_state_dict(sac.state_dict())
    obs = np.zeros((64, 64, 1), np.uint8)
    assert np.allclose(sac.act(obs, True), sac2.act(obs, True))


@pytest.mark.parametrize("auto", [False, True])
def test_update_runs_and_alpha_behaviour(auto):
    sac = SAC(auto_alpha=auto, alpha=0.2)
    a0 = sac.alpha
    batch = _filled_buffer().sample(16)
    for _ in range(3):
        info = sac.update(batch)
    assert all(np.isfinite(v) for v in info.values())
    assert (sac.alpha != a0) == auto
