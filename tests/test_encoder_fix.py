"""Encoder-fix switches (docs/encoder_fix.md): defaults unchanged, shared encoder wiring, input scaling."""
import numpy as np
import torch

from rl.replay import ReplayBuffer
from rl.sac import SAC
from rl.networks import n_params


def _batch(n=16, seed=0):
    rng = np.random.default_rng(seed)
    buf = ReplayBuffer(100, (64, 64, 1), 2, seed=0)
    for _ in range(n):
        buf.add(rng.integers(100, 160, (64, 64, 1), dtype=np.uint8), rng.uniform(-1, 1, 2).astype(np.float32),
                float(rng.choice([-0.1, 1.5])), rng.integers(100, 160, (64, 64, 1), dtype=np.uint8), False)
    return buf.sample(n)


def test_defaults_are_the_paper_network():
    sac = SAC()
    assert sac.obs_scale is None and not sac.shared_encoder
    assert n_params(sac.actor) == 633_892 and n_params(sac.q1) == 633_825
    assert sac.actor.encoder is not sac.q1.encoder


def test_obs_scale_centres_and_scales_the_input():
    sac = SAC(obs_scale=32.0)
    x = sac._prep(np.full((64, 64, 1), 127.5 + 32, dtype=np.float32))
    assert torch.allclose(x, torch.ones_like(x))
    assert torch.allclose(SAC()._prep(np.full((64, 64, 1), 255, dtype=np.uint8)), torch.ones(1, 1, 64, 64))


def test_shared_encoder_is_one_module_trained_by_the_critic_only():
    sac = SAC(shared_encoder=True)
    assert sac.actor.encoder is sac.q1.encoder is sac.q2.encoder
    assert sac.q1_t.encoder is not sac.q1.encoder and sac.q1_t.encoder is not sac.q2_t.encoder
    actor_ids = {id(p) for g in sac.actor_opt.param_groups for p in g["params"]}
    assert not actor_ids & {id(p) for p in sac.q1.encoder.parameters()}
    critic_params = [p for g in sac.critic_opt.param_groups for p in g["params"]]
    assert len(critic_params) == len({id(p) for p in critic_params})  # shared encoder listed once

    # the actor loss alone must not reach the encoder
    s = sac._prep(_batch()["obs"])
    a, logp = sac.actor.sample(s)
    (logp.mean() - a.sum()).backward()
    assert all(p.grad is None for p in sac.q1.encoder.parameters())


def test_shared_encoder_update_moves_encoder_and_targets_only_by_polyak():
    sac = SAC(shared_encoder=True, obs_scale=32.0, activation="leaky", encoder_lr_mult=0.5)
    enc0 = [p.detach().clone() for p in sac.q1.encoder.parameters()]
    tgt0 = [p.detach().clone() for p in sac.q1_t.parameters()]
    stats = sac.update(_batch())
    assert all(np.isfinite(v) for v in stats.values())
    assert any(not torch.equal(p, q) for p, q in zip(sac.q1.encoder.parameters(), enc0))
    for p_t, p0, p in zip(sac.q1_t.parameters(), tgt0, sac.q1.parameters()):
        assert torch.allclose(p_t, 0.995 * p0 + 0.005 * p.detach(), atol=1e-6)


def test_encoder_lr_mult_sets_a_separate_group():
    sac = SAC(encoder_lr_mult=0.1, lr=1e-3)
    lrs = sorted(g["lr"] for g in sac.critic_opt.param_groups)
    assert np.allclose(lrs, [1e-4, 1e-3])


def test_shared_run_weights_reload_into_the_same_architecture():
    a = SAC(shared_encoder=True, obs_scale=32.0)
    a.update(_batch())
    b = SAC(shared_encoder=True, obs_scale=32.0)
    b.load_networks({k: getattr(a, k).state_dict() for k in ("actor", "q1", "q2", "q1_t", "q2_t")})
    x = a._prep(_batch()["obs"])
    with torch.no_grad():
        assert torch.allclose(a.actor.sample(x, True)[0], b.actor.sample(x, True)[0])
    assert b.actor.encoder is b.q1.encoder
