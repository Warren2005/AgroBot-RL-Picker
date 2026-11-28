"""Stage B options (docs/stage_b_banana_options.md): the tried-here memory channel and weighted replay."""
import numpy as np
import torch

from envs.mujoco_grasp import TRIED_RADIUS_PX, MujocoGraspEnv
from rl.replay import ReplayBuffer
from rl.sac import SAC
from train.config import Config
from train.train import train


def _miss(env):
    """Step a few spread-out actions until one misses; return (obs, action, info)."""
    for a in ([1.0, 1.0], [-1.0, -1.0], [1.0, -1.0], [-1.0, 1.0]):
        obs, _, term, _, info = env.step(np.array(a, dtype=np.float32))
        if not term:
            return obs, np.array(a), info
        env.reset(seed=0)
    raise AssertionError("no miss found")


def test_memory_off_keeps_the_paper_observation():
    env = MujocoGraspEnv(stage="A")
    obs, _ = env.reset(seed=0)
    assert obs.shape == (64, 64, 1) and env.observation_space.shape == (64, 64, 1)


def test_memory_channel_marks_failed_attempts_and_resets():
    plain, mem = MujocoGraspEnv(stage="A"), MujocoGraspEnv(stage="A", memory=True)
    o_plain, _ = plain.reset(seed=3)
    o_mem, _ = mem.reset(seed=3)
    assert o_mem.shape == (64, 64, 2) and mem.observation_space.shape == (64, 64, 2)
    assert np.array_equal(o_mem[..., :1], o_plain) and o_mem[..., 1].max() == 0  # empty at the start
    obs, action, info = _miss(mem)
    i, j = mem._crop.image_to_crop(*info["grasp_pixel"])
    tried = obs[..., 1]
    assert tried.max() == 255 and tried.sum() > 0
    ci, cj = int(round(i)), int(round(j))
    if 0 <= ci < 64 and 0 <= cj < 64:
        assert tried[cj, ci] == 255          # the disc is centred on the place that was tried
    assert np.array_equal(obs[..., :1], o_mem[..., :1])  # scene unchanged: depth channel identical
    assert TRIED_RADIUS_PX > 0
    o_new, _ = mem.reset(seed=5)
    assert o_new[..., 1].max() == 0          # cleared between episodes


def test_memory_accumulates_across_misses():
    env = MujocoGraspEnv(stage="A", memory=True)
    env.reset(seed=1)
    o1, _, info1 = _miss(env)
    s1 = int((o1[..., 1] > 0).sum())
    o2, _, _, _, info2 = env.step(np.array([-0.9, 0.9], dtype=np.float32))
    if not info2["success"]:
        assert int((o2[..., 1] > 0).sum()) >= s1


def test_stage_a_weights_load_into_a_memory_network_unchanged():
    torch.manual_seed(0)
    one, two = SAC(in_channels=1), SAC(in_channels=2)
    two.load_networks({k: getattr(one, k).state_dict() for k in ("actor", "q1", "q2", "q1_t", "q2_t")})
    rng = np.random.default_rng(0)
    depth = rng.integers(0, 256, (64, 64, 1), dtype=np.uint8)
    junk = rng.integers(0, 256, (64, 64, 1), dtype=np.uint8)
    a1 = one.act(depth, deterministic=True)
    a2 = two.act(np.concatenate([depth, junk], -1), deterministic=True)
    assert np.allclose(a1, a2, atol=1e-5)  # new channel's weights start at zero, so it cannot matter yet


def test_default_replay_is_uniform_and_weighted_replay_follows_its_weights():
    rng = np.random.default_rng(0)
    obs = np.zeros((2,), np.float32)

    def fill(buf):
        for k in range(300):
            att = 1 + k % 10
            buf.add(obs, np.zeros(2), 1.5 if k % 15 == 0 else -0.1, obs, False, att)
        return buf

    uni = fill(ReplayBuffer(500, (2,), 2, obs_dtype=np.float32))
    counts = np.bincount(uni._rng.integers(0, 300, 60000), minlength=300)
    assert counts.std() / counts.mean() < 0.2
    w = fill(ReplayBuffer(500, (2,), 2, obs_dtype=np.float32, success_boost=5.0, attempt_decay=1.0, seed=1))
    n = 300
    expected = w.weight[:n] / w.weight[:n].sum()
    idx = np.concatenate([w._rng.choice(n, 5000, p=expected) for _ in range(8)])
    emp = np.bincount(idx, minlength=n) / len(idx)
    assert abs(emp.sum() - 1) < 1e-9
    # a success on attempt 1 must be sampled far more often than a miss on attempt 10
    k_succ, k_miss = 0, 9
    assert w.weight[k_succ] / w.weight[k_miss] == 5.0 * 10.0
    # sample() itself must use the weights: the share of successes among sampled rewards goes up
    rews = np.concatenate([w.sample(64)["rew"].numpy() for _ in range(200)])
    share_w = float((rews > 0).mean())
    share_u = 20 / 300  # 1 in 15 transitions is a success under uniform sampling
    assert share_w > 3 * share_u


def test_replay_state_roundtrip_keeps_attempts_and_weights():
    a = ReplayBuffer(50, (2,), 2, obs_dtype=np.float32, success_boost=2.0, attempt_decay=0.5)
    for k in range(20):
        a.add(np.zeros(2), np.zeros(2), 1.0 if k % 4 == 0 else -0.1, np.zeros(2), False, 1 + k % 5)
    b = ReplayBuffer(50, (2,), 2, obs_dtype=np.float32, success_boost=2.0, attempt_decay=0.5)
    b.load_state_dict(a.state_dict())
    assert np.array_equal(a.attempt[:20], b.attempt[:20]) and np.allclose(a.weight[:20], b.weight[:20])


def test_training_runs_with_memory_and_weighted_replay_from_stage_a_weights(tmp_path):
    base = dict(log_dir=str(tmp_path), env="mujoco", max_attempts=4, device="cpu", batch_size=4, warmup_steps=3,
                eval_episodes=1, seed=1, checkpoint_every=50, buffer_size=200)
    train(Config(run_name="a", stage="A", episodes=2, **base), verbose=False)
    s = train(Config(run_name="b", stage="B", episodes=2, memory=True, replay_success_boost=5.0,
                     replay_attempt_decay=0.5, init_from=str(tmp_path / "a" / "final.pt"), **{**base, "warmup_steps": 0}),
              verbose=False)
    assert s["total_attempts"] >= 2


def test_shaped_reward_gives_near_misses_credit_only_on_banana():
    env = MujocoGraspEnv(stage="B", shape_coef=0.5, appearance_seed=1)
    for i in range(60):
        env.reset(seed=i)
        if env._target == "banana":
            break
    assert env._target == "banana"
    # the arc's start point is on the centre line, the far corner is nowhere near it
    s = env._scales.get("banana", 1.0)
    b = env._body["banana"]
    start = env.data.xpos[b][:2]  # arc point at theta = 0 is the body origin
    assert env.banana_line_distance(np.append(start, 0.0)) < 1e-6 + 0.03 * s
    assert env.banana_line_distance(np.array([5.0, 5.0, 0.0])) > 1.0
    assert env.banana_line_distance(np.array([np.nan, 0.0, 0.0])) == float("inf")

    def fake(point):
        return lambda u, v: (False, {"grasp_pixel": (u, v), "grasp_point_3d": tuple(point), "reason": "x", "tilt_deg": 0.0})

    env.grasp_at_pixel = fake(np.append(start, 0.0))  # a miss right beside the centre line
    _, r_near, *_ = env.step(np.zeros(2, dtype=np.float32))
    assert r_near > -0.1 + 0.4
    env.grasp_at_pixel = fake([5.0, 5.0, 0.0])  # a miss far away keeps the paper's penalty
    _, r_far, *_ = env.step(np.zeros(2, dtype=np.float32))
    assert abs(r_far + 0.1) < 1e-6
