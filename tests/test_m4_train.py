"""M4: the training loop, checkpoint/resume, stage chaining and the appearance schedule."""
import csv
import json

import numpy as np
import torch

from envs.mujoco_grasp import MujocoGraspEnv
from train.config import Config
from train.train import convergence, train


def _cfg(tmp_path, name="t", **kw):
    base = dict(run_name=name, log_dir=str(tmp_path), env="dummy", episodes=4, max_attempts=3, batch_size=8,
                warmup_steps=4, checkpoint_every=2, buffer_size=200, eval_episodes=0, seed=1)
    base.update(kw)
    return Config(**base)


def _rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def test_train_writes_all_artifacts(tmp_path):
    cfg = _cfg(tmp_path, eval_episodes=2)
    s = train(cfg, verbose=False)
    d = tmp_path / "t"
    for name in ("config.yaml", "episodes.csv", "ckpt.pt", "buffer.npz", "final.pt", "summary.json"):
        assert (d / name).exists(), name
    assert len(_rows(d / "episodes.csv")) == 4
    assert s["eval"]["episodes"] == 2 and json.loads((d / "summary.json").read_text())["episodes"] == 4


def test_resume_continues_without_gaps_or_duplicates(tmp_path):
    train(_cfg(tmp_path, episodes=2), verbose=False)  # stops after 2 episodes, with a checkpoint
    train(_cfg(tmp_path, episodes=5), resume=True, verbose=False)
    rows = _rows(tmp_path / "t" / "episodes.csv")
    assert [int(r["episode"]) for r in rows] == [0, 1, 2, 3, 4]
    steps = [int(r["steps"]) for r in rows]
    assert steps == sorted(steps) and len(set(steps)) == 5


def test_init_from_loads_stage_a_networks(tmp_path):
    train(_cfg(tmp_path, "a", episodes=2), verbose=False)
    a = torch.load(tmp_path / "a" / "final.pt", weights_only=False)
    train(_cfg(tmp_path, "b", episodes=1, init_from=str(tmp_path / "a" / "final.pt"), warmup_steps=0,
               batch_size=1000), verbose=False)  # batch never fills, so no update touches the weights
    b = torch.load(tmp_path / "b" / "final.pt", weights_only=False)
    for k in ("actor", "q1", "q2"):
        for (n, x), (_, y) in zip(a[k].items(), b[k].items()):
            assert torch.equal(x, y), (k, n)


def test_truncation_does_not_set_done(tmp_path):
    train(_cfg(tmp_path, episodes=3, max_attempts=2), verbose=False)
    with np.load(tmp_path / "t" / "buffer.npz") as z:
        # the dummy env almost never succeeds with max_attempts=2: every stored transition is a miss or a
        # time-out, and neither may be marked as a true end
        rewards, done = z["rew"], z["done"]
    assert np.all(done[rewards < 0] == 0)


def test_convergence_definition():
    assert convergence([5] * 100)["episode"] is None
    c = convergence([10] * 20 + [1] * 100)
    assert 50 <= c["episode"] <= 100
    assert c["attempts"] == sum(([10] * 20 + [1] * 100)[: c["episode"]])


def test_mujoco_fast_forward_restores_appearance_schedule():
    env1 = MujocoGraspEnv(stage="B", appearance_seed=3)
    for i in range(3):
        env1.reset(seed=i)
    env2 = MujocoGraspEnv(stage="B", appearance_seed=3)
    env2.fast_forward_episodes(2)
    assert env2._scales == env1._scales  # same block of 100 episodes, same sizes
    env3 = MujocoGraspEnv(stage="B", appearance_seed=3)
    env3.fast_forward_episodes(150)
    lo, hi = env3.sim.scale_range
    first = np.random.default_rng([3, 1]).uniform(lo, hi)
    assert abs(next(iter(env3._scales.values())) - first) < 1e-12  # block index 1, not block 0


def test_mujoco_training_runs_end_to_end(tmp_path):
    cfg = _cfg(tmp_path, env="mujoco", stage="A", episodes=2, max_attempts=4, device="cpu", batch_size=4,
               warmup_steps=3, eval_episodes=1)
    s = train(cfg, verbose=False)
    assert s["total_attempts"] >= 2 and (tmp_path / "t" / "final.pt").exists()
