"""M1 gate tests: reward/termination contract, dummy env interface, config, dry-run plumbing."""
import numpy as np
import pytest
import yaml
from tensorboard.backend.event_processing import event_accumulator

from envs.common import MAX_ATTEMPTS, episode_end, grasp_reward
from envs.dummy_env import DummyGraspEnv
from train.config import Config
from train.train import dry_run


def test_reward_eq11():
    assert grasp_reward(True, 1) == 1.5
    assert grasp_reward(True, 2) == 1.0
    assert grasp_reward(True, 57) == 1.0
    assert grasp_reward(False, 1) == -0.1


def test_episode_end_flags():
    assert episode_end(True, 1) == (True, False)
    assert episode_end(False, 5) == (False, False)
    assert episode_end(False, MAX_ATTEMPTS) == (False, True)
    # success on the very last attempt is a termination, not a truncation
    assert episode_end(True, MAX_ATTEMPTS) == (True, False)


def test_dummy_env_interface():
    env = DummyGraspEnv()
    obs, info = env.reset(seed=0)
    assert obs.shape == (64, 64, 1) and obs.dtype == np.uint8
    obs, r, term, trunc, info = env.step(np.zeros(2, dtype=np.float32))
    assert {"attempt", "success", "grasp_pixel", "grasp_point_3d"} <= set(info)
    assert isinstance(term, bool) and isinstance(trunc, bool)
    assert info["attempt"] == 1


def test_dummy_env_truncates_at_max_attempts():
    env = DummyGraspEnv(max_attempts=5, success_half_width=0.0)
    env.reset(seed=0)
    for i in range(5):
        _, r, term, trunc, info = env.step(np.array([1.0, 1.0], dtype=np.float32))
    assert not term and trunc and info["attempt"] == 5 and r == -0.1


def test_dummy_env_rejects_out_of_range_action():
    env = DummyGraspEnv()
    env.reset(seed=0)
    with pytest.raises(AssertionError):
        env.step(np.array([2.0, 0.0], dtype=np.float32))


def test_config_roundtrip_and_unknown_key(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump({"run_name": "x", "seed": 4}))
    cfg = Config.from_yaml(p, {"seed": 9, "run_name": None})
    assert cfg.seed == 9 and cfg.run_name == "x" and cfg.gamma == 0.99
    cfg.save(tmp_path / "out.yaml")
    assert Config.from_yaml(tmp_path / "out.yaml") == cfg
    p.write_text(yaml.safe_dump({"sed": 1}))
    with pytest.raises(ValueError):
        Config.from_yaml(p)


def test_dry_run_writes_config_and_tensorboard(tmp_path):
    cfg = Config(run_name="t", log_dir=str(tmp_path), episodes=3, seed=1)
    out = dry_run(cfg)
    run_dir = tmp_path / "t"
    assert (run_dir / "config.yaml").exists()
    ea = event_accumulator.EventAccumulator(str(run_dir / "tb"))
    ea.Reload()
    assert len(ea.Scalars("episode/return")) == 3
    assert all(r <= 1.5 for r in out["returns"])


def test_dry_run_is_seeded(tmp_path):
    a = dry_run(Config(run_name="a", log_dir=str(tmp_path), episodes=4, seed=7))
    b = dry_run(Config(run_name="b", log_dir=str(tmp_path), episodes=4, seed=7))
    assert a["returns"] == b["returns"] and a["attempts"] == b["attempts"]
