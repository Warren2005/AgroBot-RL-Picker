"""The click-the-spot toy env used as the M2 image-in, pixel-out check."""
import numpy as np

from envs.click_toy import ClickToyEnv


def test_reward_and_termination_follow_eq11():
    env = ClickToyEnv(max_attempts=3)
    env.reset(seed=0)
    miss = np.array([-1.0, -1.0], np.float32) if env._centre.min() > 20 else np.array([1.0, 1.0], np.float32)
    _, r, term, trunc, info = env.step(miss)
    assert (r, term, trunc, info["success"]) == (-0.1, False, False, False)
    # first-try hit
    env.reset(seed=1)
    a = (env._centre / 63.0 * 2 - 1).astype(np.float32)
    _, r, term, trunc, info = env.step(a)
    assert r == 1.5 and term and not trunc and info["success"]


def test_later_success_pays_one_and_timeout_truncates():
    env = ClickToyEnv(max_attempts=2)
    env.reset(seed=2)
    far = -np.sign(env._centre - 31.5).astype(np.float32)  # a corner away from the disc
    env.step(far)
    a = (env._centre / 63.0 * 2 - 1).astype(np.float32)
    _, r, term, _, _ = env.step(a)
    assert r == 1.0 and term
    env.reset(seed=2)
    env.step(far)
    _, r, term, trunc, _ = env.step(far)
    assert r == -0.1 and not term and trunc


def test_observation_shows_disc_where_the_hit_region_is():
    env = ClickToyEnv()
    obs, _ = env.reset(seed=3)
    v, u = np.nonzero(obs[..., 0])
    assert abs(u.mean() - env._centre[0]) < 1 and abs(v.mean() - env._centre[1]) < 1
    assert obs.dtype == np.uint8 and obs.shape == (64, 64, 1)
