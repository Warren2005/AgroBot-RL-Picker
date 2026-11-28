"""Crop objects (docs/encoder_fix.md, "Crops"): they rest still on the table, each has a reachable success region,
earlier scenes are unchanged, and a config's target list reaches the environment."""
import mujoco
import numpy as np

from envs.mujoco_grasp import MujocoGraspEnv, action_to_pixel
from envs.scene import CROPS, SLOTS
from train.config import Config
from train.train import make_env

ORIGINAL_ORDER = ["block", "banana", "apple", "orange", "cup", "d_box0", "d_box1", "d_cyl0", "d_cyl1", "d_sph0", "d_sph1"]


def test_new_objects_come_after_the_original_ones():
    """Appending keeps every earlier object's size draw, body id and parking spot, so earlier scenes are unchanged."""
    assert list(SLOTS)[:len(ORIGINAL_ORDER)] == ORIGINAL_ORDER
    assert set(CROPS) <= set(SLOTS)


def test_each_crop_rests_still_on_the_table():
    for name in ["tomato", "lemon", "pear"]:
        env = MujocoGraspEnv(stage="B", targets=(name,), appearance_seed=3)
        env.reset(seed=1)
        b = env._body[name]
        z0 = env.data.xpos[b].copy()
        for _ in range(300):
            mujoco.mj_step(env.model, env.data)
        assert np.linalg.norm(env.data.xpos[b] - z0) < 2e-3, name  # settled: no rolling, sinking or bouncing


def test_each_crop_has_a_success_region():
    rng = np.random.default_rng(0)
    for name in CROPS:
        env = MujocoGraspEnv(stage="B", targets=(name,), appearance_seed=3)
        env.reset(seed=2)
        hits = [env.grasp_at_pixel(*action_to_pixel(a, env._det), physics=False)[0] for a in rng.uniform(-1, 1, (150, 2))]
        assert 0 < np.mean(hits) < 1, name


def test_config_targets_reach_the_env():
    cfg = Config(env="mujoco", stage="B", targets=["pear", "apple"])
    env = make_env(cfg)
    assert set(env.targets) == {"pear", "apple"}
    seen = {env.reset(seed=i)[1]["target"] for i in range(12)}
    assert seen == {"pear", "apple"}
