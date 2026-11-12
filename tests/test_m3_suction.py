"""M3 gate: the suction success rule (SPEC.md section 5) behaves as specified on each object type."""
import numpy as np
import pytest

from envs.mujoco_grasp import MujocoGraspEnv
from envs.sim_config import SimConfig
from envs.suction import check_seal, lift_and_hold


def _env(objects, target):
    env = MujocoGraspEnv(stage="A")
    env.reset(seed=0, options={"objects": objects, "target": target})
    return env


def _seal(env, x, y):
    return check_seal(env.model, env.data, x, y, env._body[env._target], env.sim)


def test_block_top_centre_succeeds_and_edges_fail():
    env = _env([("block", 0.5, 0.0, 0.0)], "block")
    assert _seal(env, 0.5, 0.0).ok
    assert _seal(env, 0.5 + 0.015, 0.0).ok            # within the inner flat region (3 cm - cup radius)
    assert _seal(env, 0.5 + 0.02, 0.0).reason == "leak"   # rim would overhang the edge
    assert _seal(env, 0.5 + 0.06, 0.0).reason == "wrong_object"  # table
    assert _seal(env, 0.5, 0.2).reason == "wrong_object"


def test_distractor_is_wrong_object():
    env = _env([("block", 0.45, 0.0, 0.0), ("d_box1", 0.58, 0.0, 0.0)], "block")
    assert _seal(env, 0.58, 0.0).reason == "wrong_object"
    assert _seal(env, 0.45, 0.0).ok


def test_sphere_only_its_apex_succeeds():
    env = _env([("apple", 0.5, 0.0, 0.0)], "apple")
    assert _seal(env, 0.5, 0.0).ok
    away = _seal(env, 0.5 + 0.025, 0.0)
    assert not away.ok and away.reason in ("tilt", "leak")


def test_rim_down_cup_flat_base_succeeds():
    env = _env([("cup", 0.5, 0.0, 0.0)], "cup")
    assert _seal(env, 0.5, 0.0).ok
    assert not _seal(env, 0.5 + 0.03, 0.0).ok


def test_banana_centre_line_succeeds_and_off_line_fails():
    env = _env([("banana", 0.5, 0.0, 0.0)], "banana")
    assert _seal(env, 0.5, 0.0).ok                    # apex of the arc, on the centre line
    assert not _seal(env, 0.5, 0.025).ok              # beside the tube
    assert not _seal(env, 0.5, 0.009).ok              # tilted flank (see SPEC.md: narrow success band)


def test_lift_restores_scene_state():
    env = _env([("block", 0.5, 0.0, 0.0)], "block")
    q0, v0 = env.data.qpos.copy(), env.data.qvel.copy()
    seal = _seal(env, 0.5, 0.0)
    assert lift_and_hold(env.model, env.data, 0.5, 0.0, seal.z_contact, "block", env.sim)
    assert np.allclose(env.data.qpos, q0) and np.allclose(env.data.qvel, v0)
    assert not env.data.eq_active.any()


def test_lift_is_a_real_measurement():
    """If the required rise cannot be met the physics check must fail (the check is not vacuous)."""
    env = _env([("block", 0.5, 0.0, 0.0)], "block")
    seal = _seal(env, 0.5, 0.0)
    strict = SimConfig(lift_tolerance=-0.5)  # demands a rise of lift_height + 0.5 m
    assert not lift_and_hold(env.model, env.data, 0.5, 0.0, seal.z_contact, "block", strict)


def test_weld_does_not_make_object_jump_on_attach():
    env = _env([("block", 0.5, 0.0, 0.3)], "block")
    from envs.suction import _set_weld
    import mujoco
    cup = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "suction")
    env.data.mocap_pos[env.model.body_mocapid[cup]] = [0.5, 0.0, 0.06]
    mujoco.mj_forward(env.model, env.data)
    before = env.data.xpos[env._body["block"]].copy()
    _set_weld(env.model, env.data, env._body["block"],
              mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_EQUALITY, "w_block"), cup)
    mujoco.mj_step(env.model, env.data)
    assert np.linalg.norm(env.data.xpos[env._body["block"]] - before) < 1e-3


def test_scaled_object_is_still_hit_by_rays():
    env = MujocoGraspEnv(stage="A")
    env._scales = {"block": 1.2}
    env._build_model()
    env.reset(seed=0, options={"objects": [("block", 0.5, 0.0, 0.0)], "target": "block"})
    r = _seal(env, 0.5, 0.0)
    assert r.ok and abs(r.z_contact - 0.072) < 0.002
    assert _seal(env, 0.5 + 0.02, 0.0).ok   # the flat region grew to 3.6 cm - 1.2 cm = 2.4 cm (unscaled: 1.8 cm)
    assert _seal(env, 0.5 + 0.03, 0.0).reason == "leak"
