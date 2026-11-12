"""M3 gate: GraspEnv contract (Eqs. 8 to 11), curriculum stages, determinism, scripted baselines."""
import numpy as np
import pytest

from envs.mujoco_grasp import MujocoGraspEnv, action_to_pixel
from envs.scene import DISTRACTORS, HELD_OUT, SLOTS, TRAIN_TARGETS
from envs.sim_config import SimConfig
from eval.baselines import box_centre, random_in_box, run_episodes
from eval.heatmap import success_heatmap
from perception.detector import Detection, Detector

A = lambda *x: np.array(x, dtype=np.float32)


def test_action_to_pixel_eqs_8_to_10():
    det = Detection("b", 300.0, 200.0, 40.0, 60.0)
    assert action_to_pixel(A(0, 0), det) == pytest.approx((300.01, 200.01))
    assert action_to_pixel(A(1, 1), det) == pytest.approx((320.01, 230.01))     # box corner (+0.01)
    assert action_to_pixel(A(-1, -1), det) == pytest.approx((280.01, 170.01))
    assert action_to_pixel(A(0.5, -0.5), det) == pytest.approx((310.01, 185.01))


def test_interface_and_info_keys():
    env = MujocoGraspEnv(stage="A")
    obs, info = env.reset(seed=0)
    assert obs.shape == (64, 64, 1) and obs.dtype == np.uint8
    assert env.observation_space.contains(obs) and env.action_space.contains(A(0, 0))
    obs, r, term, trunc, info = env.step(A(0, 0))
    assert {"attempt", "success", "grasp_pixel", "grasp_point_3d", "reason"} <= set(info)
    assert isinstance(term, bool) and isinstance(trunc, bool)


def test_first_try_success_gives_1p5_and_terminates():
    env = MujocoGraspEnv(stage="A")
    env.reset(seed=0)
    _, r, term, trunc, info = env.step(A(0, 0))
    assert (r, term, trunc, info["success"], info["attempt"]) == (1.5, True, False, True, 1)


def test_later_success_gives_1p0_after_a_failure_of_minus_0p1():
    env = MujocoGraspEnv(stage="A")
    env.reset(seed=0)
    _, r1, t1, _, i1 = env.step(A(1, 1))   # the box corner: table or block edge
    assert (r1, t1, i1["success"]) == (-0.1, False, False)
    _, r2, t2, _, i2 = env.step(A(0, 0))
    assert (r2, t2, i2["attempt"]) == (1.0, True, 2)


def test_truncates_at_max_attempts_without_terminating():
    env = MujocoGraspEnv(stage="A", max_attempts=3)
    env.reset(seed=0)
    for k in range(3):
        _, r, term, trunc, info = env.step(A(1, 1))
    assert (term, trunc, info["attempt"], r) == (False, True, 3, -0.1)


def test_failed_attempt_leaves_scene_and_state_unchanged():
    env = MujocoGraspEnv(stage="A")
    obs0, _ = env.reset(seed=0)
    q0 = env.data.qpos.copy()
    obs1, r, term, trunc, _ = env.step(A(1, 1))
    assert not term and np.array_equal(obs0, obs1) and np.allclose(env.data.qpos, q0)


def test_no_detection_is_a_failed_attempt():
    class Blind(Detector):
        def detect(self, rgb, target_class=None, **kw):
            return None
    env = MujocoGraspEnv(stage="A", detector=Blind())
    env.reset(seed=0)
    _, r, term, trunc, info = env.step(A(0, 0))
    assert (r, term, info["reason"], info["attempt"], info["detected"]) == (-0.1, False, "no_detection", 1, False)


def test_action_out_of_range_rejected():
    env = MujocoGraspEnv(stage="A")
    env.reset(seed=0)
    with pytest.raises(AssertionError):
        env.step(A(1.5, 0))


def test_stage_a_is_fixed_pose():
    env = MujocoGraspEnv(stage="A")
    obs1, _ = env.reset(seed=1)
    obs2, _ = env.reset(seed=2)
    assert np.array_equal(obs1, obs2)
    others = [n for n in SLOTS if n != "block"]
    assert all(env.data.xpos[env._body[n]][0] > 2.0 for n in others)  # all parked far away


def test_stage_b_targets_distractors_and_no_held_out_objects():
    env = MujocoGraspEnv(stage="B")
    seen = set()
    for ep in range(25):
        _, info = env.reset(seed=ep)
        seen.add(info["target_slot"])
        on_table = [n for n in SLOTS if env.data.xpos[env._body[n]][0] < 2.0]
        assert info["target_slot"] in TRAIN_TARGETS
        assert sum(n in DISTRACTORS for n in on_table) in (3, 4, 5)
        assert not any(n in HELD_OUT for n in on_table)
        assert env._det is not None
    assert seen == set(TRAIN_TARGETS)


def test_stage_b_objects_do_not_overlap():
    env = MujocoGraspEnv(stage="B")
    for ep in range(15):
        env.reset(seed=ep)
        on_table = [n for n in SLOTS if env.data.xpos[env._body[n]][0] < 2.0]
        for i, a in enumerate(on_table):
            for b in on_table[i + 1:]:
                d = np.linalg.norm(env.data.xpos[env._body[a]][:2] - env.data.xpos[env._body[b]][:2])
                ra = SLOTS[a].footprint * env._scales.get(a, 1.0)
                rb = SLOTS[b].footprint * env._scales.get(b, 1.0)
                assert d > 0.8 * (ra + rb)  # bounding circles are conservative; allow settling slack


def test_stage_b_is_seeded():
    a, b = MujocoGraspEnv(stage="B"), MujocoGraspEnv(stage="B")
    oa, _ = a.reset(seed=5)
    ob, _ = b.reset(seed=5)
    assert np.array_equal(oa, ob) and np.allclose(a.data.qpos, b.data.qpos)


def test_appearance_resampled_every_n_episodes():
    env = MujocoGraspEnv(stage="B", sim=SimConfig(resample_every=2))
    env.reset(seed=0)
    s1 = dict(env._scales)
    env.reset(seed=1)
    assert env._scales == s1            # episode 2: unchanged
    env.reset(seed=2)
    assert env._scales != s1            # episode 3: resampled
    assert all(0.8 <= v <= 1.2 for v in env._scales.values())


def test_box_centre_baseline_always_works_on_block():
    env = MujocoGraspEnv(stage="A")
    rng = np.random.default_rng(0)
    opts = lambda ep: {"objects": [("block", rng.uniform(0.35, 0.65), rng.uniform(-0.2, 0.2), rng.uniform(-3, 3))],
                       "target": "block"}
    out = run_episodes(env, box_centre, 10, seed=0, options_fn=opts)
    assert out["first_try_rate"] == 1.0 and out["mean_return"] == 1.5


def test_random_in_box_baseline_is_worse_than_box_centre_on_block():
    env = MujocoGraspEnv(stage="A", max_attempts=100)
    opts = lambda ep: {"objects": [("block", 0.5, 0.0, 0.0)], "target": "block"}
    out = run_episodes(env, random_in_box, 10, seed=0, options_fn=opts)
    assert 0.0 < out["first_try_rate"] < 1.0 and out["mean_attempts"] > 1.0


def test_heatmap_block_region_is_the_top_face_interior():
    env = MujocoGraspEnv(stage="A")
    env.reset(seed=0, options={"objects": [("block", 0.5, 0.0, 0.0)], "target": "block"})
    hm = success_heatmap(env)
    frac = hm["mask"].mean()
    assert 0.1 < frac < 0.6, frac          # neither trivial (all pixels) nor empty
    ys, xs = np.nonzero(hm["mask"])
    u0, v0, w, h = hm["window"]
    for j, i in zip(ys[::7], xs[::7]):     # every successful pixel deprojects inside the shrunken top face
        ok, info = env.grasp_at_pixel(u0 + i + 0.5, v0 + j + 0.5, physics=False)
        px, py, pz = info["grasp_point_3d"]
        assert abs(px - 0.5) <= 0.03 - env.sim.cup_radius + 0.002 and abs(py) <= 0.03 - env.sim.cup_radius + 0.002
        assert abs(pz - 0.06) < 0.002


def test_geometric_rule_and_full_physics_agree_on_sampled_pixels():
    env = MujocoGraspEnv(stage="A")
    env.reset(seed=0, options={"objects": [("block", 0.5, 0.0, 0.0)], "target": "block"})
    u0, v0 = int(env._det.u_c - env._det.x / 2), int(env._det.v_c - env._det.y / 2)
    rng = np.random.default_rng(0)
    for _ in range(25):
        u, v = u0 + rng.uniform(0, env._det.x), v0 + rng.uniform(0, env._det.y)
        a, _ = env.grasp_at_pixel(u, v, physics=False)
        b, _ = env.grasp_at_pixel(u, v, physics=True)
        assert a == b


def test_banana_has_something_to_learn():
    """The box-centre grasp must be a poor policy for the curved banana, while random grasps in the box
    still succeed often enough (about 10%) for a learner to find the tube."""
    env = MujocoGraspEnv(stage="A")
    centre, frac = [], []
    for yaw in np.linspace(0, np.pi, 12, endpoint=False):
        env.reset(seed=0, options={"objects": [("banana", 0.5, 0.0, yaw)], "target": "banana"})
        centre.append(env.grasp_at_pixel(*action_to_pixel(A(0, 0), env._det), physics=False)[0])
        frac.append(success_heatmap(env)["mask"].mean())
    assert np.mean(centre) < 0.2, centre
    assert 0.05 < np.mean(frac) < 0.3, frac


def test_stage_b_objects_are_always_fully_in_view():
    env = MujocoGraspEnv(stage="B", sim=SimConfig(resample_every=5))
    for ep in range(150):
        env.reset(seed=ep)
        d = env._det
        assert d.u_c - d.x / 2 > 0 and d.v_c - d.y / 2 > 0 and d.u_c + d.x / 2 < 640 and d.v_c + d.y / 2 < 480, (ep, d)


def test_appearance_seed_makes_scenes_history_independent():
    e1 = MujocoGraspEnv(stage="B", appearance_seed=3)
    o1, _ = e1.reset(seed=7)
    e2 = MujocoGraspEnv(stage="B", appearance_seed=3)
    for s in (1, 2, 3):
        e2.reset(seed=s)
    o2, _ = e2.reset(seed=7)
    assert np.array_equal(o1, o2) and e1._scales == e2._scales
    e3 = MujocoGraspEnv(stage="B", appearance_seed=4)
    e3.reset(seed=7)
    assert e3._scales != e1._scales
