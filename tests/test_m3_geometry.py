"""M3 gate: camera geometry, deprojection accuracy (within 2 mm), oracle box, state crop round trip."""
import mujoco
import numpy as np
import pytest

from envs.camera import PinholeCamera
from envs.mujoco_grasp import MujocoGraspEnv
from envs.scene import BANANA_HALF_ANGLE, BANANA_R, BANANA_TUBE
from envs.sim_config import SimConfig
from perception.detector import Detection
from perception.oracle import OracleDetector
from perception.state import STATE_SIZE, CropTransform, crop_window, extract_state

SIM = SimConfig()


def _box_sdf(p, centre, half):
    """Distance from p to the surface of an axis-aligned box (0 on the surface)."""
    q = np.abs(np.asarray(p) - centre) - half
    return np.linalg.norm(np.maximum(q, 0)) + min(max(q), 0)


def _banana_dist(p, x, y, yaw, scale=1.0):
    """Distance to the surface of the banana tube (union of capsules) placed at (x, y, yaw)."""
    th = np.linspace(-BANANA_HALF_ANGLE, BANANA_HALF_ANGLE, 6)
    pts = np.stack([BANANA_R * np.sin(th), BANANA_R * (1 - np.cos(th)), np.zeros(6)], axis=1) * scale
    c, s = np.cos(yaw), np.sin(yaw)
    rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    pts = pts @ rot.T + np.array([x, y, BANANA_TUBE * scale])
    best = np.inf
    for a, b in zip(pts[:-1], pts[1:]):
        ab = b - a
        t = np.clip(np.dot(np.asarray(p) - a, ab) / np.dot(ab, ab), 0, 1)
        best = min(best, np.linalg.norm(np.asarray(p) - (a + t * ab)) - BANANA_TUBE * scale)
    return abs(best)


def test_project_deproject_roundtrip():
    env = MujocoGraspEnv(stage="A")
    pts = np.array([[0.5, 0.0, 0.0], [0.4, 0.1, 0.05], [0.6, -0.2, 0.1]])
    u, v, d = env.cam.project(pts)
    assert np.allclose(env.cam.deproject(u, v, d), pts, atol=1e-9)


def test_lookat_point_projects_to_image_centre():
    env = MujocoGraspEnv(stage="A")
    u, v, _ = env.cam.project(np.array(SIM.cam_lookat))
    assert abs(u - SIM.width / 2) < 0.01 and abs(v - SIM.height / 2) < 0.01


def test_depth_render_matches_raycast():
    env = MujocoGraspEnv(stage="A")
    env.reset(seed=0)
    rng = np.random.default_rng(0)
    for _ in range(100):
        iu, iv = rng.integers(0, SIM.width), rng.integers(0, SIM.height)
        ray = env.cam.deproject(iu + 0.5, iv + 0.5, 1.0) - env.cam.pos
        ray /= np.linalg.norm(ray)
        dist = mujoco.mj_ray(env.model, env.data, env.cam.pos, ray, None, 1, -1, np.zeros(1, dtype=np.int32))
        z_true = dist * -(ray @ env.cam.rot[:, 2])
        assert abs(z_true - env._depth[iv, iu]) < 1e-4


def test_deproject_block_pixels_land_on_surface_within_2mm():
    env = MujocoGraspEnv(stage="A")
    env.reset(seed=0, options={"objects": [("block", 0.45, 0.05, 0.4)], "target": "block"})
    bx, by, bz = env.data.xpos[env._body["block"]]
    rot = env.data.xmat[env._body["block"]].reshape(3, 3)
    rng = np.random.default_rng(1)
    vs, us = np.nonzero(env._bodies == env._body["block"])
    for k in rng.choice(len(us), 300, replace=False):
        p = env.cam.deproject(us[k] + 0.5, vs[k] + 0.5, env._depth[vs[k], us[k]])
        local = rot.T @ (p - np.array([bx, by, bz]))  # into the block frame (handles yaw)
        assert _box_sdf(local, np.zeros(3), np.array([0.03] * 3)) < 0.002


def test_deproject_banana_pixels_land_on_surface_within_2mm():
    env = MujocoGraspEnv(stage="A")
    env.reset(seed=0, options={"objects": [("banana", 0.5, 0.0, 0.7)], "target": "banana"})
    vs, us = np.nonzero(env._bodies == env._body["banana"])
    rng = np.random.default_rng(2)
    worst = 0.0
    for k in rng.choice(len(us), 200, replace=False):
        p = env.cam.deproject(us[k] + 0.5, vs[k] + 0.5, env._depth[vs[k], us[k]])
        worst = max(worst, _banana_dist(p, 0.5, 0.0, 0.7))
    assert worst < 0.002, worst


def test_oracle_box_matches_projected_corners():
    env = MujocoGraspEnv(stage="A")
    env.reset(seed=0, options={"objects": [("block", 0.55, -0.1, 0.3)], "target": "block"})
    pos = env.data.xpos[env._body["block"]]
    rot = env.data.xmat[env._body["block"]].reshape(3, 3)
    corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * 0.03
    u, v, _ = env.cam.project(pos + corners @ rot.T)  # silhouette of a convex body = hull of corners
    det = env._det
    assert det.cls == "block"
    assert abs((det.u_c - det.x / 2) - u.min()) < 1.5 and abs((det.u_c + det.x / 2) - u.max()) < 1.5
    assert abs((det.v_c - det.y / 2) - v.min()) < 1.5 and abs((det.v_c + det.y / 2) - v.max()) < 1.5


def test_oracle_returns_none_for_empty_mask():
    assert OracleDetector().detect(None, "block", target_mask=np.zeros((10, 10), bool)) is None


def test_oracle_box_format():
    mask = np.zeros((20, 30), bool)
    mask[5:9, 10:16] = True  # rows 5..8, cols 10..15
    d = OracleDetector().detect(None, "x", target_mask=mask)
    assert (d.u_c, d.v_c, d.x, d.y) == (13.0, 7.0, 6.0, 4.0)


def test_crop_transform_roundtrip():
    t = CropTransform(u0=100, v0=50, w=40, h=60)
    rng = np.random.default_rng(0)
    for _ in range(100):
        u, v = rng.uniform(100, 140), rng.uniform(50, 110)
        i, j = t.image_to_crop(u, v)
        assert np.allclose(t.crop_to_image(i, j), (u, v), atol=1e-9)
    assert t.crop_to_image(0, 0) == (100, 50) and t.crop_to_image(64, 64) == (140, 110)


def test_known_pixel_in_crop_maps_back_within_1px():
    depth = np.full((480, 640), 1.0, dtype=np.float32)
    for (u, v) in [(310, 205), (290, 190), (329, 224)]:
        d = depth.copy()
        d[v - 1:v + 2, u - 1:u + 2] = 0.9  # a 3x3 nearer spot centred on pixel (u, v)
        det = Detection("t", 310.0, 207.0, 40.0, 40.0)
        obs, t = extract_state(d, det, SIM)
        j, i = np.unravel_index(np.argmin(obs[..., 0].astype(int)), obs.shape[:2])
        uu, vv = t.crop_to_image(i + 0.5, j + 0.5)
        assert abs(uu - (u + 0.5)) <= 1.0 and abs(vv - (v + 0.5)) <= 1.0, (u, v, uu, vv)


def test_state_shape_dtype_and_median_subtraction():
    depth = np.full((480, 640), 1.0, dtype=np.float32)
    obs, _ = extract_state(depth, Detection("t", 300.0, 200.0, 40.0, 30.0), SIM)
    assert obs.shape == (STATE_SIZE, STATE_SIZE, 1) and obs.dtype == np.uint8
    assert set(np.unique(obs)) <= {127, 128}  # constant crop -> zero after median subtraction


def test_state_invariant_to_global_depth_offset():
    rng = np.random.default_rng(0)
    depth = (1.0 + 0.02 * rng.random((480, 640))).astype(np.float32)
    det = Detection("t", 300.0, 200.0, 50.0, 40.0)
    a, _ = extract_state(depth, det, SIM)
    b, _ = extract_state(depth + 0.05, det, SIM)
    assert np.abs(a.astype(int) - b.astype(int)).max() <= 1


def test_nearer_object_is_darker_than_background():
    depth = np.full((480, 640), 1.0, dtype=np.float32)
    depth[190:210, 290:310] = 0.94  # a block top 6 cm closer than the table
    obs, _ = extract_state(depth, Detection("t", 300.0, 200.0, 60.0, 60.0), SIM)
    assert obs[32, 32, 0] < obs[2, 2, 0]


def test_crop_window_clamped_to_image():
    t = crop_window(Detection("t", 5.0, 5.0, 40.0, 40.0), 640, 480)
    assert t.u0 == 0 and t.v0 == 0 and t.w > 0 and t.h > 0
