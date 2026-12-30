"""MuJoCo GraspEnv, fast mode (SPEC.md sections 2 to 5, 9, 10).

reset() -> obs, info; step(action) -> obs, reward, terminated, truncated, info.
Per attempt: action -> grasp pixel (Eqs. 8 to 10) -> depth -> 3D point -> suction primitive -> Eq. 11.
After a failed attempt the scene is re-rendered and the state rebuilt from the fresh image.
On termination the returned obs is the pre-grasp state (it is masked by `done` in SAC).
"""
from __future__ import annotations

import cv2
import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from envs.camera import PinholeCamera
from envs.common import MAX_ATTEMPTS, episode_end, grasp_reward
from envs.scene import DISTRACTORS, SLOTS, TRAIN_TARGETS, appearance_rgba, build_xml, rest_z
from envs.sim_config import SimConfig
from envs.suction import check_seal, lift_and_hold
from perception.detector import Detection, Detector
from perception.oracle import OracleDetector
from perception.state import extract_state

MIN_GAP = 0.01  # spawn clearance between objects (m)
TRIED_RADIUS_PX = 4  # radius of a "tried here" disc in the 64x64 crop (about the cup size on the banana)
_GEOM_TYPE = int(mujoco.mjtObj.mjOBJ_GEOM)  # a plain int: comparing a numpy array to the enum object is ~100x slower


def action_to_pixel(a, det: Detection) -> tuple[float, float]:
    """Eqs. 8 to 10 exactly as written (including the harmless 0.99 / 1 terms)."""
    du = 1 + (a[0] * det.x / 2 - 0.99)
    dv = 1 + (a[1] * det.y / 2 - 0.99)
    return det.u_c + du, det.v_c + dv


class MujocoGraspEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, stage: str = "B", sim: SimConfig | None = None, detector: Detector | None = None,
                 targets: tuple[str, ...] = tuple(TRAIN_TARGETS), max_attempts: int = MAX_ATTEMPTS,
                 resample_appearance: bool = True, appearance_seed: int | None = None,
                 memory: bool = False, shape_coef: float = 0.0, shape_range: float = 0.05):
        assert stage in ("A", "B")
        self.stage, self.sim, self.targets = stage, sim or SimConfig(), tuple(targets)
        self.max_attempts = max_attempts
        self.resample_appearance = resample_appearance and stage == "B"
        # If set, the sizes/colours of appearance block k are a function of (appearance_seed, k) only,
        # so two environments (e.g. training and evaluation) see identical appearances.
        self.appearance_seed = appearance_seed
        self.detector = detector or OracleDetector()
        # memory=True adds a second channel: a disc at every place already tried (and missed) this episode
        # (docs/stage_b_banana_options.md, option 1). Off by default, which is the paper's depth-only state.
        self.memory = memory
        # shape_coef > 0 adds a near-miss reward to a failed banana attempt (experiment X3, docs/stage_b_banana_options.md):
        # shape_coef * max(0, 1 - d / shape_range), d = distance from the grasp point to the banana's centre line.
        # Success rewards are unchanged. Off by default, which is the paper's reward.
        self.shape_coef, self.shape_range = shape_coef, shape_range
        self._tried: list[tuple[float, float]] = []
        self.observation_space = spaces.Box(0, 255, shape=(64, 64, 2 if memory else 1), dtype=np.uint8)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        self._scales: dict[str, float] = {}
        self._rgbas: dict[str, tuple] = {}
        self._episodes = 0
        self._renderer = None
        self._build_model()

    # ----- model / scene ---------------------------------------------------------------------
    def _build_model(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
        self.model = mujoco.MjModel.from_xml_string(build_xml(self.sim, self._scales, self._rgbas))
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)
        self.cam = PinholeCamera.from_mujoco(self.model, self.data, "cam", self.sim.width, self.sim.height)
        self._renderer = mujoco.Renderer(self.model, self.sim.height, self.sim.width)
        self._body = {n: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, n) for n in SLOTS}
        self._qadr = {n: self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n + "_j")]
                      for n in SLOTS}

    def _resample_appearance(self) -> None:
        lo, hi = self.sim.scale_range
        rng = (np.random.default_rng([self.appearance_seed, self._episodes // self.sim.resample_every])
               if self.appearance_seed is not None else self.np_random)
        self._scales = {n: float(rng.uniform(lo, hi)) for n in SLOTS}
        self._rgbas = {n: appearance_rgba(n, rng.uniform(0.1, 1.0, 3)) for n in SLOTS}
        self._build_model()

    def fast_forward_episodes(self, n: int) -> None:
        """Act as if `n` episodes were already played (used when a run resumes from a checkpoint),
        so the size/colour schedule continues where it left off. Needs `appearance_seed` to match."""
        every = self.sim.resample_every
        if self.resample_appearance and n % every:
            self._episodes = (n // every) * every
            self._resample_appearance()
        self._episodes = n

    def _place(self, name: str, x: float, y: float, yaw: float) -> None:
        a = self._qadr[name]
        self.data.qpos[a:a + 3] = [x, y, rest_z(name, self.sim) * self._scales.get(name, 1.0)]
        self.data.qpos[a + 3:a + 7] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]

    def _in_view(self, x: float, y: float, r: float, margin: float = 8.0) -> bool:
        """True if a bounding circle of radius r at (x, y), up to 0.12 m tall, projects inside the image
        with `margin` pixels to spare (so the target's box never touches the image border)."""
        t = np.linspace(0, 2 * np.pi, 16, endpoint=False)
        pts = np.array([[x + r * np.cos(a), y + r * np.sin(a), z] for a in t for z in (0.0, 0.12)])
        u, v, _ = self.cam.project(pts)
        return bool(u.min() >= margin and u.max() <= self.sim.width - margin
                    and v.min() >= margin and v.max() <= self.sim.height - margin)

    def _layout(self, options: dict | None) -> tuple[list[tuple], str]:
        if options and "objects" in options:
            return list(options["objects"]), options["target"]
        if self.stage == "A":
            return [("block", *self.sim.stage_a_xy, 0.0)], "block"
        rng = self.np_random
        target = str(rng.choice(self.targets))
        n_d = int(rng.integers(self.sim.n_distractors[0], self.sim.n_distractors[1] + 1))
        names = [target] + list(rng.choice(DISTRACTORS, size=min(n_d, len(DISTRACTORS)), replace=False))
        return self.random_layout(names, rng), target

    def random_layout(self, names: list[str], rng: np.random.Generator) -> list[tuple]:
        """Random non-overlapping (name, x, y, yaw) poses, each object fully in view. Also used by the
        detector dataset generator (scripts/make_yolo_dataset.py) to place several target classes at once."""
        (x0, x1), (y0, y1) = self.sim.workspace_x, self.sim.workspace_y
        for _ in range(200):
            placed = []
            for n in names:
                r = SLOTS[n].footprint * self._scales.get(n, 1.0)
                for _ in range(50):
                    x, y, yaw = rng.uniform(x0, x1), rng.uniform(y0, y1), rng.uniform(-np.pi, np.pi)
                    if self._in_view(x, y, r) and all(np.hypot(x - px, y - py) >= r + pr + MIN_GAP
                                                      for _, px, py, _, pr in placed):
                        placed.append((n, x, y, yaw, r))
                        break
                else:
                    break
            if len(placed) == len(names):
                return [(n, x, y, yaw) for n, x, y, yaw, _ in placed]
        raise RuntimeError("could not place objects without overlap")

    # ----- observation -----------------------------------------------------------------------
    def _render(self) -> tuple[np.ndarray, np.ndarray]:
        """Returns (depth float32 (H, W) in metres, body-id map int32 (H, W), -1 = background)."""
        r = self._renderer
        r.enable_depth_rendering()
        r.update_scene(self.data, camera="cam")
        depth = r.render().copy()
        r.disable_depth_rendering()
        r.enable_segmentation_rendering()
        r.update_scene(self.data, camera="cam")
        seg = r.render()
        r.disable_segmentation_rendering()
        geom = seg[..., 0]
        bodies = np.where(seg[..., 1] == _GEOM_TYPE, self.model.geom_bodyid[np.maximum(geom, 0)], -1)
        return depth, bodies.astype(np.int32)

    def render_rgb(self) -> np.ndarray:
        """Colour image (H, W, 3) uint8 from the fixed camera: the detector's input (YOLO)."""
        r = self._renderer
        r.update_scene(self.data, camera="cam")
        return r.render().copy()

    def _out(self, depth_obs: np.ndarray) -> np.ndarray:
        """The observation handed to the agent: depth, plus the tried-here map when memory is on."""
        if not self.memory:
            return depth_obs.copy()
        tried = np.zeros((64, 64), dtype=np.uint8)
        for i, j in self._tried:
            cv2.circle(tried, (int(round(i)), int(round(j))), TRIED_RADIUS_PX, 255, -1)
        return np.concatenate([depth_obs, tried[..., None]], axis=-1)

    def _observe(self) -> np.ndarray:
        self._depth, self._bodies = self._render()
        mask = self._bodies == self._body[self._target]
        rgb = self.render_rgb() if getattr(self.detector, "needs_rgb", False) else None
        self._det = self.detector.detect(rgb, SLOTS[self._target].cls, target_mask=mask)
        if self._det is not None:
            self._obs, self._crop = extract_state(self._depth, self._det, self.sim)
        return self._obs

    # ----- gym API ---------------------------------------------------------------------------
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if self.resample_appearance and self._episodes % self.sim.resample_every == 0:
            self._resample_appearance()
        self._episodes += 1
        layout, self._target = self._layout(options)
        mujoco.mj_resetData(self.model, self.data)  # every body back at its parking spot (qpos0)
        for n, x, y, yaw in layout:
            self._place(n, x, y, yaw)
        mujoco.mj_forward(self.model, self.data)
        for _ in range(self.sim.settle_steps):
            mujoco.mj_step(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        self._attempt = 0
        self._tried = []
        self._obs = np.zeros((64, 64, 1), dtype=np.uint8)
        self._observe()
        return self._out(self._obs), {"attempt": 0, "target": SLOTS[self._target].cls, "target_slot": self._target,
                                  "detected": self._det is not None}

    def grasp_at_pixel(self, u: float, v: float, physics: bool = True) -> tuple[bool, dict]:
        """Run the suction primitive at a full-image pixel. Used by step() and by the heatmap tool."""
        info = {"grasp_pixel": (float(u), float(v)), "grasp_point_3d": (np.nan, np.nan, np.nan), "reason": "off_image",
                "tilt_deg": np.nan}
        iu, iv = int(np.floor(u)), int(np.floor(v))
        if not (0 <= iu < self.sim.width and 0 <= iv < self.sim.height):
            return False, info
        d = float(self._depth[iv, iu])
        if d >= self.sim.zfar * 0.99:
            info["reason"] = "no_depth"
            return False, info
        p = self.cam.deproject(u, v, d)
        info["grasp_point_3d"] = tuple(float(c) for c in p)
        seal = check_seal(self.model, self.data, p[0], p[1], self._body[self._target], self.sim)
        info["reason"], info["tilt_deg"] = seal.reason, seal.tilt_deg
        if not seal.ok:
            return False, info
        if not physics:
            return True, info
        ok = lift_and_hold(self.model, self.data, p[0], p[1], seal.z_contact, self._target, self.sim)
        info["reason"] = "ok" if ok else "dropped"
        return ok, info

    def banana_line_distance(self, p) -> float:
        """Distance (m, in the table plane) from a 3D point to the banana's centre line; inf if p is not finite."""
        if not np.all(np.isfinite(p)):
            return float("inf")
        from envs.scene import BANANA_HALF_ANGLE, BANANA_R
        th = np.linspace(-BANANA_HALF_ANGLE, BANANA_HALF_ANGLE, 6)
        s = self._scales.get("banana", 1.0)
        local = np.stack([BANANA_R * np.sin(th), BANANA_R * (1 - np.cos(th)), np.zeros(6)], axis=1) * s
        b = self._body["banana"]
        pts = (self.data.xmat[b].reshape(3, 3) @ local.T).T[:, :2] + self.data.xpos[b][:2]
        q = np.asarray(p, float)[:2]
        best = np.inf
        for a, c in zip(pts[:-1], pts[1:]):
            ab = c - a
            t = np.clip(np.dot(q - a, ab) / np.dot(ab, ab), 0.0, 1.0)
            best = min(best, float(np.linalg.norm(q - (a + t * ab))))
        return best

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        assert action.shape == (2,) and np.all(np.abs(action) <= 1.0 + 1e-6), action
        self._attempt += 1
        if self._det is None:  # nothing detected: a failed attempt, no motion (SPEC.md section 2)
            success, info = False, {"grasp_pixel": (np.nan, np.nan), "grasp_point_3d": (np.nan,) * 3,
                                    "reason": "no_detection", "tilt_deg": np.nan}
        else:
            u, v = action_to_pixel(action, self._det)
            success, info = self.grasp_at_pixel(u, v)
        reward = grasp_reward(success, self._attempt)
        if self.shape_coef > 0 and not success and self._target == "banana":
            d = self.banana_line_distance(info["grasp_point_3d"])
            reward += self.shape_coef * max(0.0, 1.0 - d / self.shape_range)
        terminated, truncated = episode_end(success, self._attempt, self.max_attempts)
        if self.memory and not success and self._det is not None:
            self._tried.append(self._crop.image_to_crop(*info["grasp_pixel"]))
        obs = self._out(self._obs)
        if not (terminated or truncated):
            obs = self._out(self._observe())
        info.update({"attempt": self._attempt, "success": success, "detected": self._det is not None})
        return obs, reward, terminated, truncated, info

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
