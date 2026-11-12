"""Fast-mode suction grasp (SPEC.md section 5).

The cup is a free-floating body (a mocap body) that moves straight down onto (x, y) with its axis
vertical; the arm is not simulated, because the policy never learns arm motion (PLAN.md, M3).

Success rule, applied in order:
  1. The first surface under the cup centre must belong to the target (not a distractor, not the table).
  2. A seal check over the cup footprint: four vertical rays at +/- cup_radius around the centre must
     all hit the target (otherwise air leaks past the rim), and the surface normal estimated from
     those four hits must be within max_tilt_deg of the cup axis.
  3. The cup attaches (a weld is switched on), lifts lift_height, holds hold_time, and the target must
     still have risen by about lift_height.
"""
from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from envs.sim_config import SimConfig

_GEOMGROUP = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)  # ignore the cup's own (group 2) geom
_RAY_START_Z = 2.0


@dataclass
class SealResult:
    ok: bool
    reason: str           # "ok", "miss", "wrong_object", "leak", "tilt"
    z_contact: float = float("nan")
    tilt_deg: float = float("nan")
    hit_body: int = -1


def vertical_hit(model, data, x: float, y: float) -> tuple[int, float]:
    """Cast a ray straight down at (x, y). Returns (body id hit or -1, surface height z)."""
    geomid = np.zeros(1, dtype=np.int32)
    dist = mujoco.mj_ray(model, data, np.array([x, y, _RAY_START_Z]), np.array([0.0, 0.0, -1.0]),
                         _GEOMGROUP, 1, -1, geomid)
    if dist < 0:
        return -1, float("nan")
    return int(model.geom_bodyid[geomid[0]]), _RAY_START_Z - dist


def check_seal(model, data, x: float, y: float, target_body: int, sim: SimConfig) -> SealResult:
    body, zc = vertical_hit(model, data, x, y)
    if body < 0:
        return SealResult(False, "miss")
    if body != target_body:
        return SealResult(False, "wrong_object", zc, hit_body=body)
    r = sim.cup_radius
    zs = {}
    for key, (dx, dy) in {"xp": (r, 0), "xm": (-r, 0), "yp": (0, r), "ym": (0, -r)}.items():
        b, z = vertical_hit(model, data, x + dx, y + dy)
        if b != target_body:
            return SealResult(False, "leak", zc, hit_body=body)
        zs[key] = z
    # normal of the plane through the four footprint heights (central differences)
    nx, ny = -(zs["xp"] - zs["xm"]) / (2 * r), -(zs["yp"] - zs["ym"]) / (2 * r)
    tilt = float(np.degrees(np.arctan(np.hypot(nx, ny))))  # angle between normal and vertical
    if tilt > sim.max_tilt_deg:
        return SealResult(False, "tilt", zc, tilt, body)
    return SealResult(True, "ok", zc, tilt, body)


def _set_weld(model, data, slot_body: int, eq_id: int, cup_body: int) -> None:
    """Weld the object to the cup, keeping their current relative pose (so nothing jumps)."""
    p1, q1 = data.xpos[cup_body], data.xquat[cup_body]
    p2, q2 = data.xpos[slot_body], data.xquat[slot_body]
    r1 = data.xmat[cup_body].reshape(3, 3)
    rel_pos = r1.T @ (p2 - p1)
    q1inv = np.zeros(4)
    mujoco.mju_negQuat(q1inv, q1)
    rel_quat = np.zeros(4)
    mujoco.mju_mulQuat(rel_quat, q1inv, q2)
    model.eq_data[eq_id, :3] = 0.0
    model.eq_data[eq_id, 3:6] = rel_pos
    model.eq_data[eq_id, 6:10] = rel_quat
    model.eq_data[eq_id, 10] = 1.0
    data.eq_active[eq_id] = 1


def lift_and_hold(model, data, x: float, y: float, z_contact: float, slot_name: str, sim: SimConfig) -> bool:
    """Attach, lift, hold. Restores the pre-grasp physics state afterwards so a grasp attempt never
    changes the scene (SPEC.md section 13). Returns True if the target is still held at the top."""
    cup = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "suction")
    body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, slot_name)
    eq = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, f"w_{slot_name}")
    mocap = model.body_mocapid[cup]
    saved = (data.qpos.copy(), data.qvel.copy(), data.mocap_pos.copy(), data.time)
    z0 = float(data.xpos[body][2])
    try:
        data.mocap_pos[mocap] = [x, y, z_contact]
        mujoco.mj_forward(model, data)
        _set_weld(model, data, body, eq, cup)
        n_lift = max(1, int(round(sim.lift_time / model.opt.timestep)))
        n_hold = int(round(sim.hold_time / model.opt.timestep))
        for i in range(n_lift):
            data.mocap_pos[mocap] = [x, y, z_contact + sim.lift_height * (i + 1) / n_lift]
            mujoco.mj_step(model, data)
        for _ in range(n_hold):
            mujoco.mj_step(model, data)
        rise = float(data.xpos[body][2]) - z0
        return bool(np.isfinite(rise) and rise >= sim.lift_height - sim.lift_tolerance)
    finally:
        data.eq_active[eq] = 0
        data.qpos[:], data.qvel[:] = saved[0], saved[1]
        data.mocap_pos[:] = saved[2]
        data.time = saved[3]
        mujoco.mj_forward(model, data)
