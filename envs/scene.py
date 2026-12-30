"""Procedural scene description (SPEC.md section 10): table plane, a fixed camera, a suction
body, and a pool of object bodies. Objects not in the current episode are parked far away.

The paper's V-REP object models are unspecified, so every object is built from MuJoCo primitives.
"""
from __future__ import annotations

import colorsys
from dataclasses import dataclass
from typing import Callable

import numpy as np

from envs.sim_config import SimConfig

BANANA_R = 0.14        # radius of the banana's centre-line arc (m)
BANANA_HALF_ANGLE = np.radians(45.0)
BANANA_TUBE = 0.018    # tube radius (m)


def _f(*xs) -> str:
    return " ".join(f"{x:.6f}" for x in xs)


def _box(hx, hy, hz):
    return lambda s, rgba: [f'<geom type="box" size="{_f(hx*s, hy*s, hz*s)}" rgba="{_f(*rgba)}"/>']


def _cyl(r, hh):
    return lambda s, rgba: [f'<geom type="cylinder" size="{_f(r*s, hh*s)}" rgba="{_f(*rgba)}"/>']


def _sph(r):
    return lambda s, rgba: [f'<geom type="sphere" size="{_f(r*s)}" rgba="{_f(*rgba)}"/>']


def _ell(rx, ry, rz):
    return lambda s, rgba: [f'<geom type="ellipsoid" size="{_f(rx*s, ry*s, rz*s)}" rgba="{_f(*rgba)}"/>']


def _pear(s, rgba):
    """A pear lying on its side: a body lobe (r 3.5 cm) and a neck lobe (r 2.2 cm) along x, both on the table."""
    return [f'<geom type="sphere" size="{0.035*s:.6f}" rgba="{_f(*rgba)}"/>',
            f'<geom type="sphere" pos="{_f(0.042*s, 0, -0.013*s)}" size="{0.022*s:.6f}" rgba="{_f(*rgba)}"/>',
            f'<geom type="capsule" fromto="{_f(0.01*s, 0, -0.004*s, 0.035*s, 0, -0.011*s)}" size="{0.024*s:.6f}" '
            f'rgba="{_f(*rgba)}"/>']


def _banana(s, rgba, tube=BANANA_TUBE):
    """A curved tube: five capsules along a 90-degree arc, so the bounding-box centre is off the body."""
    th = np.linspace(-BANANA_HALF_ANGLE, BANANA_HALF_ANGLE, 6)
    pts = np.stack([BANANA_R * np.sin(th), BANANA_R * (1 - np.cos(th))], axis=1) * s
    return [f'<geom type="capsule" fromto="{_f(*pts[i], 0, *pts[i+1], 0)}" size="{tube*s:.6f}" '
            f'rgba="{_f(*rgba)}"/>' for i in range(5)]


@dataclass(frozen=True)
class Slot:
    name: str
    cls: str                 # detector class label
    geoms: Callable          # (scale, rgba) -> list of <geom .../> strings
    rest_z: float            # body-origin height when resting on the table, at scale 1
    footprint: float         # bounding-circle radius around the body origin, at scale 1
    rgba: tuple              # default colour


SLOTS: dict[str, Slot] = {s.name: s for s in [
    # RL training targets (paper)
    Slot("block", "block", _box(0.03, 0.03, 0.03), 0.03, 0.0425, (0.85, 0.2, 0.2, 1)),
    Slot("banana", "banana", _banana, BANANA_TUBE, 0.125, (0.95, 0.85, 0.2, 1)),
    # the paper's held-out objects (never used in its RL training)
    Slot("apple", "apple", _sph(0.04), 0.04, 0.04, (0.8, 0.1, 0.1, 1)),
    Slot("orange", "orange", _sph(0.035), 0.035, 0.035, (0.95, 0.5, 0.1, 1)),
    Slot("cup", "cup", _cyl(0.035, 0.045), 0.045, 0.035, (0.9, 0.9, 0.9, 1)),  # rim down: flat base up
    # distractors
    Slot("d_box0", "distractor", _box(0.025, 0.04, 0.02), 0.02, 0.048, (0.2, 0.5, 0.8, 1)),
    Slot("d_box1", "distractor", _box(0.035, 0.02, 0.035), 0.035, 0.045, (0.3, 0.7, 0.3, 1)),
    Slot("d_cyl0", "distractor", _cyl(0.025, 0.035), 0.035, 0.025, (0.6, 0.3, 0.7, 1)),
    Slot("d_cyl1", "distractor", _cyl(0.03, 0.02), 0.02, 0.03, (0.2, 0.7, 0.7, 1)),
    Slot("d_sph0", "distractor", _sph(0.03), 0.03, 0.03, (0.9, 0.6, 0.7, 1)),
    Slot("d_sph1", "distractor", _sph(0.025), 0.025, 0.025, (0.5, 0.5, 0.9, 1)),
    # extra crop-like shapes for the AgroBot direction (docs/encoder_fix.md, "Crops"). Kept last so the
    # size draws, body ids and parking spots of every earlier object, and so every earlier scene, are unchanged.
    Slot("tomato", "tomato", _ell(0.034, 0.034, 0.027), 0.027, 0.034, (0.85, 0.15, 0.1, 1)),  # oblate
    Slot("lemon", "lemon", _ell(0.045, 0.031, 0.031), 0.031, 0.045, (0.95, 0.9, 0.2, 1)),     # prolate, lying
    Slot("pear", "pear", _pear, 0.035, 0.066, (0.6, 0.8, 0.2, 1)),
]}
DISTRACTORS = [n for n, s in SLOTS.items() if s.cls == "distractor"]
TRAIN_TARGETS = ["block", "banana"]
HELD_OUT = ["apple", "orange", "cup"]
CROPS = ["apple", "orange", "tomato", "lemon", "pear"]


# Natural colour ranges for the fruit classes, as one or more (hue centre, hue half-range) modes on the [0, 1)
# hue circle
# (PLAN.md M5; SPEC.md section 10). Colours never reach the policy (it sees depth only); they matter for the
# detector, which could not tell same-sized spheres apart if an apple could be any colour.
# Block, cup and distractors keep fully random colours.
NATURAL_HUE = {
    "banana": (0.14, 0.025),
    "lemon": (0.155, 0.02),
    "apple": [(0.99, 0.035), (0.25, 0.04)],  # red or green; never orange (M5: an orange-hued apple of orange
                                             # size was indistinguishable from an orange, docs/m5_yolo.md)
    "orange": (0.075, 0.015),
    "tomato": (0.0, 0.025),
    "pear": (0.2, 0.04),
}


def appearance_rgba(name: str, u: np.ndarray) -> tuple:
    """Colour for one object from three uniform draws u in [0.1, 1.0] (the same draws as fully random RGB,
    so switching colour models never changes any other random draw)."""
    if name not in NATURAL_HUE:
        return (*u, 1.0)
    t = (np.asarray(u, float) - 0.1) / 0.9
    modes = NATURAL_HUE[name] if isinstance(NATURAL_HUE[name], list) else [NATURAL_HUE[name]]
    k = min(int(t[0] * len(modes)), len(modes) - 1)  # the first draw picks the mode, then the hue inside it
    centre, half = modes[k]
    h = t[0] * len(modes) - k
    rgb = colorsys.hsv_to_rgb((centre + (2 * h - 1) * half) % 1.0, 0.55 + 0.45 * t[1], 0.45 + 0.55 * t[2])
    return (*rgb, 1.0)


def park_position(index: int) -> tuple[float, float]:
    return 3.0 + 0.5 * index, 3.0


def rest_z(name: str, sim: SimConfig) -> float:
    """Body-origin height on the table at scale 1 (the banana's depends on its tube radius)."""
    return sim.banana_tube if name == "banana" else SLOTS[name].rest_z


def build_xml(sim: SimConfig, scales: dict[str, float] | None = None, rgbas: dict[str, tuple] | None = None) -> str:
    scales, rgbas = scales or {}, rgbas or {}
    cam = np.asarray(sim.cam_pos, float)
    fwd = np.asarray(sim.cam_lookat, float) - cam
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    bodies = []
    for i, (name, slot) in enumerate(SLOTS.items()):
        s = scales.get(name, 1.0)
        px, py = park_position(i)
        rgba = rgbas.get(name, slot.rgba)
        geoms = "\n      ".join(_banana(s, rgba, sim.banana_tube) if name == "banana" else slot.geoms(s, rgba))
        bodies.append(f'''    <body name="{name}" pos="{_f(px, py, rest_z(name, sim) * s)}">
      <freejoint name="{name}_j"/>
      {geoms}
    </body>''')
    welds = "\n    ".join(f'<weld name="w_{n}" body1="suction" body2="{n}" active="false"/>' for n in SLOTS)
    return f'''<mujoco model="grasp_scene">
  <option timestep="{sim.timestep}" gravity="0 0 -9.81"/>
  <statistic extent="1" center="0.5 0 0"/>
  <visual>
    <global offwidth="{sim.width}" offheight="{sim.height}" fovy="{sim.fovy_deg}"/>
    <map znear="{sim.znear}" zfar="{sim.zfar}"/>
    <quality shadowsize="2048"/>
  </visual>
  <worldbody>
    <light pos="0.5 -0.2 2.0" dir="0 0.1 -1" diffuse="0.9 0.9 0.9" castshadow="false"/>
    <light pos="0.2 0.5 1.5" dir="0.2 -0.4 -1" diffuse="0.3 0.3 0.3" castshadow="false"/>
    <geom name="table" type="plane" size="6 6 0.1" rgba="0.55 0.5 0.45 1"/>
    <camera name="cam" pos="{_f(*cam)}" xyaxes="{_f(*right, *up)}" fovy="{sim.fovy_deg}"/>
    <body name="suction" mocap="true" pos="0 0 3">
      <geom type="cylinder" size="{sim.cup_radius} 0.01" contype="0" conaffinity="0" group="2" rgba="0.1 0.1 0.1 1"/>
    </body>
{chr(10).join(bodies)}
  </worldbody>
  <equality>
    {welds}
  </equality>
</mujoco>'''
