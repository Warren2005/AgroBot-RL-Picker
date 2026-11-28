"""All simulator constants in one place (SPEC.md sections 5, 8, 10). Nothing here is hard-coded
elsewhere, so a deviation is a config change that can be named as an experiment."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SimConfig:
    # camera: fixed RGB-D, above and to the side of the workspace (paper: Kinect at upper right)
    width: int = 640
    height: int = 480
    fovy_deg: float = 45.0
    cam_pos: tuple = (0.5, -0.35, 0.9)
    cam_lookat: tuple = (0.5, 0.0, 0.0)
    znear: float = 0.05
    zfar: float = 5.0
    # world frame == robot base frame; the table surface is the plane z = 0
    workspace_x: tuple = (0.30, 0.70)
    workspace_y: tuple = (-0.25, 0.25)
    timestep: float = 0.002
    settle_steps: int = 100
    # suction success rule (roadmap gap table)
    cup_radius: float = 0.012
    max_tilt_deg: float = 25.0
    lift_height: float = 0.10
    lift_time: float = 0.5
    hold_time: float = 1.0
    lift_tolerance: float = 0.01
    # depth normalization (SPEC.md section 8): clip to [near, far], scale to [0, 1], subtract median
    depth_near: float = 0.6
    depth_far: float = 1.3
    # banana tube radius (m); 0.018 is the design value, larger is the gentler-banana experiment (SPEC section 10)
    banana_tube: float = 0.018
    # curriculum
    stage_a_xy: tuple = (0.5, 0.0)
    n_distractors: tuple = (3, 5)
    scale_range: tuple = (0.8, 1.2)
    resample_every: int = 100
