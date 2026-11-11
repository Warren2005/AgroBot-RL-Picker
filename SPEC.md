# SPEC.md — single source of truth

Source: Chen, Cai & Cheng, *Machines* 2023, 11, 275 ("the paper"), as decoded in `YOLO + SAC Grasping Replication Roadmap.pdf` ("the roadmap"), plus the project decisions below. Code cites section numbers here. **Changing anything in this file is a named experiment** with its own run name; record it in the Deviations section.

Status tags: **[paper]** stated in the paper. **[roadmap]** default chosen by the roadmap's gap table. **[project]** decided here. **[open]** to be fixed during the named milestone.

---

## 1. Pipeline

Per grasp attempt (only step 3 is learned):

1. Detect: the detector returns the target's box `(u_c, v_c, x, y)` in full-image pixels. [paper]
2. State: crop the box from the aligned depth image, normalize, resize to 64×64×1 (colour dropped). [paper]
3. Act: SAC outputs `a = (a1, a2) ∈ [-1, 1]²`. [paper]
4. Execute: pixel → depth → 3D camera point → robot base frame → IK → suction cup moves there. [paper]
5. Reward (section 3), then the scene is re-rendered and the loop repeats until success or the attempt cap. [paper]

## 2. Interfaces (stable; the AgroBot simulation will implement the same API)

- `GraspEnv` (Gymnasium): `reset() -> obs, info`; `step(action) -> obs, reward, terminated, truncated, info`. `obs`: `uint8` array `(64, 64, 1)`. `action`: `float32` `(2,)` in `[-1, 1]`. `info` keys: `attempt` (1-indexed), `success`, `grasp_pixel`, `grasp_point_3d`. [project]
- `Detector` (`perception/detector.py`): `detect(rgb, target_class, **kw) -> Detection | None`. `Detection = (cls, u_c, v_c, x, y)`. Implementations: `OracleDetector` (from the segmentation mask), `YoloDetector`; selected by a config flag. [project]
- A detector returning `None` (target not found) counts as a failed attempt: reward −0.1, attempt counter increments, scene re-rendered. [project]
- `perception/state.py`: returns the 64×64 state **and** the crop-to-image mapping, so a point in the crop maps back to the same full-image pixel within 1 px. [project]

## 3. Action to pixel and reward

Action to grasp pixel (Eqs. 8 to 10) [paper]:

```
Δu = 1 + (a1·x/2 − 0.99)      Δv = 1 + (a2·y/2 − 0.99)
u = u_c + Δu                  v = v_c + Δv
```

Simplifies to `a1·x/2 + 0.01`. Implemented exactly as written, including the 0.01 term. `x`, `y` are the box width and height.

Reward (Eq. 11) [paper, overlap resolved by roadmap]:

| Event | Reward |
|---|---|
| Success on attempt 1 | +1.5 |
| Success on a later attempt | +1.0 |
| Each failed attempt | −0.1 |

Max episode return is 1.5.

## 4. Termination

- `terminated = True` on success. [paper]
- `truncated = True` after 100 attempts without success. [paper]
- SAC's bootstrap mask `done` uses `terminated` only. A truncated final step still bootstraps. [project]

## 5. Success criterion in simulation (the paper does not specify one)

[roadmap] A ray through the chosen pixel must hit the **target** object (not a distractor or the table). The surface normal at the hit must be within **25°** of the suction-cup axis. The cup then attaches, lifts **10 cm**, and the target must still be attached after holding **1 s**. If any step fails, the attempt fails.

Constants live in config, not code. The M3 gate checks that this rule is not trivially satisfied (success heatmap).

## 6. Networks (Figure 7) [paper + roadmap]

All convs have no padding. Input `64×64×1`.

| Layer | Actor | Critic ×2 (and target critic ×2) |
|---|---|---|
| Conv1 | 32 filters, 8×8, stride 4, ReLU → 15×15 | same |
| Conv2 | 64 filters, 4×4, stride 2, ReLU → 6×6 | same |
| Conv3 | 64 filters, 3×3, stride 1, ReLU → 4×4 (1024 flat) | same |
| FC1 | 512, ReLU | 512, ReLU, then concat action (2) |
| FC2 | 64, ReLU | 64, ReLU |
| FC3 | 64, ReLU | 64, ReLU |
| Output | mean (2) and log-std (2) heads | 1, linear (Q) |

- Five networks in total: actor, 2 critics, 2 target critics. [paper]
- Policy: squashed Gaussian. Mean and log-std heads, log-std clamped to `[-20, 2]`, sample `u = μ + σ·ε`, `a = tanh(u)`, log-prob corrected by `Σ log(1 − a² + 1e-6)`. [roadmap]
- Separate encoders per network (as drawn in Fig. 7). A shared encoder is a later named experiment. [roadmap]
- Parameter counts (hand-computed; asserted in tests at M2): conv encoder 71,840; actor 633,892; each critic 633,825.

## 7. SAC and hyperparameters

| Setting | Value | Tag |
|---|---|---|
| Optimizer | Adam | paper (Table 1); "SGD" in Eq. 3 means stochastic minibatch gradients |
| Learning rate | 1e-3 | paper |
| Replay buffer | 200,000 | paper |
| Batch size | 64 | paper |
| Discount γ | 0.99 | paper |
| Target smoothing τ | 0.005 | paper |
| Entropy temperature α | 0.01, fixed (auto-α switch available, off by default) | paper / roadmap |
| Critic target | `r + γ(1−d)(min(Q1', Q2')(s', a') − α log π(a'|s'))`, `a' ~ π(s')` | roadmap (Eq. 3 shows one Q') |
| Critic loss | MSE per critic (Eq. 1) | paper |
| Actor loss | `α log π(a|s) − min(Q1, Q2)(s, a)` with reparameterized `a` (Eqs. 5 to 7) | paper |
| Gradient steps per env step | 1 | roadmap |
| Warm-up | 500 random-action steps before learning | roadmap |
| Depth storage in buffer | uint8 (or float16) | roadmap |

## 8. State extraction

[roadmap] Crop the target box from the aligned depth image. Clip depth to the table's depth range, scale to `[0, 1]`, subtract the crop's median depth. Resize to 64×64 **without** keeping aspect ratio. Keep the transform that maps crop coordinates back to full-image pixels.

Camera: fixed RGB-D, 640×480 render. Vertical FOV, pose and the camera-to-base transform come from the scene file. [open: M3]

## 9. Curriculum [paper + roadmap]

- **Stage A:** one building block, fixed pose, no distractors, 1000 episodes.
- **Stage B:** random poses and 3 to 5 distractors from a fixed pool, 1000 episodes, initialized from Stage A weights. Every 100 episodes, resample sizes (scale 0.8 to 1.2) and colours (random RGB) per category. Block and banana are the RL targets.
- Held-out objects (apple, orange, cup rim-down) are never used in RL training.
- Scene keeps evolving after a failed attempt (physics continues); the state is rebuilt from a fresh render each attempt.

## 10. Objects (project decision)

The paper builds its simulation in V-REP and does not state where its object models came from. The project uses **procedural primitives**:

| Object | Primitive |
|---|---|
| Building block | box |
| Banana | capsule / ellipsoid (fixed smooth shape) |
| Apple, orange | sphere |
| Cup | cylinder, rim down |
| Distractors | mixed boxes, spheres, cylinders |

YCB / scanned meshes were the roadmap's optional suggestion and are **not** used. If primitives prove too easy (for example the box-centre baseline solves the banana), switching to meshes is a named experiment (PLAN.md, M7).

## 11. Metrics (defined up front)

Per episode: return, attempts, first-attempt success. Per run: cumulative attempts to convergence, wall-clock time. Compare ratios with the paper, not raw seconds:

| Run | Paper time (s) | Paper attempts |
|---|---|---|
| Pre_Train | 6,443 | 1,323 |
| No_Pre_Train | 15,076 | 3,635 |
| Without_YOLO | 102,580 | 38,066 |

Real-arm results for the Table 3 analogue: block 19/20, cup 9/10, orange 8/10, apple 6/10, banana 6/10.

## 12. Run conventions

Every run has `seed`, `run_name` (milestone + variant, e.g. `m4_stageA_oracle_s1`), and `phase` in its YAML config, saved to `runs/<run_name>/config.yaml` with the TensorBoard log. Three seeds for headline claims. Checkpoint every 50 episodes; runs resume.

## 13. Deviations from the paper and open items

| Item | Status |
|---|---|
| Training simulator: MuJoCo instead of V-REP | Deviation (roadmap) |
| Arm: UR5e instead of ITRI A7; suction cup added at the flange | Deviation (roadmap) |
| Detector: Ultralytics YOLO nano/small instead of YOLOv3 | Deviation (roadmap) |
| Real robot replaced by a PyBullet twin with injected errors (M7) | Deviation (roadmap) |
| Fast mode (free-floating cup) used for training | Deviation; same learning problem (policy never learns arm motion) |
| Primitive objects instead of meshes | Project decision (section 10) |
| MuJoCo depth accuracy: the renderer warns `ARB_clip_control unavailable ... depth accuracy will be limited` on this machine | [open: M3] The 2 mm deprojection test decides whether this matters; fall back to a segmentation/ray-cast depth if needed. |
| PyBullet does not build from source via pip on this machine | [open: M7] try conda-forge |
| Base git branch: repo has `master` and `rl-agropicker-learning`, not `main` | [open] to confirm |
