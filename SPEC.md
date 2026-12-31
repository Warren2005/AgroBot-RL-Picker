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

How the rule is implemented in fast mode (`envs/suction.py`; constants in `envs/sim_config.py`): the cup axis is vertical, so the cup moves straight down onto the grasp point's (x, y). [project]

1. A vertical ray at (x, y) must first hit the **target** (not a distractor, not the table).
2. Seal check over the cup footprint: four vertical rays at ±`cup_radius` (1.2 cm) around (x, y) must all hit the target (otherwise air leaks past the rim), and the normal of the plane through those four hit heights must be within 25° of vertical.
3. A weld to the target is switched on, the cup lifts 10 cm over 0.5 s and holds 1 s; the target must have risen by at least 9 cm. The physics state is restored afterwards, so an attempt never changes the scene.

Consequences (checked by `eval/heatmap.py`): on a block only the top face minus a 1.2 cm margin succeeds (cup footprint must fit); on a sphere only the area around the apex succeeds; on the banana only a narrow band (about ±6 mm) along the tube centre line.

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
- **Encoder fix (`sclk`, M4; `docs/encoder_fix.md`).** With the paper's ReLU encoders and `obs / 255` input, every finished Stage B network went image-blind (all encoder units dead). The project's working configuration therefore feeds the network `(obs - 127.5) / 32` (config `obs_scale: 32`; fills a gap, the paper does not say how the crop is scaled for the network) and uses LeakyReLU(0.01) in the three conv layers (config `activation: leaky`; a deliberate deviation from Fig. 7). Everything else in this table is unchanged. The paper-faithful version stays the code default and is the `ctl`/baseline runs. [project]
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

Camera (project decision; the paper only says a Kinect v2 sits at the upper right of the arm): fixed RGB-D, 640×480 render, vertical FOV 45° (f = 579.4 px), at (0.5, −0.35, 0.9) m looking at (0.5, 0, 0) (about 69° elevation). The world frame **is** the robot base frame; the table is the plane z = 0 and objects are spawned in x ∈ [0.30, 0.70], y ∈ [−0.25, 0.25]. The camera-to-base transform is read from the scene (the hand-eye calibration stand-in; M7 adds noise). Pixel coordinates are continuous (pixel i covers [i, i+1)). Depth is MuJoCo's z-depth in metres. `znear`/`zfar` are fixed at 0.05/5 m.

Stored observation (uint8, so the 200k buffer stays small), with `depth_near` = 0.6 m and `depth_far` = 1.3 m:

```
d_n = (clip(depth, near, far) − near) / (far − near)        ∈ [0, 1]
x   = d_n − median(d_n over the crop)                       ≈ [−0.5, 0.5]
obs = round(clip(127.5 + 255·x, 0, 255))                    uint8; networks consume obs / 255
```

One level is about 2.4 mm of depth; a block top 6 cm above the table is about 25 levels.

## 9. Curriculum [paper + roadmap]

- **Stage A:** one building block, fixed pose, no distractors, 1000 episodes.
- **Stage B:** random poses and 3 to 5 distractors from a fixed pool, 1000 episodes, initialized from Stage A weights. Every 100 episodes, resample sizes (scale 0.8 to 1.2) and colours per category: fully random RGB for the block, cup and distractors, natural colour ranges for the fruit (M5 decision, section 10). Block and banana are the RL targets.
- Held-out objects (apple, orange, cup rim-down) are never used in RL training in the paper-faithful runs. The `crops` runs (AgroBot direction, section 10) train on apple, orange and pear as well and hold out tomato, lemon and cup instead.
- After a failed attempt the state is rebuilt from a fresh render. **M3 deviation:** in fast mode the cup does not disturb the scene, so the retry image is identical unless an appearance/pose change happens elsewhere; the retry loop is still exercised because the policy is stochastic. A disturbance model (knocking objects) is a possible named experiment.

## 10. Objects (project decision)

The paper builds its simulation in V-REP and does not state where its object models came from. The project uses **procedural primitives** (`envs/scene.py`; all dimensions in metres, scale 1):

| Object | Primitive |
|---|---|
| Building block | box, half-sizes 0.03 × 0.03 × 0.03 (6 cm cube) |
| Banana | five capsules of radius 0.018 along a 90° arc of radius 0.14: 22 cm long, 4.1 cm sagitta (curved on purpose, so the bounding-box centre is off the body) |
| Apple, orange | spheres, radius 0.04 and 0.035 |
| Cup | cylinder, radius 0.035, half-height 0.045, rim down (flat base up) |
| Distractors | two boxes, two cylinders, two spheres (3 to 5 drawn per episode) |

Measured on this design (M3): a random grasp inside the banana's box succeeds about 11% of the time, while the box-centre grasp works at only about 0% to 5% of yaws, so the banana has headroom for a learned policy. The block is not trivial either: in Stage B layouts the box-centre grasp succeeds first try about 90% of the time (it fails on small, scaled-down blocks, because the detector box also covers the block's visible front face and so its centre sits toward the front edge), and a random pixel in the box succeeds about 17%. If the banana turns out too hard to learn in M4, a gentler arc or a smaller cup radius is a named experiment.

YCB / scanned meshes were the roadmap's optional suggestion and are **not** used. If primitives prove too easy (for example the box-centre baseline solves the banana), switching to meshes is a named experiment (PLAN.md, M7).

Stress-test findings (`scripts/m3_stress.py`, M3): all 300 random Stage B scenes are solvable (smallest success region: 194 px for the block, 324 px for the banana; about 6% to 29% of the action square). A small CNN trained to predict the success map from the 64×64 state picks a successful first grasp on 100% of held-out block scenes and 98% of banana scenes, so the state carries enough information (this is a supervised upper bound, not a measure of RL sample efficiency). A successful grasp point survives a 3 mm positioning error 70% of the time on the block and 51% on the banana (6 mm: 46% and 8%), so the banana demands millimetre accuracy. Objects are kept fully inside the camera view when spawned (8 px margin). Pass `appearance_seed` to make sizes/colours a function of (seed, block index) only, so training and evaluation environments see the same appearances.

**M2 findings (SAC core).**

- Implementation: `rl/networks.py`, `rl/replay.py`, `rl/sac.py`. Parameter counts match the hand-computed values above. During the actor step the critics' weights are frozen (gradients still flow through them to the action); this does not change the maths and saves time.
- Speed (M4 Air, batch 64, one full update): CPU about 7 updates/s, MPS about 51. Training uses MPS. The conv encoder is the cost; the sim (about 75 attempts/s) is not the bottleneck.
- Pendulum-v1 (vector variant, auto-alpha, 15k steps): final return about -175 on seeds 0, 1 and 2 (gate: above -200). Passed.
- Click-the-spot toy (`envs/click_toy.py`, Eq. 11 reward, up to 20 attempts, 64x64 image state), first-try success of the deterministic policy, seed 0, 8k steps: gamma 0 = 98%, 0.5 = 94%, 0.9 = 86%, 0.99 = 77%. At gamma 0.99 it reaches only about 85% by 25k steps. **The 90% gate is met at gamma 0 and not at gamma 0.99.**
- Likely reason (not yet proven): in a retry task a failure is not terminal and the scene does not change, so retrying is almost free in value terms. At gamma 0.99 the Q-gap between hitting now (1.5) and failing then retrying (about -0.1 + 0.99 V) is small, and the critic has to resolve it through its own bootstrapped estimate. Learning slows monotonically as gamma rises. The bootstrap code itself is checked by `test_bootstrap_reaches_discounted_value` (Q approaches 1/(1-gamma)) and `test_done_mask_blocks_bootstrap`. Consequence for M4: expect Stage A at gamma 0.99 to be slower than the toy at gamma 0; gamma 0 is a candidate named ablation (PLAN M6).

**M4 findings (oracle detector, gamma 0.99, 3 seeds, `runs/m4_stage{A,B}_oracle_s{0,1,2}`).**

- **Stage A passes.** Trailing-50 mean attempts reaches 2.0 at episode 224, 203 and 200 (701, 667 and 672 attempts); mean attempts over the last 200 episodes is 1.00 on all seeds; held-out first-try success 100% (100 scenes). Each run takes about 1.5 to 2.5 minutes. Stage A is a single fixed scene, so this says little about Stage B difficulty.
- **Stage B fails the gate** (under 2 mean attempts over the last 200 episodes on at least 2 of 3 seeds). Seeds 0, 1, 2: 8.5, 9.4 and 12.5 attempts per episode, 10.6k, 9.2k and 12.7k total attempts, about 22 minutes each (three runs sharing the machine).
- **Split by target:** the block is learned (1.5 to 1.65 attempts per episode in the last 200; held-out first-try success 100% on all seeds; per-attempt success of the stochastic policy about 70% to 75% against 17% to 22% for a random click). The banana is not solved (14.6, 16.2 and 21.7 attempts per episode in the last 200; held-out first-try success 14%, 0% and 0%).
- **Is the banana policy learning or random?** Measured on unseen banana scenes (24 per seed, 150 samples per scene, no physics, cap 100): per-scene success probability, random click vs trained stochastic policy: seed 0 7.8% vs 21.8%; seed 1 12.0% vs 12.5%; seed 2 11.9% vs 13.0%. So seed 0 learned something real (about 2.8x random), seeds 1 and 2 are at roughly random level. The policy's single most likely action (deterministic) succeeds 5%, 0% and 0% of the time. Expected attempts per episode (capped geometric): random 14.3, 9.1, 9.3; policy 31.4, 12.7, 20.1. The policy is worse than random on this measure because its failures are concentrated: 8 of 24 scenes on seed 0 have success probability under 2%, and each such episode burns the full 100 attempts (on seed 2, episodes 600 to 800, 29 capped episodes used 77% of all banana attempts).
- **Correction of an earlier claim:** the M4 report said the banana's per-attempt success (about 5%) was "at or below" a random click (7% to 10%). That compared attempt-weighted training numbers (hard scenes use up to 100 attempts each, so they dominate) with scene-weighted random numbers. It was not a like-for-like comparison. The measurements above are.
- Not yet established: whether the cause is the banana's millimetre tolerance and thin curved success band (section 10 stress-test), a single-peaked policy that averages over many valid grasp points and lands off the banana, the loss of exploration after Stage A (fixed alpha 0.01, no warm-up), or the unchanged-scene retries. These are candidates for named experiments, not changes to the replication run.
- **Stage B exploration experiments (single settings, 3 seeds each, last-200 mean attempts; full table in `docs/stage_b_banana_options.md` and `RUNS.md`).** Baseline 8.5/9.4/12.5. `warm` (500 random warm-up steps): 5.2/6.9/6.4, stuck scenes gone, banana still near random. `warmauto` (warm-up plus auto-alpha, target entropy -2): 21.6/24.1/30.9, worse than baseline; alpha fell from 0.01 to about 0.001-0.004 and entropy sat below the target, so the policy tightened instead of widening (this setting was too low; a higher target is untested). `mem` (second input channel marking failed attempts): 4.6/6.6/7.7, better than baseline, block intact, banana still 8-10 attempts and 0-10% first try. `rw` (replay success_boost 5, attempt_decay 0.5): 39.2/54.0/43.3, banana collapsed (up to 100 attempts), block about 1.0 (likely cause: batches dominated by block successes; untested). No variant meets the Stage B gate. The block is solved by the paper-faithful baseline; the banana is not solved by any training-side change tried so far.
- **Default architecture for the block (what is committed).** The paper-faithful pipeline: oracle box, 64x64x1 depth crop, Figure 7 networks, Table 1 hyperparameters, gamma 0.99, fixed alpha 0.01, no warm-up, uniform replay, Stage A then Stage B curriculum. `memory`, `warmup_steps`, `auto_alpha`, `replay_success_boost` and `replay_attempt_decay` exist as config options and are off by default.
- **Banana explorations X1-X6 (3 seeds each; full tables in `docs/stage_b_banana_options.md`, run list in `RUNS.md`).** Last-200 mean attempts: thicker tube 0.027 / 0.036 m (diagnostic only, not a design option): 3.6/3.2/9.1 and 2.6/2.8/4.2; memory + warm-up 14.6/5.8/8.2; near-miss reward shaping 8.2/6.2/46.3; auto-alpha with entropy target 0 or 1: 5.9/8.0/9.3 and 5.6/5.0/6.3; **3-Gaussian mixture policy (`mix`) 2.7/3.0/4.5**, the only change that makes the banana aimable (first-attempt hit rate 31/45/36% vs 7/11/10% for a random click) and the best thin-banana result; mixture + memory + warm-up 6.8/4.3/5.7. No variant meets the Stage B gate.
- **Decision (user, 2026-11-28): the banana is parked** as a design target; it is not a crop the AgroBot will meet. (Superseded for the gate by the encoder fix below: with live encoders the banana is learned without banana-specific changes, and the mixture policy is no longer needed for it.)
- **Encoder death (found during the diagnosis; resolved by the encoder fix, next item).** In every finished Stage B run, including the paper-faithful baseline, the actor's and critics' convolutional encoders output exactly zero for every scene (all ReLU units dead), so the policy is a constant action that does not read the image. It also occurs from a fresh network, so Stage A is not the only cause. Cause not established. Because of this, the block results are a constant action that works on the block, and no Stage B policy here generalises across object shapes or orientations. This must be resolved before the project relies on a learned, image-conditioned policy for AgroBot targets (see `docs/approaches.md`).
- **Encoder fix and the Stage B gate (`docs/encoder_fix.md`, 5 rounds, controls and 3 seeds).** Shared critic-trained encoder alone, input scaling alone, and leaky units alone each fail on at least one seed (encoders die again, or leaky units all sit on their negative side so the features stop varying). Input scaling plus a leaky encoder (`sclk`, configs `m4_stageA_sclk.yaml` / `m4_stageB_sclk.yaml`) keeps the encoders alive and the policy image-dependent on every seed. **Stage B gate met on 3 of 3 seeds: 1.68 / 1.66 / 1.65 mean attempts over the last 200 episodes** (baseline 8.5 / 9.4 / 12.5; a control rerun of the baseline on the current code reproduces 8.52). Held-out first-try success: banana 86 / 70 / 74%, block 93 / 100 / 100%. The policy reads the image: against the box-centre click (which needs no image) the banana's most likely action goes from 0% to 69-75%, and the block-and-banana policy, never trained on them, hits apple 100%, orange 94-100%, tomato 100%, lemon 88-100% and cup 100% of unseen scenes. It does not transfer to the two-lobed pear (38-44%, the same as the box centre).
- **Crops (`m4_stageB_crops.yaml`; deviation: the paper's RL targets are block and banana only).** New objects tomato (oblate ellipsoid), lemon (prolate, lying) and pear (two lobes, lying), appended after the original objects so earlier scenes are unchanged. Stage B on block, banana, apple, orange and pear (1500 episodes, from the `sclk` Stage A), tomato, lemon and cup held out: last-200 mean attempts 1.73 / 1.55 / 1.45; most-likely-action hit rate on unseen scenes 1.00 for block, apple, orange, tomato, lemon and cup on all seeds, pear 0.94-1.00, banana 0.56-0.88. A mixture policy or gamma 0.5 on top did not improve the banana. Its remaining gap is most likely precision (a 12 mm success band is 3 to 4 crop pixels wide).

**M5: detector (`docs/m5_yolo.md`).** Dataset: 4,000 rendered scenes (15% validation), 2 to 4 object classes plus 2 to 5 distractors each, random poses, sizes, colours, light strength and direction, 1 cm camera jitter; labels are the visible-pixel boxes, identical to the oracle's (test). Classes: block, banana, apple, orange, cup, tomato, lemon, pear, distractor. Model `m5_yolo11n_v2` (20 epochs from COCO, then 10 more after the apple colour fix): validation mAP@0.5 0.990 to 0.995 per class. On RL-style scenes with a new appearance each scene (100 per object), YOLO finds 97% to 100% of every object, box IoU with the oracle 0.97 to 0.99, and box-centre grasp success with YOLO boxes within 2 points of the oracle for every object. **Detector gate met.** Inference on CPU is about 50 to 150 ms per image; RL uses `yolo_device: cpu`. **Full system** (Stage B with YOLO, `m5_stageB_yolo.yaml`, from the `sclk` Stage A): last-200 attempts 1.52 / 1.53 / 2.94, Stage B gate met (2 of 3); oracle-box equivalent 1.68 / 1.66 / 1.65. Crops with YOLO: 1.51 / 2.48 / 1.76. Known limitation: small apples are sometimes taken for distractor balls, and in fast mode a missed detection repeats on every retry, so the episode runs to the cap.

**M6: Table 2 (`docs/m6_ablations.md`).** 1000 Stage B episodes, 3 seeds, YOLO, `sclk`. Total attempts (mean): Pre_Train 2,474, No_Pre_Train 3,511 (1.4x; paper 2.7x), Without_YOLO 76,054 (30.7x; paper 28.8x). Time ratios 1.1x and 10.2x (paper 2.3x and 15.9x); attempts are the reliable measure. **Ordering Pre_Train < No_Pre_Train << Without_YOLO holds on every seed; gate met.** No_Pre_Train also ends worse (last-200 attempts 2.8 to 3.7, gate missed). Counting Stage A (about 1,470 attempts), Pre_Train costs about 3,950 in total. The pre-training gap is about half the paper's, most likely because the box crop already makes the block easy from scratch; the extra attempts come almost entirely from banana episodes. Learned policy beats the box-centre click on every object except the pear.

## 11. Metrics (defined up front)

Per episode: return, attempts, first-attempt success. **Convergence** (code: `train.convergence`): the first episode whose trailing-50 mean attempts is at most 2.0, and the attempts spent up to it. Per run: cumulative attempts to convergence, wall-clock time. Compare ratios with the paper, not raw seconds:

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
| Detector: Ultralytics YOLO nano/small instead of YOLOv3 | Deviation (roadmap). M5: YOLO11n (2.6 M parameters) fine-tuned from COCO on 4,000 rendered scenes (`docs/m5_yolo.md`) |
| Fruit colours: natural ranges (apple red or green, banana and lemon yellow, orange orange, tomato red, pear green-yellow) instead of fully random RGB | Project decision (M5). With random colours same-sized spheres are indistinguishable to a detector. The policy sees depth only, and the colour uses the same random draws, so every RL depth scene is unchanged (checked by hash) |
| Real robot replaced by a PyBullet twin with injected errors (M7) | Deviation (roadmap) |
| Fast mode (free-floating cup) used for training | Deviation; same learning problem (policy never learns arm motion) |
| Primitive objects instead of meshes | Project decision (section 10) |
| MuJoCo depth accuracy: the renderer warns `ARB_clip_control unavailable ... depth accuracy will be limited` on this machine | Resolved (M3): with znear 0.05 / zfar 5 the render matches exact ray casting to about 1e-6 m; deprojected pixels land within 2 mm of the surface (tests). The warning is harmless. |
| PyBullet does not build from source via pip on this machine | [open: M7] try conda-forge |
| Base git branch is `master` (no `main`; remote `origin` on GitHub; `rl-agropicker-learning` is an unused branch) | Resolved |
| Encoder fix: input `(obs - 127.5) / 32` and LeakyReLU encoder (`sclk`) | Deviation (M4), needed for the networks to read the image; paper-faithful version kept as the code default and baseline. See `docs/encoder_fix.md` |
| RL targets extended to apple, orange and pear; tomato, lemon added as held-out crops (`crops`) | Deviation (M4, AgroBot direction); the paper's apple and orange were held out |
| Discount gamma = 0.99 (paper) may be too large for a near-bandit task; the M2 toy learns faster at smaller gamma | [open: named experiment at M6, and again for fruit picking]. See `docs/discount_factor.md`. |
| Without_YOLO (M6): the paper says only "the entire image as the input" | Project decision: the box is the whole image (state = whole depth image at 64x64, action over the whole image), success still requires the episode's target, Stage B from random weights (Stage A weights were learned on box crops). Pre_Train and No_Pre_Train use YOLO and `sclk`; No_Pre_Train differs from Pre_Train only in its starting weights |
