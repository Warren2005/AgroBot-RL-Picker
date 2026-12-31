# PLAN.md — fast-track replication

Goal: a working reproduction of Chen, Cai & Cheng (2023) as soon as possible, as the base for later work on the AgroBot fruit-picking arm.

This plan replaces the learn-by-typing, 9-phase schedule in `YOLO + SAC Grasping Replication Roadmap.pdf`. The roadmap is still the reference for *what* to build (its "paper, decoded" section, gap-filling defaults, and per-phase details). This file decides the *order* and what is deferred.

Time figures are targets, not facts. Part-time pace, M4 Air. Revise them once real speeds are measured.

---

## How the schedule got shorter

1. **Write the code directly**: code, tests, configs and plots, with no learn-by-typing scaffolding step.
2. **Vertical slice first.** Get the smallest end-to-end system (fast-mode sim, oracle detector, SAC) training before building anything else. Everything after is improvement of a working pipeline.
3. **Phase 0 shrinks to two cheap checks** (SAC solves Pendulum; click-the-spot toy). They stay because they separate "SAC bug" from "env bug" cheaply. Tabular Q-learning, DQN and the CartPole/Atari warm-ups are dropped.
4. **Full-mode arm motion is deferred.** The paper's policy never learns arm motion, so the learning problem is identical in fast mode (a free-floating suction cup). The UR5e and IK are needed only for videos, the sorting demo, and the fast-vs-full agreement test.
5. **YOLO runs in parallel with training.** Detector data generation and fine-tuning go on in the background while Stage A/B trains with the oracle.
6. **The sim-to-real stand-in (PyBullet) comes last.** It is not needed for Table 2.

Estimated wall-clock to the core replication (M1 to M6): roughly 3 to 5 weeks part-time, dominated by debugging and training runs rather than writing code. The original roadmap budgeted about 13 weeks including learning time.

---

## Milestones

Each milestone ends with a gate that is run and reported honestly. Do not start the next milestone's dependent work until the gate passes (parallel items are noted).

### M1: Foundation (about 1 day)
- `SPEC.md`: state, action, reward, termination, networks, hyperparameters, curriculum, and the roadmap's gap-table defaults. Single source of truth.
- Python 3.11 env; install mujoco, pybullet, torch, ultralytics, gymnasium, tensorboard, pytest, pyyaml.
- Repo skeleton (below), config system (seed, run name, phase tag), `train.py --dry-run` with a dummy env and random policy writing a TensorBoard log.
- Check `torch.backends.mps.is_available()`; render one MuJoCo frame offscreen.
- **Gate:** `python train/train.py --dry-run` works end to end; env checks pass.

### M2: SAC core, verified without the sim (about 2 to 3 days). Parallel with M3.
- `rl/networks.py` (encoder 15→6→4, actor, two critics, two targets: 5 networks), `rl/replay.py` (uint8 depth, capacity 200k), `rl/sac.py` (Eqs. 1 to 7, Polyak 0.005, Adam 1e-3, fixed α=0.01, optional auto-α).
- Tests: shapes, actions in [-1,1], log-prob vs Monte Carlo, target nets change only by Polyak, overfit-one-state check.
- Toys: SAC on Pendulum-v1 (state-vector variant of the networks), and the click-the-spot env with 64×64 image state at γ=0.99 and γ=0.
- Benchmark updates/s on CPU vs MPS; pick the faster.
- **Gate:** tests pass; Pendulum return above -200 on 3 of 3 seeds; click toy over 90% success.

### M3: Simulation vertical slice (about 3 to 5 days)
- MuJoCo scene: table, fixed RGB-D camera, block. Render RGB, depth in metres, segmentation.
- Intrinsics from FOV, `deproject`, camera-to-base transform. Tests: pixel on a known object deprojects onto the surface within 2 mm.
- Suction in **fast mode** (free-floating cup: approach pose, descend, attach, lift 10 cm, hold 1 s). Success rule from the gap table (target object, normal within 25°, still attached after hold).
- `OracleDetector` from the segmentation mask; `perception/state.py` (crop, normalize, resize 64×64, crop-to-image transform with round-trip test within 1 px).
- `GraspEnv` implementing Eqs. 8 to 11, retry loop, termination at success or 100 attempts. Scripted baselines: box centre, random pixel in box.
- Objects: block first. Banana, distractors, and held-out apple/orange/cup are **procedural primitives** (capsule/ellipsoid, sphere, cylinder rim-down). The paper builds its sim in V-REP and does not say where its object models came from, so primitives are not a departure from a known spec. The roadmap's suggestion of YCB meshes is optional (see M7). Decision recorded in `SPEC.md`.
- **Gate:** success heatmap over every pixel in the block's box looks right (top face succeeds; edges, sides, table fail); fast mode at least 5 attempts/s; no trivial all-pixels-succeed criterion.

### M4: Stage A and Stage B with the oracle (about 1 week, mostly run time)
- `train/train.py`: warm-up 500 random steps, 1 gradient step per env step, per-episode and per-update logging, checkpoint every 50 episodes with resume, paper-style plots (raw plus smoothed).
- Stage A: fixed-pose block, 1000 episodes, 3 seeds.
- Stage B: initialise from Stage A; block and banana targets plus 3 to 5 distractors; size/colour resample every 100 episodes.
- **Gate:** Stage A converges within about 200 episodes; Stage B averages under 2 attempts per episode over the last 200 episodes on at least 2 of 3 seeds.
- **Status (2026-11-28):** Stage A passes. Stage B fails with the paper-faithful networks (encoders go image-blind) and passes on 3 of 3 seeds with the encoder fix `sclk` (input scaling plus leaky encoder; `docs/encoder_fix.md`, a named deviation). The `crops` runs add apple, orange and pear as targets for the AgroBot direction. Later milestones unchanged; M5 onward use the `sclk` configuration, with the paper-faithful one kept as a comparison.

### M5: YOLO in the loop (about 3 to 5 days). Starts as soon as M3 is done; runs alongside M4.
- Synthetic dataset: 3,000 to 5,000 rendered scenes with masks-derived YOLO labels, 15% validation. All classes for the detector.
- Fine-tune a pretrained YOLO nano/small from COCO weights (try `device="mps"`, fall back to CPU).
- `YoloDetector` behind the same `Detector` interface as the oracle; config flag switches.
- **Gate:** mAP@0.5 above 0.9 per class in sim; scripted-grasp success with YOLO boxes within 5 points of oracle. Then rerun Stage B with YOLO: the "full system" policy.
- **Status (2026-11-28):** gate met. YOLO11n (`m5_yolo11n_v2`): mAP@0.5 0.990 to 0.995 per class; box-centre grasp within 2 points of the oracle for every object. Full system (Stage B with YOLO, `sclk`): 1.52 / 1.53 / 2.94 last-200 attempts (2 of 3 under 2); crops 1.51 / 2.48 / 1.76. Known limitation: small apples are sometimes taken for distractor balls, and in fast mode a missed detection runs the episode to the cap. `docs/m5_yolo.md`.

### M6: Ablations, Table 2 (about 3 to 5 days, mostly run time)
- Pre_Train, No_Pre_Train, Without_YOLO (whole depth image, whole-image action, capped at 1000 episodes), 3 seeds each.
- Compare **ratios** with the paper (≈2.7× attempts / 2.3× time; ≈28.8× / 15.9×), plus ordering Pre_Train < No_Pre_Train << Without_YOLO.
- Pick 2 or 3 own ablations (γ=0.99 vs 0, fixed vs auto α, depth vs RGB-D, learned vs box-centre baseline).
- **Gate:** results table and plots in `eval/` with a short note on where ratios differ and why. **This is the core replication.**
- **Status (2026-12-30):** gate met (Table 2). Ordering Pre_Train < No_Pre_Train << Without_YOLO on every seed; attempt ratios 1.4x (paper 2.7x) and 30.7x (paper 28.8x). Own ablation: learned policy vs box-centre baseline done. Still to run: gamma, fixed vs auto alpha, depth vs RGB-D. `docs/m6_ablations.md`.

### M7: Real-robot stand-in (optional until M6 is done; about 1.5 to 2 weeks)
- Full mode: UR5e with damped-least-squares IK; fast-vs-full agreement test (over 95% on 200 scripted points).
- Light domain randomization (depth noise and dropout, camera jitter, friction/mass), one run kept paper-faithful.
- Optional: YCB / scanned meshes for banana, apple, orange, cup via obj2mjcf, only if the primitives prove too crude (for example, the banana is too easy and the box-centre baseline wins). That would be a named experiment, not a fix.
- PyBullet twin with the same `GraspEnv`, deliberately different camera/meshes/renderer; injected hand-eye error, depth noise, IK error, tested alone and together.
- Table-3-style evaluation (up to 3 attempts, re-detect after failure; 20 block trials, 10 to 20 for others), in both simulators. Sorting demo video.
- **Gate:** two-simulator Table 3, a short write-up of which error source hurt most, a demo video.

### M8: Extensions toward the AgroBot arm (open-ended)
Plants and detachment, gripper actions, learned arm control (the first genuinely sequential RL), and a swap to the real arm's description. Own results note per extension. Must not block M1 to M6.

---

## Critical path and parallelism

```
M1 ─┬─ M2 (SAC + toys) ───────────┐
    └─ M3 (sim slice) ─┬─ M4 (A/B, oracle) ─┬─ M6 (ablations) ─ M7 ─ M8
                       └─ M5 (YOLO) ────────┘
```

M2 and M3 are independent. M5 needs M3 only. M4 needs both M2 and M3. M6 needs M4 and M5. Long training runs go in the background while the next code is written.

## Repo layout (from the roadmap)

```
envs/         mujoco_grasp.py, pybullet_grasp.py, assets/
perception/   oracle.py, yolo_detector.py, state.py
rl/           networks.py, sac.py, replay.py
train/        train.py, configs/*.yaml
eval/         evaluate.py, ablations.py
tests/
SPEC.md  PLAN.md  RUNS.md  docs/
```

## Known risks to speed

- **Thermal throttling** on the fanless Air: runs capped near 1 to 2 hours, checkpoint every 50 episodes, resume supported.
- **A trivial success rule** hides a broken learning problem. The heatmap gate exists to catch this.
- **MuJoCo suction** has no built-in suction model; the adhesion actuator or weld toggle may need tuning. The fast mode keeps this isolated.
- **Primitive objects** may be too easy (box-centre baseline wins on the banana). The M3 heatmap and baseline checks look for this. Recorded in `SPEC.md`.
- **Single seeds mislead.** Three seeds for every headline claim, even in the fast track.
