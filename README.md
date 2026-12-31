# AgroBot RL Picker

A simulated reproduction of Chen, Cai & Cheng, "Vision-Based Robotic Object Grasping: A Deep Reinforcement
Learning Approach" (*Machines* 2023, 11, 275): YOLO finds the object, and a Soft Actor-Critic policy chooses
where on it to place a suction cup. It is the base for a fruit-picking arm (AgroBot).

## How it works

Each grasp attempt runs five stages; only the third is learned.

1. **Detect.** YOLO returns the target's bounding box (centre u_c, v_c; width x, height y).
2. **State.** The box is cropped from the depth image and resized to 64×64. Colour is not used.
3. **Act.** The SAC policy outputs a = (a₁, a₂) in [−1, 1]², mapped to a pixel inside the box:
   u = u_c + 1 + (a₁ · x/2 − 0.99), v = v_c + 1 + (a₂ · y/2 − 0.99), as the paper writes it (the 1 and
   0.99 leave a harmless 0.01-pixel offset).
4. **Execute.** The pixel and its depth are turned into a 3D point and the suction cup goes there.
5. **Reward.** +1.5 for success on the first attempt, +1.0 for success on a later attempt, −0.1 per miss.
   An episode ends on success or after 100 attempts.

Training follows the paper: Stage A on one fixed block, then Stage B on randomised scenes (block and banana
targets among distractors, sizes and colours resampled), starting from the Stage A weights. Networks follow the
paper's Figure 7 (one actor, two critics, two target critics, each with its own conv encoder) and hyperparameters
its Table 1 (Adam 1e-3, batch 64, γ 0.99, τ 0.005, α 0.01).

Simulation is MuJoCo with a free-floating suction cup ("fast mode"); the policy never controls the arm, so the
learning problem is the same as with the full arm.

## Status

| Milestone | Result |
|---|---|
| M1 Foundation | spec, config system, dry run |
| M2 SAC core | Pendulum and click-the-spot checks pass |
| M3 Simulation | MuJoCo scene, suction rule, oracle detector, success heatmaps |
| M4 Stage A / B (oracle boxes) | Stage A converges in about 200 episodes. Stage B: 1.68 / 1.66 / 1.65 mean attempts (3 seeds, last 200 episodes; gate is under 2) |
| M5 YOLO in the loop | YOLO11n, mAP@0.5 0.990 to 0.995 per class. Stage B with YOLO: 1.52 / 1.53 / 2.94 |
| M6 Ablations (paper Table 2) | paper's ordering holds on every seed: no pre-training needs 1.4× the attempts (paper 2.7×), no YOLO 30.7× (paper 28.8×) |
| M7 Second simulator as real-robot stand-in | planned |
| M8 AgroBot extensions | planned |

Trained on block and banana, the policy also grasps apple, orange, tomato, lemon and cup it never saw. The
`crops` runs add apple, orange and pear as targets.

## Deviations from the paper

Each is a named, documented choice (`SPEC.md`):

- **Encoder fix.** With the paper's input scaling (depth / 255) and ReLU encoders, the Stage B encoders stopped
  responding to the image and the policy became one fixed action (8.5 to 12.5 mean attempts). Centring the input,
  (depth − 127.5) / 32, and using LeakyReLU in the conv layers fixes it. See `docs/encoder_fix.md`.
- **Primitive objects.** The paper does not say where its V-REP models came from; objects here are procedural
  shapes (box, a curved chain of capsules for the banana, ellipsoids, spheres, cylinders).
- **Natural fruit colours** for the detector, so same-sized spheres can be told apart. See `docs/m5_yolo.md`.

## Layout

```
envs/         MuJoCo grasp env, scene and object definitions, camera, suction rule
perception/   oracle and YOLO detectors, 64×64 state crop
rl/           networks, SAC update, replay buffer
train/        training loop, configs/*.yaml
eval/         evaluation, per-object checks, encoder health, plots
scripts/      run Stage A/B, make the YOLO dataset, train YOLO, sanity checks
tests/        pytest suite
docs/         experiment write-ups
SPEC.md       state, action, reward, networks, hyperparameters, deviations
PLAN.md       milestones and gates
RUNS.md       every run: name, config, seeds, result
```

## Running it

Python 3.11.

```bash
uv venv --python 3.11 .venv && uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m pytest

# Stage A then Stage B with oracle boxes and the encoder fix, one seed
.venv/bin/python scripts/run_m4.py --seed 0 --tag sclk --a-config m4_stageA_sclk.yaml --b-config m4_stageB_sclk.yaml

# Detector: render the dataset, fine-tune YOLO11n from COCO weights (data/weights/yolo11n.pt), check it
.venv/bin/python scripts/make_yolo_dataset.py
.venv/bin/python scripts/train_yolo.py
.venv/bin/python eval/detector_check.py --weights runs/yolo/m5_yolo11n_s0/weights/best.pt

# Stage B with YOLO in the loop, from the Stage A weights above
.venv/bin/python scripts/run_m4.py --seed 0 --a-tag sclk --stages B --b-config m5_stageB_yolo.yaml --b-prefix m5_stageB_yolo
```

Runs write TensorBoard logs and checkpoints to `runs/` and resume if interrupted. Datasets and weights are not
in the repository; the scripts recreate them.

## Reference

Chen, Y.-L., Cai, Y.-R., & Cheng, M.-Y. (2023). Vision-Based Robotic Object Grasping: A Deep Reinforcement
Learning Approach. *Machines*, 11(2), 275.
