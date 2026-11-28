# Encoder fix: making the networks read the image

## The problem

In every finished Stage B run (paper-faithful baseline included) the convolutional encoders of the actor and
both critics output exactly zero for every scene: every ReLU unit is dead. The policy is then one fixed action
distribution set by its biases, whatever the camera shows. Evidence and the time course are in
`docs/stage_b_banana_options.md` ("Diagnosis").

Why this matters: a policy that does not read the image cannot adapt to an object's shape, size or orientation,
which is the whole point for AgroBot crops. The block "works" only because the detector crop is centred on it,
so a fixed action near the crop centre hits most blocks.

## What the input looks like

The state is the detector box cropped from the depth image, scaled to [0, 1] over 0.6 to 1.3 m, minus the
crop's median, stored as uint8 around 127.5 (one grey level is about 2.4 mm). The paper's networks take
`obs / 255`, so the input is about 0.5 everywhere and a 6 cm block top differs by about 0.1.

The input is learnable: in the M3 stress test the same encoder, same `obs / 255` input and Adam 1e-3, trained
supervised on success maps, picked a successful first grasp on 100% of block and 98% of banana scenes. So the
loss of image information comes from the RL training signal, not from the input or the network size.

## Hypothesis

- On the block a fixed action already works about 90% of the time, so neither critic nor actor needs the image
  to do well on half the data.
- Banana successes are rare, so the image-dependent part of the critic's target is a weak signal.
- The actor's gradient into its own encoder only says "move towards actions the critic likes"; with a blind
  critic that signal has no image content at all.
- With little useful gradient, Adam's normalised (fixed-size) steps random-walk the conv weights and biases;
  once a ReLU unit's input is negative on every scene it gets no gradient and stays dead.

## How we measure it (`eval/encoder_health.py`)

Per target, on 16 unseen scenes:
- encoder dead fraction and across-scene feature std, for the actor and critic q1;
- `act-std`: across-scene std of the deterministic action (0 means the policy is blind);
- critic AUC: within a scene, does Q1 rank random actions that hit above those that miss? A blind critic still
  scores 0.92 on the block and 0.67 on the banana (the success spot sits in a similar place in the crop), so a
  working encoder must beat those numbers, not 0.5;
- deterministic hit rate.

Reference (blind) values, `m4_stageB_oracle_s0`: actor and critic 100% dead; act-std 0.000; AUC block 0.92,
banana 0.67; deterministic hit block 0.88, banana 0.00.

## Switches (all off by default; the defaults are the paper's)

| Config key | What it does |
|---|---|
| `obs_scale` | network input `(obs - 127.5) / obs_scale` instead of `obs / 255`; with 32 a 6 cm block top is about +1 |
| `shared_encoder` | one encoder shared by actor and both critics, trained by the critic loss only; the actor reads detached features (as in SAC-AE, Yarats et al. 2019, and DrQ, Kostrikov et al. 2020). Deviation from Figure 7, which draws separate encoders |
| `activation` | `leaky` uses LeakyReLU(0.01) in the encoder so a unit can never die for good |
| `encoder_lr_mult` | encoder learning rate = `lr * encoder_lr_mult` |

## Round 1 (seed 0, Stage A then Stage B, each variant from scratch)

Tags: `sc` (obs_scale 32), `sh` (shared encoder), `shsc` (shared + scale), `lk` (leaky), `shsclk` (all three).

| Tag (seed 0) | Last-200 attempts (banana / block) | Eval first-try banana / block | Actor dead | Banana act-std | Banana critic AUC | Banana det hit |
|---|---|---|---|---|---|---|
| baseline | 8.52 (14.60 / 1.53) | 0.14 / 1.00 | 1.00 | 0.000 | 0.67 | 0.00 |
| `sc` | 2.32 (3.42 / 1.05) | 0.69 / 0.98 | 0.45 | 0.378 | 0.66 | 0.56 |
| `sh` | **1.28** (1.53 / 1.00) | 0.76 / 1.00 | 0.76 | 0.327 | 0.76 | 0.94 |
| `shsc` | 2.85 (4.16 / 1.34) | 0.74 / 1.00 | 0.39 | 0.384 | 0.81 | 0.62 |
| `lk` | 3.52 (5.66 / 1.06) | 0.71 / 1.00 | 0.00 | 0.278 | 0.80 | 0.56 |
| `shsclk` | 4.09 (6.73 / 1.05) | 0.74 / 1.00 | 0.00 | 0.429 | 0.74 | 0.44 |

Every variant keeps a live encoder and gives an image-dependent policy on seed 0; `sh` passes the gate on that seed.

## Round 2 (control and seeds)

- **Control** `ctl` (no switches, today's code, seed 0): 8.52 last-200 attempts, encoders 100% dead, identical to
  the M4 baseline. The round 1 gains come from the switches, not from code drift.
- **Seeds 1 and 2:** `sh` 10.26 and 7.83 (encoders 100% and 98% dead again); `sc` 1.43 and 24.41 (seed 1 works,
  seed 2 dies and collapses, 37 capped episodes). The fixes lower the chance of death but do not prevent it.
- **Where the damage starts:** after Stage A alone the encoders are already 60% to 90% dead and the critic's
  features barely vary between scenes (Stage A is one fixed image for 1000 episodes, so nothing keeps units
  alive). Stage B then starts from a mostly dead encoder and recovers only on some seeds.

## Round 3 (seeds 1 and 2, the failing ones)

- `shB`: shared encoder, Stage B from a fresh network (no Stage A), 500 warm-up steps. This is the paper's
  No_Pre_Train arm combined with the fix (named deviation).
- `lk`: leaky encoder, Stage A then B.
- `sclk`: input scaling and leaky encoder, Stage A then B.

| Run | Last-200 attempts (banana / block) | Eval first-try banana / block | Actor dead, feature std | Banana act-std | Banana det hit |
|---|---|---|---|---|---|
| `shB` s1 | 7.88 (13.54 / 1.38) | 0.00 / 1.00 | 1.00, 0.0000 | 0.000 | 0.00 |
| `shB` s2 | 7.23 (11.26 / 2.50) | 0.00 / 0.90 | 1.00, 0.0000 | 0.000 | 0.00 |
| `lk` s1 | 4.54 (6.64 / 2.12) | 0.00 / 0.93 | 0.00, 0.0000 | 0.000 | 0.00 |
| `lk` s2 | 6.72 (10.30 / 2.52) | 0.00 / 1.00 | 0.00, 0.0000 | 0.000 | 0.00 |
| `sclk` s1 | **1.66** (2.21 / 1.01) | 0.70 / 1.00 | 0.00, 0.0360 | 0.354 | 0.75 |
| `sclk` s2 | **1.65** (2.16 / 1.05) | 0.74 / 1.00 | 0.00, 0.0345 | 0.424 | 0.75 |

Reading:
- Skipping Stage A does not help: from a fresh network the shared encoder still dies completely. Stage A's damage
  is real but it is not the root cause.
- Leaky units alone cannot die, but they collapse anyway: every unit ends up on its negative side for every
  scene, so the features no longer vary (std 0.0000) and the policy is blind again. Leaky stops permanent death;
  it does not create a usable signal.
- Scaling plus leaky works on both seeds where the other fixes failed. Most likely reason: the scaled input makes
  the object's shape a large signal (a 6 cm block top is about +1 instead of +0.1 on a background of 0.5), so
  the encoder's features carry real scene differences, and leaky units that drift negative can still come back.
  Scaling alone works on 2 of 3 seeds (`sc`), leaky alone on 0 of 3 beyond seed 0, together on 2 of 2 so far.

## Round 4: `sclk` on all three seeds, and crops

**`sclk` (block and banana, Stage A then B): Stage B gate met on 3 of 3 seeds.**

| Seed | Last-200 attempts (banana / block) | Eval first-try banana / block | Encoder dead | Banana act-std | Banana det hit |
|---|---|---|---|---|---|
| 0 | 1.68 (2.21 / 1.06) | 0.86 / 0.93 | 0.00 | 0.373 | 0.69 |
| 1 | 1.66 (2.21 / 1.01) | 0.70 / 1.00 | 0.00 | 0.354 | 0.75 |
| 2 | 1.65 (2.16 / 1.05) | 0.74 / 1.00 | 0.00 | 0.424 | 0.75 |

Baseline for comparison: 8.52 / 9.4 / 12.5, blind encoders.

### Crops

New objects (`envs/scene.py`, added after the distractors so every earlier scene is unchanged, checked by
hashing 20 scenes before and after): `tomato` (oblate ellipsoid), `lemon` (prolate ellipsoid lying on its
side, so its orientation matters), `pear` (two lobes lying on its side, so the box centre is often off the fruit).

Run `crops` (`sclk` settings, Stage B from the `sclk` Stage A weights, 1500 episodes, targets block, banana,
apple, orange, pear; tomato, lemon and cup held out). Last-200 attempts 1.73 / 1.55 / 1.45 (seeds 0 / 1 / 2).

`eval/per_target.py`, 16 unseen scenes per object; hit rate of the single most likely action, with the
box-centre click (no image needed) and a random click for reference:

| Object | Random | Box centre | `crops` s0 / s1 / s2 | `sclk` s0 / s1 / s2 (block + banana only) |
|---|---|---|---|---|
| block | 0.16-0.20 | 0.81-1.00 | 1.00 / 1.00 / 1.00 | 0.94 / 0.94 / 1.00 |
| banana | 0.08-0.12 | 0.00 | 0.56 / 0.69 / 0.88 | 0.75 / 0.69 / 0.81 |
| apple | 0.12-0.14 | 0.56-0.62 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 (never trained) |
| orange | 0.12-0.13 | 0.56-0.62 | 1.00 / 1.00 / 1.00 | 0.94 / 1.00 / 1.00 (never trained) |
| pear | 0.07-0.11 | 0.44 | 0.94 / 1.00 / 1.00 | 0.44 / 0.38 / 0.44 (never trained) |
| tomato (held out) | 0.16 | 0.94-1.00 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| lemon (held out) | 0.14-0.16 | 0.75-0.81 | 1.00 / 1.00 / 1.00 | 1.00 / 0.88 / 0.88 |
| cup (held out) | 0.20-0.28 | 0.62-0.75 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |

Reading:
- The policies read the image: they beat the box-centre click by a wide margin on every object where that
  click is not already enough (apple and orange 56-62% -> 100%, pear 44% -> 94-100%, banana 0% -> 56-88%).
- A block-and-banana policy transfers to spheres, ellipsoids and the cup it never saw (the paper's held-out
  test), but not to the two-lobed pear (38-44%, no better than the box centre). Once the pear is a training
  target it is solved. Generalisation reaches shapes similar to what was trained, not arbitrary ones.
- The banana is the weakest object (56-88% first hit), but far above the 0% box centre and about 10% random.

## Round 5: banana refinement (crops setup, 3 seeds)

| Variant | Last-200 attempts | Banana det hit (s0 / s1 / s2) | Banana expected attempts | Other objects, det hit |
|---|---|---|---|---|
| `crops` | 1.73 / 1.55 / 1.45 | 0.56 / 0.69 / 0.88 | 3.2 / 2.4 / 2.0 | 0.94-1.00 |
| `cropsmix` (3-Gaussian policy) | 1.79 / 1.32 / 1.48 | 0.50 / 0.75 / 0.69 | 14.0 / 11.1 / 3.4 | 0.94-1.00 |
| `cropsg5` (gamma 0.5) | 1.67 / 1.90 / 2.07 | 0.69 / 0.75 / 0.62 | 7.5 / 4.2 / 2.4 | 1.00 |

Neither helps the banana. The mixture leaves some banana scenes stuck (high expected attempts); gamma 0.5
slightly helps the pear but makes the banana's training curve worse. All encoders stay healthy (0% dead).

Most likely reason the banana stays weakest: precision, not perception. Its success band is about 12 mm wide
(SPEC section 10), and a 22 cm banana squeezed into the 64-pixel crop is about 3.5 mm per crop pixel along its
length, so the band is 3 to 4 crop pixels wide and the policy's own sampling spread is comparable. Options if it
matters later: a larger crop resolution, or a smaller action spread at test time. Not pursued; the banana is not
an AgroBot crop.

## Conclusion

- Root cause: with the paper's `obs / 255` input the object is a weak signal on a constant background, and the
  RL gradients are too weak and noisy to keep ReLU encoder units alive; the networks drift into a constant,
  image-blind policy. Stage A's single fixed scene starts that damage but is not the cause on its own.
- Fix (`sclk`): network input `(obs - 127.5) / 32` and LeakyReLU(0.01) in the conv encoder. Everything else is the
  paper's (separate encoders per Figure 7, Table 1 hyperparameters, gamma 0.99, Stage A then B).
- Result: Stage B gate met on 3 of 3 seeds (1.68 / 1.66 / 1.65 last-200 attempts, baseline 8.5 / 9.4 / 12.5);
  encoders alive and image-dependent on every seed; the crops setup trains block, banana, apple, orange and
  pear together and also solves held-out tomato, lemon and cup.
- Deviation status: the input scaling fills a gap (the paper does not state how the depth crop is scaled for the
  network); the leaky activation is a deliberate deviation from Figure 7's ReLU. Both are recorded in SPEC.md.
- Configs: `train/configs/m4_stageA_sclk.yaml`, `m4_stageB_sclk.yaml`, `m4_stageB_crops.yaml`.
