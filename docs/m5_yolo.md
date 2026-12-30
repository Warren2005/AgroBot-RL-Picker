# M5: YOLO in the loop

## What was built

- `envs/mujoco_grasp.py`: `render_rgb()` (the colour image from the fixed camera); the env passes it to any
  detector with `needs_rgb = True`. `random_layout(names, rng)` places any set of objects without overlap (used
  by the dataset generator).
- `envs/scene.py`: natural colours for the fruit classes (see below).
- `scripts/make_yolo_dataset.py`: 4,000 rendered scenes (15% validation), each with 2 to 4 of the 8 object
  classes plus 2 to 5 distractors, random poses, sizes and colours, random light strength and direction, and
  a 1 cm camera position jitter. Labels are the boxes of each object's visible pixels, the same box the
  oracle returns (checked by a test). About 1,500 labels per object class, 14,000 distractor labels.
- `scripts/train_yolo.py`: fine-tunes YOLO11n (2.6 M parameters) from COCO weights on MPS; Ultralytics
  checkpoints every epoch, so a stopped run resumes.
- `perception/yolo_detector.py`: `YoloDetector` behind the `Detector` interface. It returns the most confident
  box of the target class, or None (a failed attempt) when there is none above `yolo_conf`.
- Config: `detector: yolo`, `yolo_weights`, `yolo_conf`, `yolo_device`. Configs `m5_stageB_yolo.yaml`
  (block and banana) and `m5_stageB_yolo_crops.yaml`.
- `eval/detector_check.py`: the gate check (below).

## Colour: a project decision

Before M5 every object, fruit included, got a fully random colour every 100 episodes. That is fine for the
policy, which only sees depth, but it makes the detector's job impossible for spheres: an apple, an orange, a
tomato and the two distractor balls have overlapping sizes, so with random colours nothing tells them apart. The
paper's real objects had their natural colours, and fruit colour is real information for the AgroBot.

So the fruit classes now get natural colours with variation (hue ranges in `envs/scene.py`: banana and lemon
yellow, orange orange, tomato red, apple red to yellow-green, pear green-yellow; saturation and brightness
vary). Block, cup and distractors keep fully random colours. The colour is computed from the same three random
numbers as before, so no other random draw changes; the depth observations of every earlier scene are
byte-identical (checked by hashing 20 scenes).

## Gate (PLAN.md)

mAP@0.5 above 0.9 per class on rendered validation images, and box-centre grasp success with YOLO boxes within
5 points of the oracle. Then Stage B with YOLO in the loop: the "full system" policy.

### First model (`m5_yolo11n_s0`, 20 epochs from COCO)

Validation mAP@0.5 0.985 overall; per class block, banana, tomato, lemon, pear 0.995, cup 0.990, apple 0.957,
orange 0.945, distractor 0.994. All above 0.9.

`eval/detector_check.py` on RL-style scenes (one target plus distractors, scenes the detector never saw). The
first version of the check drew one size and colour per object for all its scenes (appearance changes only
every 100 episodes), so it tested a single appearance per object; it now draws a new appearance every scene.
With that, 100 scenes per object:

| Object | Found | IoU with oracle | Centre grasp, oracle / YOLO | Gap (points) |
|---|---|---|---|---|
| block | 1.00 | 0.975 | 0.94 / 0.92 | +2.0 |
| banana | 1.00 | 0.985 | 0.00 / 0.00 | 0.0 |
| apple | **0.72** | 0.969 | 0.55 / 0.35 | **+20.0** |
| orange | 0.99 | 0.960 | 0.52 / 0.49 | +3.0 |
| cup | 0.94 | 0.971 | 0.77 / 0.72 | +5.0 |
| tomato | 1.00 | 0.976 | 0.90 / 0.90 | 0.0 |
| lemon | 1.00 | 0.979 | 0.80 / 0.79 | +1.0 |
| pear | 1.00 | 0.979 | 0.25 / 0.25 | 0.0 |

The apple failure was the colour model: 26 of 29 missed apples were labelled "orange", and all had hues in the
orange's range (0.06-0.09). My apple range ran from red through orange to yellow-green, so an orange-hued apple
of orange size was indistinguishable from an orange, for any detector. Fix: apples are red (hue about 0.96 to
0.03) or green (about 0.21 to 0.29), never orange; a test checks the apple and orange hues never overlap. The
dataset was regenerated (same random draws, so the RL depth scenes are still byte-identical) and the model was
fine-tuned for 10 more epochs from the first model's weights (`m5_yolo11n_v2`).

The cup is the one inherently ambiguous object: a small, randomly coloured cup looks like the distractor
cylinder `d_cyl0` at a large scale. It is a held-out object, not an RL target.

### Final model (`m5_yolo11n_v2`): detector gate met

Validation mAP@0.5 0.994 overall, 0.990 to 0.995 for every class (apple 0.957 -> 0.992, orange 0.945 -> 0.993).
RL-style scenes, a new appearance each scene, 100 per object:

| Object | Found | IoU with oracle | Centre grasp, oracle / YOLO | Gap (points) |
|---|---|---|---|---|
| block | 1.00 | 0.976 | 0.94 / 0.94 | 0.0 |
| banana | 1.00 | 0.985 | 0.00 / 0.00 | 0.0 |
| apple | 0.97 | 0.982 | 0.55 / 0.53 | +2.0 |
| orange | 1.00 | 0.980 | 0.52 / 0.51 | +1.0 |
| cup | 0.98 | 0.972 | 0.77 / 0.75 | +2.0 |
| tomato | 1.00 | 0.976 | 0.90 / 0.91 | -1.0 |
| lemon | 1.00 | 0.980 | 0.80 / 0.79 | +1.0 |
| pear | 1.00 | 0.980 | 0.25 / 0.25 | 0.0 |

The box-centre grasp never works on the banana, so for the banana the box IoU (0.985) is the evidence, and the
full-system run below is the real test.

## Full system: Stage B with YOLO in the loop

Configs `m5_stageB_yolo.yaml` (block and banana) and `m5_stageB_yolo_crops.yaml`, encoder fix (`sclk`),
started from the `sclk` Stage A weights (oracle-trained; Stage A is one fixed scene). YOLO runs on CPU,
the SAC update on MPS. Evaluations use the run's own detector.

| | Last-200 attempts (s0 / s1 / s2) | Eval first-try banana | Eval first-try block |
|---|---|---|---|
| oracle (`m4_stageB_oracle_sclk`) | 1.68 / 1.66 / 1.65 | 86 / 70 / 74% | 93 / 100 / 100% |
| **YOLO (`m5_stageB_yolo`)** | **1.52 / 1.53 / 2.94** | 76 / 79 / 66% | 100 / 98 / 100% |
| oracle crops (`m4_stageB_oracle_crops`) | 1.73 / 1.55 / 1.45 | | |
| **YOLO crops (`m5_stageB_yolo_crops`)** | **1.51 / 2.48 / 1.76** | | |

Stage B gate (under 2 on at least 2 of 3 seeds) met with YOLO in both setups. Encoders healthy on every run
(0% dead).

Most-likely-action hit rate on unseen scenes, judged with YOLO boxes (`eval/per_target.py`):

| Run | block | banana | apple | orange | pear | tomato | lemon | cup |
|---|---|---|---|---|---|---|---|---|
| YOLO, block + banana (s0 / s1 / s2) | 1.00 / 1.00 / 1.00 | 0.81 / 0.75 / 0.75 | 0.94 / 0.81 / 1.00 | 0.88 / 0.69 / 1.00 | 0.38 / 0.50 / 0.31 | 1.00 | 0.81 / 0.94 / 1.00 | 1.00 |
| YOLO crops (s0 / s1 / s2) | 1.00 | 0.75 / 0.62 / 0.81 | 1.00 | 1.00 | 1.00 / 0.94 / 0.94 | 1.00 | 1.00 | 1.00 / 0.81 / 1.00 |

Same picture as with the oracle: block and fruit near 100%, banana weakest, the pear needs to be trained on.

### Known limitation: a missed detection costs the whole episode

The extra attempts in YOLO crops seed 1 (apple 6.0 in the last 200) come from 10 capped apple episodes,
clustered in appearance blocks (episodes 1216 to 1368; in seed 0, episodes 1 to 95). Reproducing them: in
every case YOLO returns no apple box at all, and every such apple is small (scale 0.81 to 0.84, radius about
3.3 cm). A small red or green apple is the size of the larger distractor balls, which can have any colour, so
the detector calls it a distractor: the same scene-design ambiguity as the cup. In fast mode a miss leaves the
scene unchanged, so the detector misses again on every retry and the episode runs to the 100-attempt cap.
A real robot would get a fresh image (and a slightly different scene) after each attempt.

Possible fixes, not done: make the distractor balls clearly unlike fruit (this changes the RL scenes, so it is
a named experiment), or let the env retry detection with slightly perturbed lighting or camera after a miss.
