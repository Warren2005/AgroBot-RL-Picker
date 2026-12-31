# M6: ablations (paper Table 2)

## What was run

Three configurations, 1000 Stage B episodes each, seeds 0, 1 and 2, block and banana targets among 3 to 5
distractors, appearances resampled every 100 episodes, encoder fix `sclk` throughout (the paper-faithful encoder
fails Stage B even with pre-training, `docs/encoder_fix.md`).

| Paper name | Run | Detector | Stage B starts from |
|---|---|---|---|
| Pre_Train | `m5_stageB_yolo` (the M5 full-system runs) | YOLO | Stage A weights (`m4_stageA_oracle_sclk`) |
| No_Pre_Train | `m6_no_pretrain` | YOLO | random weights |
| Without_YOLO | `m6_without_yolo` | none: whole image (`perception/full_image.py`) | random weights |

Pre_Train and No_Pre_Train differ only in the starting weights; No_Pre_Train and Without_YOLO only in the
detector. Without_YOLO: the box is the whole 640x480 image, so the state is the whole depth image resized to
64x64 and the action maps to the whole image through the same formula (u = u_c + 1 + (a1 x/2 - 0.99)). Success
still means grasping the episode's target, so the policy must find it among the distractors from depth alone.
The paper does not say whether its Without_YOLO run was pre-trained; Stage A weights were learned on box crops
and do not fit a whole-image input, so it starts from random weights (recorded in `SPEC.md`).

Table 2 counts the 1000 Stage B episodes only, as the paper does. `eval/table2.py` builds the table and the curves
(`runs/m6/table2.md`, `table2.json`, `table2_curves.png`).

## Result

| Run | Attempts (s0 / s1 / s2) | Mean | Ratio to Pre_Train (paper) | Time s, mean | Ratio (paper) | Last-200 mean attempts |
|---|---|---|---|---|---|---|
| Pre_Train | 2,460 / 2,268 / 2,695 | 2,474 | 1.0 | 569 | 1.0 | 1.52 / 1.53 / 2.94 |
| No_Pre_Train | 3,856 / 3,290 / 3,387 | 3,511 | **1.4 (2.7)** | 600 | 1.1 (2.3) | 3.73 / 3.07 / 2.82 |
| Without_YOLO | 73,942 / 78,320 / 75,899 | 76,054 | **30.7 (28.8)** | 5,797 | 10.2 (15.9) | 64.2 / 71.9 / 76.6 |
| Pre_Train incl. Stage A | 3,945 / 3,729 / 4,171 | 3,948 | 1.6 | 765 | 1.3 | |

Paper, for reference: Pre_Train 1,323 attempts / 6,443 s, No_Pre_Train 3,635 / 15,076 s, Without_YOLO 38,066 /
102,580 s.

**Gate met: the paper's ordering, Pre_Train < No_Pre_Train << Without_YOLO, holds on every seed**, in attempts and
in time.

- **Without_YOLO** matches the paper closely: 30.7x the attempts (paper 28.8x). It never converges (paper: "not
  expected to"); it improves slightly, from about 86 attempts per episode for a random policy to 61-75 in the last
  100 episodes, and its greedy policy almost never succeeds first try (0 to 2%). A whole-image pixel is about
  10 x 7.5 image pixels, coarser than the block's success region is wide.
- **No_Pre_Train** needs 1.4x the attempts of Pre_Train, about half the paper's 2.7x, inside the roadmap's
  "within a factor of 2" but only just. It also ends worse: last-200 attempts 2.8 to 3.7 (Stage B gate missed on
  all seeds) against 1.5 to 2.9, and greedy banana first-try success 52-67% against 66-79% (block 100% in both).
- **Counting Stage A**, Pre_Train costs about 3,950 attempts in total, slightly more than No_Pre_Train. The paper's
  Table 2 also leaves Stage A out; the comparison above follows the paper. Pre-training buys a better final policy
  here more than it saves attempts.
- **Time** ratios are smaller than the attempt ratios and are the weakest numbers: YOLO inference on CPU (about
  0.1 s) is paid per attempt by both YOLO runs but not by Without_YOLO, and the Pre_Train runs were made at a
  different time (M5) under a different machine load. Attempts are the reliable measure.

![Table 2 curves](../runs/m6/table2_curves.png) (git-ignored; regenerate with `eval/table2.py`)

### Why the pre-training gap is smaller than the paper's (likely reason, not proven)

In the paper's Figure 14b, the run without transfer learning needs many more attempts over the first 200
episodes. Here both runs fall at the same rate for the first 100 episodes; the gap opens later, as bursts of
high-attempt episodes in No_Pre_Train (episodes 125-200, 350-450, 900-950), which are banana scenes: over the
3 seeds, 96 of its 97 episodes of 20 or more attempts are banana episodes (Pre_Train: 34 of 36), and the block
costs both runs about the same (1,593 vs 1,791 attempts in total) while the banana costs 8,940 vs 5,632. So the box
crop already makes the block easy from scratch (the box-centre click alone succeeds 81-100% of the time on the
block), and Stage A, one fixed block scene, teaches mainly what Stage B learns quickly anyway. What Stage A does
seem to give is a steadier start that leads to a better banana policy. The paper's V-REP scenes, objects and
suction rule are unknown, so how much harder their from-scratch problem was cannot be checked.

## Own ablation: learned policy vs the box-centre baseline

From `eval/per_target.py` on the Pre_Train runs (16 unseen scenes per object, YOLO boxes): chance that one click
succeeds, seeds 0 / 1 / 2.

| Object | In training | Random click in box | Box centre | Policy (most likely action) |
|---|---|---|---|---|
| block | yes | 0.15 / 0.20 / 0.17 | 0.81 / 1.00 / 0.88 | 1.00 / 1.00 / 1.00 |
| banana | yes | 0.08 / 0.11 / 0.11 | 0.00 / 0.00 / 0.00 | 0.81 / 0.75 / 0.75 |
| apple | no | 0.14 / 0.12 / 0.13 | 0.62 / 0.56 / 0.62 | 0.94 / 0.81 / 1.00 |
| orange | no | 0.12 / 0.12 / 0.13 | 0.56 / 0.56 / 0.56 | 0.88 / 0.69 / 1.00 |
| tomato | no | 0.17 / 0.16 / 0.16 | 0.94 / 1.00 / 0.94 | 1.00 / 1.00 / 1.00 |
| lemon | no | 0.15 / 0.14 / 0.16 | 0.75 / 0.75 / 0.81 | 0.81 / 0.94 / 1.00 |
| pear | no | 0.10 / 0.09 / 0.07 | 0.44 / 0.44 / 0.44 | 0.38 / 0.50 / 0.31 |
| cup | no | 0.29 / 0.23 / 0.21 | 0.75 / 0.75 / 0.62 | 1.00 / 1.00 / 1.00 |

The learned policy beats the box centre on every object except the pear (two lobes; its best point is off the
box centre and unlike anything trained), and on the banana it is the only one that works at all. 16 scenes per
object is a small sample (one scene is 6 points).

## Not yet run

The other own ablations planned in PLAN.md M6: gamma 0.99 vs smaller values (the named gamma experiment,
`docs/discount_factor.md`), fixed vs auto-tuned alpha, and depth vs RGB-D input.
