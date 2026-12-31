# Runs

All runs: oracle detector, MuJoCo fast mode, device mps, seeds 0/1/2, outputs in `runs/<name>_s<seed>/` (git-ignored).

| Run name | Config | Result (last-200 mean attempts, seeds 0/1/2) |
|---|---|---|
| `m4_stageA_oracle` | `train/configs/m4_stageA.yaml` | 1.0/1.0/1.0; converges at episode 224/203/200; held-out first try 100% |
| `m4_stageB_oracle` | `m4_stageB.yaml`, Stage A init | 8.5/9.4/12.5 (block 1.5-1.65, banana 14.6-21.7) |
| `m4_stageB_oracle_warm` | `--set warmup_steps=500` | 5.2/6.9/6.4 |
| `m4_stageB_oracle_warmauto` | `warmup_steps=500`, `auto_alpha=true` | 21.6/24.1/30.9 |
| `m4_stageB_oracle_mem` | `memory=true` | 4.6/6.6/7.7 |
| `m4_stageB_oracle_rw` | `replay_success_boost=5`, `replay_attempt_decay=0.5` | 39.2/54.0/43.3 |

Stage B gate (under 2 mean attempts, last 200, at least 2 of 3 seeds): not met by any variant. See `docs/stage_b_banana_options.md`.
| `m4_stageB_oracle_thick` | `banana_tube=0.027` (random click hits 14%) | 3.6/3.2/9.1 |
| `m4_stageB_oracle_thicker` | `banana_tube=0.036` (random click hits 17%) | 2.6/2.8/4.2 |
| `m4_stageB_oracle_memwarm` | `memory=true`, `warmup_steps=500` (thin banana) | 14.6/5.8/8.2 |
| `m4_stageB_oracle_shape` | `shape_coef=0.5`, `shape_range=0.05` (thin banana) | 8.2/6.2/46.3 |
| `m4_stageB_oracle_ent0` | `warmup_steps=500`, `auto_alpha=true`, `target_entropy=0.0` | 5.9/8.0/9.3 |
| `m4_stageB_oracle_ent1` | same, `target_entropy=1.0` | 5.6/5.0/6.3 |
| `m4_stageB_oracle_mix` | `policy_modes=3` (mixture of 3 Gaussians) | 2.7/3.0/4.5 |
| `m4_stageB_oracle_mixmemwarm` | `policy_modes=3`, `memory=true`, `warmup_steps=500` | 6.8/4.3/5.7 |
| `diag_fromA_{20,60,150}`, `diag_fresh_150` | Stage B from Stage A for 20/60/150 episodes; and from a fresh network for 150 (encoder-death diagnosis, seed 0) | not a performance run |
| `m4_stageB_oracle_ctl` | baseline rerun on current code (control) | 8.52 (seed 0); identical to the M4 baseline |
| `m4_stage{A,B}_oracle_{sc,sh,shsc,lk,shsclk}` | encoder-fix round 1 (seed 0): `obs_scale=32`, `shared_encoder`, both, `activation=leaky`, all three | 2.32 / 1.28 / 2.85 / 3.52 / 4.09 |
| `m4_stage{A,B}_oracle_{sh,sc}` s1, s2 | round 2 | sh 10.26 / 7.83 (encoders died); sc 1.43 / 24.41 |
| `m4_stageB_oracle_shB` s1, s2 | shared encoder, Stage B from a fresh network (no Stage A), warm-up 500 | 7.88 / 7.23 (encoders died) |
| `m4_stage{A,B}_oracle_lk` s1, s2 | leaky encoder | 4.54 / 6.72 (features collapsed) |
| `m4_stage{A,B}_oracle_sclk` | `m4_stageA_sclk.yaml`, `m4_stageB_sclk.yaml` (obs_scale 32 + leaky) | **1.68/1.66/1.65 (Stage B gate met)** |
| `m4_stageB_oracle_crops` | `m4_stageB_crops.yaml` (sclk, 5 targets, 1500 episodes), from `sclk` Stage A | 1.73/1.55/1.45 |
| `m4_stageB_oracle_cropsmix` | crops + `policy_modes=3` | 1.79/1.32/1.48 |
| `m4_stageB_oracle_cropsg5` | crops + `gamma=0.5` | 1.67/1.90/2.07 |

Encoder-fix evaluation per run: `health.json` (`eval/encoder_health.py`) and `per_target.json` (`eval/per_target.py`) in each run directory.

| `runs/yolo/m5_yolo11n_s0` | `scripts/train_yolo.py` (YOLO11n from COCO, 20 epochs, `data/yolo_sim` 4,000 images) | val mAP@0.5 0.985; apple found only 72% in RL scenes (colour model fault) |
| `runs/yolo/m5_yolo11n_v2` | 10 more epochs from `m5_yolo11n_s0` after the apple colour fix | val mAP@0.5 0.990-0.995 per class; detector gate met (`detector_check.json`) |
| `m5_stageB_yolo` | `m5_stageB_yolo.yaml`, from `sclk` Stage A | 1.52/1.53/2.94 (Stage B gate met, 2 of 3) |
| `m5_stageB_yolo_crops` | `m5_stageB_yolo_crops.yaml`, from `sclk` Stage A | 1.51/2.48/1.76 |
| `m6_no_pretrain` | `m6_no_pretrain.yaml`, `--no-pretrain` (Stage B from random weights, YOLO, sclk) | 3.73/3.07/2.82; total attempts 3,856/3,290/3,387 (Pre_Train = `m5_stageB_yolo`: 2,460/2,268/2,695) |
| `m6_without_yolo` | `m6_without_yolo.yaml` (whole image as the box, random weights, sclk) | 64.2/71.9/76.6; total attempts 73,942/78,320/75,899; never converges |

M6 Table 2: `eval/table2.py` -> `runs/m6/table2.md`; `docs/m6_ablations.md`.
