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
