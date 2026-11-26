# Stage B and the banana: named experiments

Context: in the paper-faithful Stage B run (`m4_stageB_oracle_s{0,1,2}`, gamma 0.99, fixed alpha 0.01, no
warm-up, oracle detector) the block is learned and the banana is not. On unseen banana scenes the trained
policy's per-attempt success is 21.8%, 12.5% and 13.0% (seeds 0, 1, 2) against 7.8%, 12.0% and 11.9% for a
random click, and its single most likely action succeeds 5%, 0% and 0% of the time. Failures concentrate in
a few scenes where the policy is stuck near 0% and each such episode runs to the 100-attempt cap. See
SPEC.md, "M4 findings". The goal of this project is a policy that generalises to fruit picking, not an exact
copy of the paper, so these are the changes we try, each as a separate named experiment.

All experiments start from the same Stage A weights as the baseline, use the same seeds (0, 1, 2) and the
same evaluation (`eval/policy_vs_random.py` plus the held-out rollouts in `summary.json`), and change one thing.

## E1. Exploration after Stage A (run first)

Hypothesis: by the end of Stage A the policy is tightly focused on one spot. Stage B starts from those
weights with no warm-up and a fixed alpha of 0.01, so nothing pushes it to widen and the replay buffer only
fills with attempts near that one spot.

| Run tag | Change from baseline |
|---|---|
| `warm` | 500 random-action warm-up steps at the start of Stage B (buffer gets uniform coverage first) |
| `warmauto` | the same warm-up, plus automatic alpha (target entropy -2) |

Reading the result: if exploration is the issue, seeds 1 and 2 should move clearly above random and seed 0
should lose its stuck scenes (scenes with success probability under 2%).

## Option 1. Give the policy a memory of its misses within an episode

Problem: after a miss, nothing in the scene changes, so the policy sees the same image and draws again
from the same distribution. Learning does change the weights after each attempt, but one miss is one
sample in thousands, so the shift is tiny. The policy cannot do what a person does at once: "that spot
failed, try somewhere else".

Change (tag `mem`): add a second 64x64 input channel, the "tried here" map. Each failed attempt in the
episode draws a disc (radius 4 crop pixels, about the cup size) at the place it tried, converted to crop
coordinates with the same crop transform as the depth image. The map is zero on the first attempt and
accumulates within the episode. The network's first convolution takes 2 channels; the extra channel's
weights start at zero when loading Stage A weights, so the policy starts out identical to Stage A.

Why it matters for fruit picking: a real arm knows where it just tried, and a failed pick is information.
Deviation from the paper (the paper's state is the depth crop alone).

## Option 2. Re-weight what the critic and actor learn from

Problem: stuck scenes fill the replay buffer with near-identical misses (on seed 2, episodes 600 to 800,
capped episodes used 77% of all banana attempts), and rare successes are a small part of every batch.

Change (tag `rw`): sample the batch with unequal probabilities instead of uniformly.
`weight = success_boost^(reward > 0) / attempt^decay`, where `attempt` is the attempt number inside its
episode (stuck scenes produce high attempt numbers). Defaults for the experiment: boost 5, decay 0.5.
Fields `replay_success_boost` and `replay_attempt_decay` in the config; 5 and 0.5 are a first guess,
not tuned.

Caveat: unequal sampling changes the data distribution the critic sees, so its values are biased toward
successes and early attempts. Judge the experiment by the policy's behaviour, not by Q values.

## Order and decision rule

1. E1 (`warm`, `warmauto`), 3 seeds each.
2. Option 1 (`mem`), then Option 2 (`rw`), 3 seeds each.
3. If one variant clearly helps, try it combined with the others. Name combinations by joining tags (`memrw`).
4. Compare on: expected attempts per episode and per-scene success probability on unseen banana scenes,
   and block performance (it must not regress).

Related, not run here: a more forgiving banana (thicker tube or smaller cup), a policy that can have more than
one mode, and reward shaped by distance to the banana's centre line. See `docs/discount_factor.md` for the
other open experiment (gamma).

## Results (3 seeds each, oracle detector, 1000 episodes, same Stage A start)

Last-200-episode mean attempts per episode; held-out eval per target in brackets (banana / block mean attempts, 100 eval episodes).

| Tag | Change | Seed 0 | Seed 1 | Seed 2 | Banana eval | Block eval |
|---|---|---|---|---|---|---|
| baseline | paper-faithful | 8.5 | 9.4 | 12.5 | not recorded | not recorded |
| `warm` | 500 random warm-up steps | 5.2 | 6.9 | 6.4 | 7.3 / 8.6 / 10.9 | 1.9-2.4 |
| `warmauto` | warm-up + auto-alpha (target -2) | 21.6 | 24.1 | 30.9 | 39-69 | 1.1-4.3 |
| `mem` | tried-here input channel | 4.6 | 6.6 | 7.7 | 10.2 / 7.6 / 9.7 | 1.1-2.0 |
| `rw` | success_boost 5, attempt_decay 0.5 | 39.2 | 54.0 | 43.3 | 68 / 100 / 76 | 1.0 |

Findings:
- `warm` removes stuck scenes (0 capped episodes) but the banana stays near random (p(hit) 9.9/12.7/14.5% vs 7.2/10.6/10.4% random; deterministic action 0%).
- `warmauto` is worse than the baseline and regressed the block on two seeds. TensorBoard: alpha dropped from 0.01 to about 0.001-0.004, policy entropy fell to -2.3 to -3.8 (target -2), mean Q drifted negative. A higher entropy target is a separate, untested experiment.
- `mem` helps modestly on every seed and keeps the block. The banana is still 8-10 attempts and 0-10% first try.
- `rw` collapses the banana. Hypothesis (untested): boosting successes 5x and down-weighting late attempts makes batches mostly block wins.
- No variant meets the Stage B gate (under 2 mean attempts, last 200, on at least 2 of 3 seeds). Best: `mem` seed 0 at 4.6.
- Conclusion so far: training-side tweaks do not fix the banana. The remaining candidates are the thin curved success band and the single-bell-curve policy.

## Next explorations (planned, in this order; none run yet)

1. **X1 `thick`**: gentler banana (thicker tube or smaller cup radius; SPEC section 10 fallback). Isolates whether band width is the limit. Same seeds, baseline settings.
2. **X2 `memwarm`**: `mem` combined with `warm` (each helped on its own).
3. **X3 `shape`**: reward shaped by distance to the banana's centre line, to give near-misses a gradient. A deviation from the paper's reward.
4. **X4 `entropy`**: auto-alpha with a higher entropy target (the `warmauto` failure was this one setting).
5. **X5 multi-modal policy** (for example a mixture or discretised action heads), only if X1 and X3 point at the single-bell-curve problem.
6. **M6 named gamma experiment** (gamma in {0, 0.5, 0.9, 0.99}); see `docs/discount_factor.md`.

Open decision: Stage B's gate. Recommendation: keep the original gate recorded as "not met" and add a per-target yardstick (block under 2 attempts; banana clearly better than random on unseen scenes).
