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

## X1 result (`thick`, `thicker`; branch `exp/x1-thick-banana`)

Same Stage A start and seeds. Tube radius 0.027 (`thick`) and 0.036 (`thicker`) against the design value 0.018. Random-click hit rate on banana scenes: 8%, 14%, 17%.

| Tag | Last-200 attempts (s0/s1/s2) | Banana eval attempts | Block eval attempts | Banana p(hit), policy vs random | Capped episodes |
|---|---|---|---|---|---|
| baseline (0.018) | 8.5 / 9.4 / 12.5 | not recorded | not recorded | 22/12/13% vs 8/12/12% | 5/5/9 |
| `thick` | 3.6 / 3.2 / 9.1 | 4.9 / 5.1 / 15.0 | 1.3-2.1 | 20/22/26% vs 14/15/16% | none stuck on s0/s1, 2 of 24 scenes on s2 |
| `thicker` | 2.6 / 2.8 / 4.2 | 3.6 / 3.1 / 7.4 | 1.3-2.1 | 30/31/25% vs 17/18/18% | none stuck |

Findings: widening the band helps clearly and monotonically; no stuck scenes at 0.036; the block is unaffected. The policy beats a random click by about 1.5-1.8x on `thicker`, but the deterministic (single most likely) action still hits the banana 0-4% of the time, so first-try banana success stays near zero and the policy relies on its randomness plus retries. The gate (under 2 mean attempts, last 200) is still not met; `thicker` seed 1 reached a trailing-50 mean of 2.0 at episode 665. Reading: the thin band is a real limit, but widening it does not by itself make the policy aim, which points to the single-bell-curve policy and the missing near-miss gradient.

Caveat on X1: this is a diagnostic, not a design change. The banana's tube radius is fixed by what a real banana is (about 18 mm in the design value), so widening it to 27-36 mm shows where the limit is but is not a fix we can ship into a real system. A real fix has to make the policy aim at the thin band (X3 and later), or change the hardware (a smaller or better-sealing cup), which is a physical choice and not a simulation setting. X1 results are not part of the replication and are not committed.

## X2 and X3 definitions (run next)

- **X2 `memwarm`**: `memory=true` plus `warmup_steps=500` on the original thin banana, since each helped alone.
- **X3 `shape`**: a failed banana attempt gets an extra reward `shape_coef * max(0, 1 - d / shape_range)`, where `d` is the distance in the table plane from the grasp point to the banana's centre line. `shape_coef=0.5`, `shape_range=0.05 m`. A near miss then scores up to about +0.4, still below a later-attempt success (+1.0) and the first-try success (+1.5); a miss farther than 5 cm keeps the paper's -0.1. Only the banana is shaped (the block has no centre line). The shaping uses simulator-only information (the banana's true pose), so it is a training aid; a real system would need a proxy such as distance to a detected stem or centre-line estimate. Deviation from the paper's reward.

## X2 and X3 results (thin 18 mm banana, 3 seeds, uncommitted)

| Tag | Last-200 attempts (s0/s1/s2) | Capped episodes in last 200 | Banana eval attempts | Banana p(hit) policy vs random (per-scene mean) | Deterministic banana hit |
|---|---|---|---|---|---|
| `memwarm` | 14.6 / 5.8 / 8.2 | 16 / 3 / 1 | 9.9 / 12.9 / 10.0 | 8.6/53.7/13.0% vs 7.2/10.6/10.4% | 0 / 54 / 0% |
| `shape` | 8.2 / 6.2 / 46.3 | 0 / 0 / 84 | 13.9 / 9.7 / 92.7 | 6.8/11.6/0.5% vs 7.2/10.6/10.4% | 0 / 0 / 0% |

- `memwarm` is not better than `mem` or `warm` alone (4.6/6.6/7.7 and 5.2/6.9/6.4), and seed 0 got worse. Seed 1 is the notable case: the policy's most likely action hit the banana 54% of the time on unseen scenes, the first aimed banana policy in any run. But 10 of 24 scenes were stuck below 2%, so it aims well in some scenes and not at all in others (a hypothesis: it learned a good aim for some banana orientations only; not investigated). One seed in three, so not a result yet.
- `shape` does not help. Seeds 0 and 1 stayed near random and seed 2 collapsed (84 of 200 episodes capped, 23 of 24 scenes stuck). The near-miss reward did not create a usable gradient, and on one seed it hurt; a reason is not established. Block unaffected (1.1-1.8 attempts).
- Neither meets the gate. Together with X1: widening the band helps, but exploration, memory, re-weighting and a near-miss reward each fail to teach aiming at the real thickness.

## X4 and X5 results (thin 18 mm banana, 3 seeds, uncommitted)

| Tag | Last-200 attempts (s0/s1/s2) | Capped (last 200) | Banana eval attempts | Block eval attempts | Banana p(hit) policy vs random | Banana deterministic hit |
|---|---|---|---|---|---|---|
| `ent0` (auto-alpha target 0.0 + warm-up) | 5.9 / 8.0 / 9.3 | 0 / 2 / 5 | 7.9 / 12.4 / 12.5 | 1.5-1.6 | 9.9/9.3/12.4% vs 7.2/10.6/10.4% | 0% |
| `ent1` (target 1.0 + warm-up) | 5.6 / 5.0 / 6.3 | 0 / 0 / 0 | 6.7 / 8.1 / 10.5 | 2.1-2.7 | 9.5/14.9/14.4% vs the same | 0% |
| `mix` (3-Gaussian policy) | 2.7 / 3.0 / 4.5 | 0 / 0 / 0 | 3.5 / 2.8 / 8.7 | 3.1 / 11.0 / 1.4 | 30.8/45.1/36.4% vs 7.2/10.6/10.4% | 42 / 54 / 58% |

- **X4 (more randomness) does not fix aiming.** With the entropy target raised to 0 or 1 the auto-alpha runs no longer collapse (unlike `warmauto` at -2). `ent1` removes stuck scenes on every seed and is about as good as `warm`, but banana p(hit) stays within a few points of a random click and the single most likely action never hits. Randomness is not the missing ingredient.
- **X5 (mixture policy) is the first change that teaches aiming.** On every seed the banana p(hit) is 3-4x a random click, the most likely action hits 42-58% of the time, 15-16 of 24 unseen banana scenes are "good" (over 30%), and no scene is stuck. Last-200 attempts (2.7 / 3.0 / 4.5) are the best of any thin-banana run; the gate (under 2) is still not met.
- **Cost: the block got worse.** Block eval attempts 3.1 / 11.0 / 1.4 (baseline 1.5-1.65). Block p(hit) on seed 0 is 20.7% (deterministic 33%). With three components, the policy has to pick the right component for the right object; the block seems to suffer when the mixture weights favour the banana-shaped solution. Not diagnosed. Seed 0 and seed 1 block failures are different (seed 1 has a good stochastic block policy, 57.6%, but eval needed 11 attempts on average, so some block scenes are stuck).
- Reading: one Gaussian could not cover the banana's curved success set; a mixture can. This supports the single-bell-curve explanation.

## Diagnosis: the networks stop looking at the image (found while diagnosing the block regression)

`eval/mixture_diagnosis.py` showed the mixture weights are identical for every scene (block and banana alike). Checking why showed something larger: **the actor's output does not depend on the image at all in any finished Stage B run**, including the paper-faithful baseline, `warm`, `thicker` and `mix`. The convolutional encoder output is exactly zero for every scene (every ReLU unit dead), so the policy is a constant action distribution set by its biases. The critic encoders are dead as well (`q1`: 100% dead units on the baseline).

When it happens (seed 0, 40 unseen scenes; "dead" = fraction of encoder units that are zero for all scenes):

| Network state | Actor encoder (mean abs output, dead) | Critic q1 encoder |
|---|---|---|
| fresh random init | 0.021, 50% | 0.018, 64% |
| after Stage A | 0.032, 78% | 0.010, 66% |
| Stage B from A, 20 episodes | 0.012, 81% | 0.008, 70% |
| Stage B from A, 60 episodes | 0.003, 98% | 0.006, 73% |
| Stage B from A, 150 episodes | 0.000, 100% | 0.002, 78% |
| Stage B fresh network, 150 episodes | 0.008, 80% | 0.000, 100% |
| baseline Stage B, 1000 episodes | 0.000, 100% | 0.000, 100% |

Implications:
- The image signal is weak from the start (the depth crop is median-subtracted, so most pixels sit near 128 and object contrast is a few tens of grey levels; a fresh encoder's output varies across scenes by about 0.001).
- Stage A's single fixed scene teaches nothing about the image, and Stage B then drives the encoders to zero. It also happens from a fresh network, so Stage A is not the only cause.
- Every "the block is learned" result is therefore a constant action that happens to work on the block (the crop is centred on the box, and the box-centre grasp works about 90% of the time on the block). The banana result with the mixture is a constant set of three aim spots in box coordinates. Neither policy reads the scene, so none of these policies can generalise to a different object shape or orientation, which is the project's purpose.
- It is not established why the encoders die (candidates: the weak, low-contrast input with learning rate 1e-3; ReLU; the critic's early large errors; a bug in the pipeline). The comparison tables above stay valid as measurements, but their explanations should be read with this in mind: for example "the policy is a single bell curve" was tested against a policy that was blind to the image.

## X6 `mixmemwarm` (mixture + memory + warm-up), results

Last-200 attempts 6.8 / 4.3 / 5.7 (capped 5 / 3 / 0), banana eval attempts 7.7 / 7.0 / 15.2, block eval 1.8 / 1.7 / 1.0. Block first-try success is 79%, 100%, 100%. The banana is worse than plain `mix` (2.7 / 3.0 / 4.5, banana eval 3.5 / 2.8 / 8.7): first-attempt banana hit rate 24 / 37 / 17% against 31 / 45 / 36%, with 9 to 16 of 24 scenes stuck. The block improved on two of three seeds. Net: not better than `mix` overall. The first-attempt measure leaves the memory channel empty, so it understates what memory does on retries; the rollout numbers above include it.

## Outcome (2026-11-28)
The banana's failure was not the banana: every network here was image-blind (dead encoders). With the encoder
fix (`docs/encoder_fix.md`, `sclk`), plain Stage B passes its gate on 3 of 3 seeds and the banana is aimed at
directly (most likely action hits 69-75% of unseen banana scenes, against 0% for the box centre). None of the
options in this document are needed for that; they remain available as config switches.

