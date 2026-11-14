# Discount factor (gamma): reference note

Status: the replication uses the paper's value, gamma = 0.99. This note records why that value
may not be the right one for this task, what has been measured, and what to try later.

## 1. What gamma is

The return from a point in time is the sum of all later rewards, with later ones shrunk:

    G = r1 + gamma * r2 + gamma^2 * r3 + gamma^3 * r4 + ...

- gamma = 0: only the reward from the attempt just made counts.
- gamma = 0.99: a reward 10 attempts away still counts for about 90%, one 100 attempts away for about 37%.
- Rule of thumb: the agent "looks ahead" about 1 / (1 - gamma) steps. That is about 100 steps at 0.99, 10 at 0.9, 2 at 0.5.

Reward and return are different things. A reward is the number the environment hands back after
one attempt (+1.5, +1.0 or -0.1; SPEC.md section 3). A return is the discounted total over a stretch
of attempts.

## 2. Where it enters the code

The critic Q(s, a) is trained to predict the average return from taking action a in state s. It is
trained toward this target (`rl/sac.py`, `update`):

    y = r + gamma * (1 - d) * [ min(Q'1, Q'2)(s', a') - alpha * log pi(a' | s') ]

- r is the reward just observed.
- d is 1 only when the task truly ended (grasp succeeded), 0 otherwise. A time-out after 100
  attempts is not a true end, so d stays 0 there.
- Q'1, Q'2 are the slow-copy (target) critics' guesses for the next state s'. That single number stands in for
  all later rewards r2, r3, ...
- alpha * log pi is the small randomness bonus.

gamma is the `gamma` field of the run config (`train/config.py`), default 0.99, and the `gamma`
argument of `SAC`. Changing it needs no code change.

## 3. Why 0.99 is probably not needed for grasping

A large gamma pays off when today's action changes what is possible later (moving an arm, choosing
the order of several picks, pushing a branch aside). In the replication task:

- Each attempt is close to independent of the next. In fast mode the scene does not change after a
  miss (SPEC.md section 9), so the only "future" is "I will get another try".
- That makes the task a contextual bandit with a retry loop: the whole policy is "which pixel in
  this image".
- With gamma near 1, a miss is not much worse than a hit-later: roughly -0.1 + 0.99 * 0.9 = 0.8
  against 1.5 for a first-try hit. The gap that carries the learning signal shrinks, and the critic
  has to see it through its own bootstrapped (and error-compounding) estimate of the next state.

Two separate noise sources grow with gamma:

1. The true return gets noisier, since it sums more random outcomes. The critic learns the *average*
   return over many experiences, so averaging in the replay buffer removes much of this.
2. Errors in the critic's own guess for the next state feed into its next target, and compound over
   about 1 / (1 - gamma) steps. This does not average away, and is the more likely cause of slow learning.

## 4. What has been measured (M2, click-the-spot toy)

Image in, pixel out, up to 20 attempts, 64x64 image. Reward: +1.5 for a hit on attempt 1, +1.0 for a hit on a later attempt, -0.1 for a miss. First-try success of the
deterministic policy on 200 fresh scenes, seed 0, after 8,000 steps:

| gamma | first-try success |
|---|---|
| 0 | 98% |
| 0.5 | 94% |
| 0.9 | 86% |
| 0.99 | 77% (about 85% after 25,000 steps) |

Gate was over 90%: met at gamma 0, not at 0.99. A random click hits about 3%.

Caveats: one seed. The explanation in section 3 is the likely reason, not a proven one. The
bootstrap code itself is covered by `test_bootstrap_reaches_discounted_value` and
`test_done_mask_blocks_bootstrap` (`tests/test_m2_sac.py`).

## 5. Plan

1. **Replication (M4 to M6): keep gamma = 0.99.** Match the paper first; deviations are separate, named experiments.
   If Stage A is clearly slower than the paper's pace, say so and treat the next step as a named experiment.
2. **Named experiment in M6:** gamma in {0, 0.5, 0.9, 0.99}, 3 seeds each, same Stage A/B protocol.
   Run names like `m6_stageB_oracle_g0_s1`. Report attempts to convergence and attempts per episode over the last 200 episodes.
3. **Generalising to fruit picking (after the replication): sweep gamma again, and do not assume the
   answer carries over.** The conditions that make gamma matter will appear:
   - joint-level arm control (each move sets up the next);
   - several fruit per scene, where pick order changes what is reachable;
   - scenes that change after an attempt (branches moved, neighbouring fruit dislodged);
   - detachment that takes a sequence of actions.
   Expect a small gamma to still be fine for the "which pixel" part, and a larger one to matter
   for any sequential part. Try the same grid, plus 0.95, and compare against the grasp-only result.
4. **Things to log in those sweeps:** mean Q value and critic loss per update (to see whether
   estimation error grows with gamma), attempts per episode, first-attempt success.

## 6. Do not forget

- A time-out is not a true end of the task: only `terminated` sets `d = 1`
  (SPEC.md section 4, `envs/common.py`). Setting `d = 1` on time-out makes the agent think the task
  ended, and corrupts the bootstrap.
- When comparing gamma values, change nothing else, and use the same seeds.
