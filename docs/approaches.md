# Approaches and status (as of 2026-11-28)

## Where M4 stands
- Stage A passes. Stage B passes for the block and fails the gate (under 2 mean attempts) only because of the banana.
- Decision: the banana is parked. It is not a crop the AgroBot will meet, so more time on it now is not justified. The mixture policy (`policy_modes=3`) is committed as the working option for banana-like curved objects and can be added later.
- The Stage B gate stays recorded as "not met" in `SPEC.md`; no per-target yardstick was added.

## Two approaches
Project direction: the paper trains on a fixed set of objects; the AgroBot needs to handle crops it has not been trained on exactly, so there are two different approaches to build instead of one.

1. **Paper replication (fixed objects).** Block and banana as in the paper, oracle then YOLO boxes, the Figure 7 networks and Table 1 settings. This is what M1 to M4 built. The default configuration (`train/configs/m4_stageA.yaml`, `m4_stageB.yaml`) is this approach. The banana variant uses `policy_modes=3`.
2. **AgroBot approach (general crop picking).** Aimed at the real fruit targets rather than the paper's object set. Its design is not yet written; this document records that it is a separate approach, to be specified before work starts (target crops, scenes, and what generalisation is needed).

## Open problem that affects both approaches
Encoder death (see `SPEC.md` and `docs/stage_b_banana_options.md`): the finished Stage B networks ignore the image. Until this is understood and fixed, a policy cannot adapt to object shape or orientation, and approach 2 depends on exactly that. Suggested first steps (not done): input contrast scaling, a lower encoder learning rate, leaky activations, and a pipeline check, each tested by whether the encoder is still alive after 150 episodes.

## Experiments run on the banana (all in `docs/stage_b_banana_options.md`)
`warm`, `warmauto`, `mem`, `rw`, `thick`/`thicker` (diagnostic), `memwarm`, `shape`, `ent0`/`ent1`, `mix`, `mixmemwarm`. Parked and untried: a higher-entropy target with a mixture, a scene-dependent mixture-weight head (the weights are currently the same for every scene), and the `memwarm` seed-1 lead.
