# Approaches and status (as of 2026-11-28)

## Where M4 stands
- Stage A passes. Stage B passes for the block and fails the gate (under 2 mean attempts) only because of the banana.
- Decision: the banana is parked. It is not a crop the AgroBot will meet, so more time on it now is not justified. The mixture policy (`policy_modes=3`) is committed as the working option for banana-like curved objects and can be added later.
- The Stage B gate stays recorded as "not met" in `SPEC.md`; no per-target yardstick was added.

## Two approaches
Project direction: the paper trains on a fixed set of objects; the AgroBot needs to handle crops it has not been trained on exactly, so there are two different approaches to build instead of one.

1. **Paper replication (fixed objects).** Block and banana as in the paper, oracle then YOLO boxes, the Figure 7 networks and Table 1 settings. This is what M1 to M4 built. The default configuration (`train/configs/m4_stageA.yaml`, `m4_stageB.yaml`) is this approach. The banana variant uses `policy_modes=3`.
2. **AgroBot approach (general crop picking).** Aimed at the real fruit targets rather than the paper's object set. Its design is not yet written; this document records that it is a separate approach, to be specified before work starts (target crops, scenes, and what generalisation is needed).

## Encoder problem: resolved (2026-11-28)
The finished networks used to ignore the image. The fix (`sclk`: input scaling plus a leaky conv encoder,
`docs/encoder_fix.md`) keeps them reading the image on every seed. With it, Stage B passes its gate (3 of 3
seeds), the banana is learned without banana-specific changes, and the `crops` setup (block, banana, apple,
orange, pear) also solves the held-out tomato, lemon and cup. Approach 2 can build on `m4_stageB_crops.yaml`.

## Experiments run on the banana (all in `docs/stage_b_banana_options.md`)
`warm`, `warmauto`, `mem`, `rw`, `thick`/`thicker` (diagnostic), `memwarm`, `shape`, `ent0`/`ent1`, `mix`, `mixmemwarm`. Parked and untried: a higher-entropy target with a mixture, a scene-dependent mixture-weight head (the weights are currently the same for every scene), and the `memwarm` seed-1 lead.
