# LRP Training Design (post full-eval)

## What full eval established (untrained fixed-R rehearsal)

| dataset | base | R=4 | R=8 |
|---|---|---|---|
| gsm8k 1319 | 0.760 | **+1.0pp** (net+13, −35% decode steps) | +0.4pp |
| math500 500 | 0.470 | **+4.0pp** (net+20, −20% decode steps) | +1.4pp |

Three robust facts the training must respect / exploit:
1. **R=4 is the accuracy sweet spot; R=8 over-rehearses** (inverted-U). Too few
   rehearsal steps under-helps hard items; too many OVER-COLLAPSE the latent
   (matches hyp-B: wrong answers = rigid over-collapsed L15). So the trained planner
   should NOT just "rehearse more" — it must rehearse the RIGHT amount per item.
2. **Bigger win on the harder/low-base dataset** (math500 +4.0 vs gsm8k +1.0). The
   planner's value is largest where base is uncertain.
3. **net-positive on full held-out** — the warm-start conditioning is benign (few
   breaks), unlike every prior perturbation. Training must preserve that.

## Why the first trained planner FAILED (the lesson)

Trained planner ≈ base, WORSE than untrained fixed-R (gsm8k: base .740, fixedR .787,
TRAINED .740). ROOT CAUSE = **train/inference mismatch**:
- TRAIN: denoise a partially-noised GOLD canvas (planner sees near-correct hidden).
- INFER: rehearse on a RANDOM canvas (planner sees garbage hidden), feed delta as a
  generate() warm start.
The planner learned to polish almost-right states, never to bootstrap from noise →
adds nothing to the random-canvas rehearsal it's actually deployed in.

## Training options (decide after FLOP accounting)

**Option A — Train the deployed procedure (preferred if FLOP says latency is real).**
Unroll the ACTUAL inference: random canvas → R decode-free rehearsal forwards with the
planner → produce a self_conditioning warm start → (differentiable surrogate of) the
first few decode steps → CE on gold answer tokens. Since generate() is no_grad, we
approximate the deployed effect by supervising that AFTER R planner-conditioned
rehearsal forwards on a random canvas, the gold-answer logits at the answer positions
are high. I.e. train exactly the bootstrap-from-noise skill the fixed-R warm start
provides, but better. Loss = CE(answer | lm_head(hidden_after_R_rehearsal + planner)).

**Option B — Match train noise to inference.** Keep the denoising objective but start
from HIGH noise (random canvas, not gold+50%), so train ≈ infer distribution.

**Option C — Learn ADAPTIVE depth (the inverted-U insight).** The big scientific
hook: a per-item controller that picks how many rehearsal steps R_i (and/or a
stop signal) so easy items use R≈1, hard items R≈4, avoiding the R=8 over-collapse.
This is the "difficulty-adaptive rehearsal" story the data directly motivates. Could
be a tiny head on the plan state predicting "rehearse again vs commit". Beating the
best FIXED R per-dataset is the bar; beating it PER-ITEM is the contribution.

## FLOP accounting result (DECISIVE, 2026-06-26)

End-to-end wall-clock (gsm8k n=20): base 2.88s (11.4 decode forwards) vs R=4
rehearsal+gen 4.06s (8.5 decode + 4 rehearsal = 12.5 total forwards) = **0.71x =
41% SLOWER**. The −35% decode-step metric does NOT become latency: rehearsal forwards
are full backbone forwards (each ~347ms) that also call lm_head. **The latency claim
is dead in this form.** What remains real = ACCURACY (math500 +4.0pp at ~equal-or-more
compute). So FRAME AROUND ACCURACY ON HARD REASONING, not speed.

## Revised recommended order
1. **Confirm the mismatch fix (Option B, cheapest):** retrain starting rehearsal from
   a RANDOM (high-noise) canvas instead of gold+50%, so train==infer distribution. If
   trained-on-random ≥ untrained fixed-R, the mismatch diagnosis is confirmed and we
   have a working trained planner.
2. **Option C — adaptive depth = the real contribution.** The fixed-R sweep PROVES no
   single R is optimal across difficulty (inverted-U; easy→R1, mid→R4, R8 over-
   collapses). Train a tiny controller on the plan state to choose per-item how many
   rehearsal steps (a "rehearse-again vs commit" head). Bar: beat the best per-dataset
   FIXED R; contribution: do it PER-ITEM, recovering hard items without over-
   rehearsing easy ones.
3. **To recover a SPEED story (optional, separate axis):** make a rehearsal step
   cheaper than a decode step — early-exit a subset of the 30 decoder layers during
   rehearsal, and truly skip lm_head (decode-free; our eval rehearse() wrongly called
   lm_head). Combined with adaptive depth using FEWER total forwards on easy items,
   this could turn the wall-clock from 0.71x back toward >1x. Until then: accuracy-only
   framing, honestly stated.

## Honest bottom line
The untrained method is a small, real ACCURACY gain on hard math (math500 +4.0pp,
net+20, full held-out, net-positive — the first intervention here that didn't flip
negative), at slightly MORE compute. It is NOT a speedup. The trained-planner path
should target (a) matching/beating fixed-R via the random-canvas fix, then (b)
adaptive depth as the novel contribution, with the speed story as a separate,
explicitly-engineered axis (cheaper rehearsal steps) rather than an assumed freebie.
