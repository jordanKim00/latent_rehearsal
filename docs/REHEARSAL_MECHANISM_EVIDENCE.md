# Latent Rehearsal Mechanism Evidence Plan

## Core claim

Latent rehearsal is not self-consistency and not a second decoded answer. It changes
the initial condition of the same diffusion denoising process through the model's
native `self_conditioning_logits` channel.

The hypothesis is:

```
prompt + random canvas
  -> R decode-free rehearsal forwards
  -> structured self-conditioning prior s_R
  -> normal denoising starts from a better answer attractor
```

If this is true, the proof should appear before the final text:

1. The clean R4 warm-start should align early canvas/logit drafts with the final
   correct answer faster than base.
2. The effect should be strongest in answer-bearing numeric positions, not only in
   a whole-canvas pooled hidden vector.
3. Zero or position-shuffled warm-starts should weaken the effect, even though they
   use the same generation code path.
4. Over-rehearsal should be non-monotonic: R8 can add compute but reduce the benefit,
   which is what our full-set data already shows.

## What the completed results already establish

Full-set outcome results:

- Math500 full: R4 improves `47.0 -> 51.0` (+4.0pp), `fix/break/net = 48/28/+20`.
- Math500 full: R8 improves only `47.0 -> 48.4` (+1.4pp), `35/28/+7`.
- GSM8K full: R4 improves `75.97 -> 76.95` (+0.99pp), `61/48/+13`.
- GSM8K full: R8 improves only `75.97 -> 76.35` (+0.38pp), `61/56/+5`.

Cost-corrected forward proxy:

```
total_forward_proxy_per_512 = R + 512 / tokens_per_forward
```

This is the right plot for reviewers because it counts the extra rehearsal passes.
On Math500, R4 gives the accuracy gain at roughly matched forward proxy; R8 spends
more rehearsal depth but gives less accuracy. That supports the "latent prior depth"
view better than the "just more compute" view.

## What mechanism2 already shows

`outputs/dlm/mechanism2.json` contains six genuine Math500 fixes where base is wrong,
R4 is right, and the gold answer is absent from base final text.

The answer trajectory already looks like an attractor shift:

- Case 0, divisors of 196: base ends at `196`; R4 stably locks to `9` at step 13.
- Case 1, angle: base ends at `9`; R4 stably locks to `90` at step 11.
- Case 2, multiple of 30: base ends at `6`; R4 stably locks to `2220` at step 26.
- Case 3, square-root answer: base ends at `0`; R4 stably locks to `51` at step 17.
- Case 4, odd-sum inverse: base ends at `64`; R4 first sees `11` at step 1 and
  stably locks to it at step 13.
- Case 5, probability fraction: base ends at `5`; R4 stably locks to `15625` at
  step 10.

Important negative result: whole-canvas mean-pooled L15 cosine to final is already
`>= 0.9` at step 0 for both base and R4 in these cases. Therefore global L15 pooling
is too coarse and should be presented only as a failed/coarse readout, not as the
main mechanism evidence.

## Low-level probe to run next

Use:

```bash
scripts/drun_dlm.sh python scripts/probe_rehearsal_lowlevel.py \
  --dataset math500 \
  --indices <genuine_fix_indices_and_matched_controls> \
  --Rs 0 4 8 \
  --layers 8 15 22 \
  --controls clean zero shuffle \
  --out outputs/dlm/rehearsal_lowlevel_math500_mech.json

python scripts/plot_rehearsal_lowlevel.py \
  --inp outputs/dlm/rehearsal_lowlevel_math500_mech.json \
  --out_dir outputs/dlm/rehearsal_lowlevel_math500_mech_figs
```

The probe records:

- canvas draft-to-final agreement over denoising steps
- tail-64 draft-to-final agreement
- numeric-token change fraction
- last-number change count and stabilization step
- exact top-1 probability and top1-top2 margin
- logit top-id agreement to the final logit top IDs
- pooled hidden cosine/drift at layers 8, 15, 22 and decoder norm
- warm-start top-id agreement to the final generated canvas
- clean, zero and position-shuffled warm-start controls

## Smoke result: causal control works

Command run on 2026-06-26:

```bash
scripts/drun_dlm.sh python scripts/probe_rehearsal_lowlevel.py \
  --dataset math500 \
  --indices 3 7 \
  --Rs 0 4 \
  --layers 8 15 22 \
  --controls clean zero shuffle \
  --out outputs/dlm/rehearsal_lowlevel_math500_smoke.json

python scripts/plot_rehearsal_lowlevel.py \
  --inp outputs/dlm/rehearsal_lowlevel_math500_smoke.json \
  --out_dir outputs/dlm/rehearsal_lowlevel_math500_smoke_figs
```

Result:

- Index 3: base predicts `196`, clean R4 predicts `9` correctly. R4-zero and
  R4-shuffle both fall back to `196`.
- Index 7: base predicts `9`, clean R4 predicts `90` correctly. R4-zero predicts
  `0`; R4-shuffle predicts `1`.
- Index 7 has the clearest low-level signature: mid-denoising canvas agreement rises
  from base `0.012` to clean R4 `0.477`, while zero/shuffle stay at `0.043/0.020`.
  Mid-denoising logit top-id agreement rises from base `0.012` to clean R4 `0.645`,
  while zero/shuffle stay at `0.043/0.020`.
- Generated artifacts:
  - `outputs/dlm/rehearsal_lowlevel_math500_smoke_figs/REPORT.md`
  - `outputs/dlm/rehearsal_lowlevel_math500_smoke_figs/summary.csv`
  - `outputs/dlm/rehearsal_lowlevel_math500_smoke_figs/case_3.png`
  - `outputs/dlm/rehearsal_lowlevel_math500_smoke_figs/case_7.png`

Interpretation: this is causal evidence that the structured clean warm-start matters.
Putting zeros into the same channel, or destroying positional structure by shuffling
the warm-start, does not reproduce the fix.

## Reviewer figures

Figure 1: accuracy vs cost-corrected forward proxy.

This uses full-set results and shows that R4 dominates or nearly matches base cost
while improving Math500. R8 is a useful non-monotonic control.

Figure 2: genuine-fix trajectory filmstrip.

For each wrong-to-right case, show `current decoded final answer` by denoising step:
base above, R4 below. This is the language equivalent of image diffusion structure
emerging from noise.

Figure 3: answer-region stability.

Plot last-number changes, last-number stabilization step, and numeric-token change
fraction. The desired signature is: R4 reaches the correct numeric answer earlier
or with fewer late flips than base.

Figure 4: logit/canvas alignment.

Plot draft-to-final token agreement and logit top-id-to-final agreement. The desired
signature is: clean R4 has higher early agreement than base, while zero/shuffle
controls lose the advantage.

Figure 5: layer sweep.

Plot hidden cosine/drift for layer 8, 15, 22 and norm. If L15 pooled cosine saturates
again, report that explicitly and use it to justify answer-region/logit readouts.

## Decision rule

The mechanism claim is strong if:

- R4 clean improves accuracy on full Math500 and has positive net fixes.
- R4 clean improves early alignment/stabilization metrics on genuine fixes.
- zero/shuffle warm-start controls reduce these early-alignment gains.
- R8 is not monotonically better, showing there is an optimal latent rehearsal depth.

The claim is weak if:

- clean, zero and shuffle controls behave the same.
- only whole-canvas pooled hidden metrics change, while answer/logit trajectories do not.
- gains come only from extra forward passes after cost correction.
