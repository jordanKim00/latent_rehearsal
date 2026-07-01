# Cold-Anchored Opening

This note documents the calibrated version of latent rehearsal used after the raw
R=4 warm-start experiments.

## Core Idea

Raw rehearsal replaces the first self-conditioning state with the last rehearsed
state:

```text
s_0 = empty
s_r = F(x_init, prompt, s_{r-1})
open = s_R
```

This can fix hard examples, but it can also over-collapse: the first real denoising
step is pulled fully toward one rehearsed hypothesis, including wrong hypotheses.

Cold-anchored opening keeps the model's own cold first-step belief as an anchor and
injects only the residual that rehearsal adds over that anchor:

```text
c   = F(x_init, prompt, empty)
s_1 = c
s_r = F(x_init, prompt, s_{r-1})
open = c + alpha * (s_R - c)
```

`alpha=1` recovers raw rehearsal. Smaller `alpha` keeps more of the base trajectory
and usually reduces break cases. In the current DiffusionGemma runs, `alpha=0.75`
is the main cold-anchored setting.

## Recommended Preset

The strongest full MATH-500 calibrated setting so far is:

```text
R=4, alpha=0.75, tau=1.0, gamma=0.0
```

It is available as a one-command script:

```bash
scripts/run_recommended_cold_anchor.sh
```

## Temporal Residual EMA

The gamma sweep tests whether multiple rehearsal states should be treated as a
temporal consensus rather than throwing away every intermediate state:

```text
m_0 = 0
m_r = gamma * m_{r-1} + (1 - gamma) * (s_r - c)
open = c + alpha * m_R
```

`gamma=0` uses the last residual only. Larger `gamma` mixes earlier rehearsal states
into the opening prior.

## Why This Exists

The first self-conditioning input in the base sampler is cold. Raw rehearsal makes it
warm, but sometimes too warm. Cold anchoring treats rehearsal as a directional update
over the base field, not as a wholesale replacement of the base field. Mechanistically:

- `c` preserves the base model's default local token belief and uncertainty pattern.
- `s_R - c` captures the global structure discovered by rehearsal.
- `alpha` controls how much of that structure is trusted before any token is committed.
- optional `tau` and `base_gate` are conservative variants for entropy preservation and
  easy-position protection.

This is an inference-time opening policy. It does not train a new model and does not
add a new self-conditioning channel.

## Files

| file | role |
|---|---|
| `scripts/calibrated_opening.py` | DiffusionGemma base/raw/cold/temporal opening eval |
| `scripts/sco_math500_sweep.sh` | alpha/tau/base-gate sweep on MATH-style tasks |
| `scripts/sco_gamma_sweep.sh` | temporal residual EMA gamma sweep |
| `scripts/run_recommended_cold_anchor.sh` | one-command best current preset |
| `scripts/tess2_paired_eval.py` | TESS-2 paired base/raw/cold eval on local JSONL tasks |

Typical commands:

```bash
scripts/drun_dlm.sh python scripts/calibrated_opening.py \
  --dataset math500 --n 500 --R 4 --alpha 0.75 --tau 1.0

scripts/run_recommended_cold_anchor.sh

scripts/drun_tess2.sh python scripts/tess2_paired_eval.py \
  --dataset math500 --n 500 --R 4 --alpha 0.75 --steps 100 --gen_length 200
```
