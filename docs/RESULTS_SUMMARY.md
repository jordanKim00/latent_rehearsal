# Latent Rehearsal — results summary

Method math: `METHOD_MATH.md`. Training plan: `TRAINING_DESIGN.md`. Figures:
`docs/dlm/figs/`.

## Headline (untrained fixed-R rehearsal, frozen DiffusionGemma-26B-A4B)

| dataset | n | base | R=4 | Δacc | net (fix−break) |
|---|---|---|---|---|---|
| GSM8K | 1319 | 76.0% | 77.0% | **+1.0pp** | +13 |
| MATH-500 | 500 | 47.0% | 51.0% | **+4.0pp** | +20 |

- **Both net-positive on FULL held-out** — the first intervention in this project that
  did not flip negative at scale (anchor / entropy-gate / EntropyRescale / ST-Veto all
  went net-negative on unseen data).
- **Largest where the base is weakest**: MATH-500 (+4.0pp, low base 47%) ≫ GSM8K
  (+1.0pp, high base 76%). Rehearsal helps the uncertain cases.
- By MATH-500 difficulty (R=4): L1 +4.7, L2 +2.2, **L3 +9.5**, L4 +1.6, L5 +3.0 pp.

## The inverted-U in rehearsal depth R

| dataset | R=1 | R=4 | R=8 |
|---|---|---|---|
| GSM8K | (n40) | **+1.0pp (best)** | +0.4pp |
| MATH-500 | −0.7pp | **+4.0pp (best)** | +1.4pp |

R=4 is the accuracy sweet spot on both; R=8 over-rehearses. Mechanism: too many
rehearsal iterations drive the latent into a single rigid mode (over-collapse) — the
same signature as wrong answers in hyp-B (cross-seed L15 agreement >0.99, AUC 0.75).
**No single fixed R is optimal across difficulty → motivates a learned adaptive-R
controller** (the planned contribution).

## Cost — the honest accounting

End-to-end wall-clock (GSM8K, n=20): base 2.88s vs R=4 4.06s = **0.71× (41% SLOWER)**.
Forward count: base ≈11.4 vs R=4 ≈12.5 (8.5 decode + 4 rehearsal). The "−35% decode
steps" (tokens/forward ↑) is an internal convergence metric, **not** a speedup: each
rehearsal forward is a full backbone forward. **Current claim = accuracy on hard math at
~equal-or-more compute, NOT latency.** A speed story requires making rehearsal forwards
cheaper than decode forwards (layer early-exit + skip lm_head) + adaptive R.

## Trained planner — status

First trained planner (87M, frozen backbone, K=4) FAILED to beat untrained fixed-R
(GSM8K base .740 / fixedR .787 / trained .740). Root cause: **train/inference mismatch**
(trained to denoise an almost-correct canvas; deployed to bootstrap from a random
canvas). Fix path in `TRAINING_DESIGN.md`: (B) train from random canvas, then
(C) learn adaptive depth.

## Figures
- `fig1_depth_sweep.png` — accuracy peaks at R, tokens/forward keeps rising.
- `fig2_full_bars.png` — full-eval accuracy base vs R=4 vs R=8.
- `fig3_math500_levels.png` — per-difficulty Δ on MATH-500.
- `fig4_flop_accounting.png` — wall-clock & forward count (the honest cost).
- `fig5_signal_auc.png` — hyp-B over-collapse signal (the diagnosis behind the inverted-U).
