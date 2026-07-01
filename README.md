# Latent Rehearsal for Diffusion Language Models

Training-free **latent rehearsal** (iterated self-conditioning) on a *frozen*
block-diffusion language model (DiffusionGemma-26B-A4B). Before committing any tokens,
we run `R` decode-free forward passes that iterate the model's self-conditioning channel
into a warm, globally-coherent starting point — the discrete-text, training-free analog
of Warm-Start Diffusion (WSD) and of Coconut-style latent "thinking".

The repo also includes the newer **cold-anchored opening** variant: instead of replacing
the cold first-step self-conditioning with raw `s_R`, it opens with
`c + alpha * (s_R - c)`, where `c` is the base cold first-step belief. This keeps the
base trajectory as an anchor while injecting only the rehearsal residual.

> **Honest one-liner.** Warm-starting the self-conditioning gives a small, *net-positive,
> full-held-out* accuracy gain that is **largest on hard math** (MATH-500 **+4.0pp**,
> GSM8K +1.0pp), follows a clean **inverted-U in R**, and costs **slightly more compute,
> not less** (end-to-end 0.71×). It is an accuracy method, not a latency method.

## Results (frozen DiffusionGemma-26B-A4B, untrained fixed-R=4, full held-out)

| dataset | n | base | +rehearsal (R=4) | Δacc | net (fix−break) |
|---|---|---|---|---|---|
| GSM8K | 1319 | 76.0% | 77.0% | **+1.0pp** | +13 |
| MATH-500 | 500 | 47.0% | 51.0% | **+4.0pp** | +20 |

- **Net-positive on full held-out** — the first intervention in this line that did not
  flip negative at scale (fix > break).
- **Largest where the base is weakest** (low base ⇒ more headroom).
- **Inverted-U in R**: R=4 is the accuracy sweet spot; R=8 over-rehearses and regresses
  (an over-confidence / latent over-collapse, linked to our hyp-B probe, AUC 0.75).
- **Global-consistency signal:** IFEval R=4 is positive at prompt level (+1.5pp)
  and improves more on long outputs, though raw constraint-count monotonicity is not
  established.
- **Mechanism evidence:** early warm-start probes show that genuine fixes move the
  initial canvas/logit field toward the eventual correct denoising trajectory; zero
  and shuffled self-conditioning controls fail on the clean examples.
- **Cost (honest):** R rehearsal passes are full backbone forwards, so end-to-end is
  **0.71× (≈41% slower)**; the "fewer decode steps" metric is internal convergence, not
  wall-clock speed.

See `docs/RESULTS_SUMMARY.md` for the full table (incl. R=8 and per-MATH-500-level), and
`docs/METHOD_MATH.md` / `docs/ALGORITHM_AND_WHY.md` for the algorithm and the
data-grounded analysis.

## What's here

```
src/latent_rehearsal.py        # the trainable planner module (adaptive-depth, halt head)
scripts/                       # all experiments & analysis (see below)
docs/                          # method math, algorithm, design, results
figures/                       # 14 figures (see docs/RESULTS_SUMMARY.md for what each shows)
results/                       # the raw result JSONs behind every number/figure
docker/Dockerfile.dlm          # minimal DiffusionGemma runtime image
adapters/lm_eval/              # Dream/lm-eval model adapters (DiffusionGemma, LLaDA, TESS-2)
```

### Key scripts
| script | what it does |
|---|---|
| `g0_feasibility.py` | feasibility gate: decode-free rehearsal is possible on the frozen model |
| `g1_rehearsal.py`, `g1_confirm.py` | the untrained fixed-R sweep + paired full eval (the headline numbers) |
| `flop_accounting.py` | honest end-to-end wall-clock / forward-count (the 0.71× result) |
| `hyp_b_probe.py`, `signal_probe.py` | internal correctness-signal probes (hyp-B over-collapse, AUC 0.75) |
| `analyze_fixes.py`, `dump_fix_logs.py` | what changes on wrong→right fixes (per-step) |
| `measure_mechanism.py`, `measure_mechanism2.py` | architectural mechanism probes (ongoing) |
| `probe_rehearsal_lowlevel.py`, `plot_rehearsal_lowlevel.py` | reviewer-facing canvas/logit/hidden trajectory probes |
| `calibrated_opening.py`, `sco_math500_sweep.sh`, `sco_gamma_sweep.sh` | DiffusionGemma cold-anchored opening, alpha/tau sweeps, and temporal residual EMA |
| `run_recommended_cold_anchor.sh` | one-command preset for the current best cold-anchor (`R=4, alpha=.75, tau=1, gamma=0`) |
| `tess2_paired_eval.py`, `tess2_gen.py`, `lmeval_tess2.sh` | TESS-2 self-conditioning backbone checks and paired base/raw/cold eval |
| `measure_warmstart.py` | additional warm-start measurement utilities |
| `ifeval_breakdown.py`, `gemma_ifeval_sweep.sh`, `gemma_ifbench_sweep.sh` | global-consistency / instruction-following decomposition |
| `rehearsal_dynamics.py` | per-step self-conditioning / confidence dynamics (figR1-4) |
| `train_lrp.py`, `eval_lrp.py` | trainable planner (teacher-distillation, adaptive-R) — WIP |
| `make_*.py`, `plot_*.py` | self-distill / best-R label builders and all figure generators |

## Status / honesty

- **Established:** the untrained fixed-R accuracy gains above (full held-out, net-positive),
  the inverted-U in R, and the FLOP accounting (not a speedup).
- **Partially established:** the low-level evidence now supports an *opening-strategy*
  interpretation: rehearsal does not inject the answer directly; it reduces early
  canvas uncertainty and makes the first denoising state more globally coordinated.
- **Not yet established:** (1) a universal hidden-state mechanism across layers/models;
  L15 pooled drift alone was not explanatory. (2) A trained planner that beats the
  untrained fixed-R — blocked by, and now addressing, a position-wise-CE / train-infer
  mismatch (see `docs/TRAINING_DESIGN.md`); the path is teacher-distillation + a small
  WSD-`h_φ`-style planner that must be CHEAP to recover any latency win.
- **New calibrated opening track:** cold-anchored residual opening is included here as
  the conservative successor to raw R=4 rehearsal. Treat those numbers as a separate
  calibration axis unless they are explicitly reported in `results/`.

## Reproduce

Experiments run inside a `moe-dlm` container with the frozen DiffusionGemma weights
(not included). Each script is standalone:
```
docker build -f docker/Dockerfile.dlm -t moe-dlm:latest .
scripts/drun_dlm.sh python scripts/g1_confirm.py --dataset math500 --n 500 --R 4
python scripts/g1_confirm.py --dataset math500 --n 500 --R 4   # the +4.0pp result
scripts/drun_dlm.sh python scripts/calibrated_opening.py --dataset math500 --n 500 --R 4 --alpha 0.75
scripts/run_recommended_cold_anchor.sh                         # R=4 alpha=.75 tau=1 gamma=0
scripts/drun_tess2.sh python scripts/tess2_paired_eval.py --dataset math500 --n 500 --R 4 --alpha 0.75
python scripts/flop_accounting.py --n 20 --R 4                  # the 0.71x result
python scripts/make_plots.py                                   # regenerate figures
```
The `results/*.json` let you regenerate every figure/number without a GPU
(`plot_*.py` read them directly).
