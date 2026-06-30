# Latent Rehearsal (warm-start) — Findings Summary

Frozen DiffusionGemma-26B-A4B + training-free latent rehearsal (R decode-free self-conditioning
forwards before generation). All numbers are paired base (R=0) vs warm-start, same items/seed.

## 1. Accuracy

| benchmark | setting | base | warm-start | Δ |
|---|---|---|---|---|
| IFEval (in-dist, n=541) | R=4 | 0.392 | 0.410 | **+1.85pp** |
| IFEval | R=2 | 0.392 | 0.397 | +0.4pp |
| IFBench (OOD, n=300) | R=4 | 0.247 | 0.240 | **−0.7pp** |
| MATH/IFEval subjects (lm-eval, 9 tasks) | R=4 | — | — | +1.09pp avg (4+/5−) |
| sudoku 4x4 | R=4 | **0.000** | 0.000 | dead end (Gemma can't solve) |

- Accuracy gain is **conditional + in-distribution**: positive on global-consistency / long-output
  tasks (IFEval, the 9/9 sign split by "global-structure dependence"), but **does NOT transfer
  OOD** (IFBench). Within IFEval, the real axis is **output length** (long outputs gain, short/
  high-base outputs break), NOT raw #constraints.

## 2. R-curve (IFEval, steps=48, prompt_strict)

| R | 0 | 2 | 4 | 8 |
|---|---|---|---|---|
| acc | 0.394 | 0.397 | **0.409** | 0.409 |
| long-only | 0.290 | 0.301 | **0.316** | 0.304 |

Inverted-U, **R=4 is the peak** (R=8 over-collapses). Clean dose-response = real R effect.

## 3. Denoising passes & latency (IFEval, n=20)

| | base | R=2 | R=4 |
|---|---|---|---|
| decode forwards | 19.17 | 16.78 | 15.77 |
| + rehearsal | — | +2 | +4 |
| **total forwards** | 19.17 | **18.78** | 19.77 |
| **wall-clock speedup** | 1.00× | **0.978×** | 0.893× |
| tokens_per_forward | 14.85 | — | 16.86 (+13.6%) |

- Warm-start genuinely **cuts denoising passes ~18%** (consistent: IFEval & IFBench tpf +13%).
- But **not a wall-clock speedup**: rehearsal forwards (full 256-canvas, no early-stop) cost a
  bit more than the decode forwards they save. R=2 nearly breaks even (0.978×); R=4 is 0.89×.
- No setting is both faster AND more accurate → it's an **accuracy↔latency trade dialed by R**.

## 4. Cross-model (does it generalize beyond DiffusionGemma?)

| model | self-conditioning | math500_numeric Δ | verdict |
|---|---|---|---|
| DiffusionGemma | ✓ (logits) | +4pp (self-pipe) | works in-dist |
| **TESS-2** (Mistral simplex) | ✓ (logits_mean) | **+4 (0 break / 4 save)** | works |
| **LLaDA** (masked) | ✗ none | **−7 (11 break / 4 save)** | FAILS (no soft self-cond) |

The effect is **specific to a SOFT self-conditioning channel**. LLaDA (no channel → hard canvas
commit) is negative everywhere; TESS-2 (has channel) mirrors Gemma. Causal evidence.

## 5. Honest bottom line

No single strong claim. Defensible contributions:
1. **Mechanism**: warm-start collapses step-0 uncertainty → ~18% fewer denoising passes (real,
   consistent), causally tied to the self-conditioning channel (LLaDA control).
2. **Conditional accuracy**: in-dist global-consistency/long-output tasks gain (+1.85pp IFEval),
   does NOT transfer OOD.
3. **Accuracy↔latency trade** via R (R=2 ≈ free + tiny acc; R=4 = more acc, slower).

Open decisions: (a) FollowBench for one more in-dist accuracy datapoint; (b) commit a narrative
(mechanism/analysis paper vs method paper); (c) cheaper rehearsal to turn passes-saving into a
real speedup. sudoku/maze unusable on this backbone (base 0).
