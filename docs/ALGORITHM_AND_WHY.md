# Base vs Ours — exact algorithm and a data-grounded "why it works"

## 1. How the base model generates (DiffusionGemma block diffusion)

The model fills a fixed canvas of `L=256` token slots by ITERATIVE DENOISING, not
left-to-right. State at denoising step `t`: a token canvas `x_t ∈ V^L` (V=262144).

ONE denoising step (`_denoising_step`, verified in source):
```
1. h_t      = f_θ(x_t, c, s_t)                 # decoder forward; c=prompt KV cache,
                                               #   s_t = self-conditioning from step t+1
2. z_t      = W_lm · h_t                        # logits  [L, V]
3. x̂_t      = multinomial(softmax(z_t))         # a sampled candidate token per slot
4. accept:  keep the k LOWEST-ENTROPY slots from x̂_t (entropy-bound rule), freeze them
5. renoise: re-randomise the NON-accepted slots to random vocab tokens
6. s_{t-1}  = z_t                               # logits become next step's self-cond
```
Key facts that matter for us:
- **Self-conditioning channel.** `s_t` is fed back as a SOFT EMBEDDING:
  `softmax(s_t) · E` (E = token embedding matrix), added to the input embeddings
  (modeling, line ~1248). So each step is conditioned on the *previous step's predicted
  token distribution*. The FIRST step has `s_T = ∅` (zeros) — it starts cold.
- **Parallel, order-free commitment.** `accept` freezes whichever slots the model is
  most confident about, anywhere on the canvas, in any order. Cost ≈ number of decode
  forwards until the canvas stops changing (early-exit). Measured: ~11–12 forwards.
- **The Information-Island problem:** between steps only the discrete `x_t` (+ `s_t`)
  survive; the rich hidden `h_t` is thrown away and re-derived next step.

## 2. What OURS adds (iterated self-conditioning, a.k.a. fixed-R rehearsal)

Before committing ANY token, run `R` extra DECODE-FREE forwards that iterate the
self-conditioning channel on the initial canvas — no sampling, no accept/renoise:
```
s^{(0)} = ∅
for r = 1..R:                       # "rehearsal" — canvas stays the random init
    h^{(r)} = f_θ(x_init, c, s^{(r-1)})
    s^{(r)} = W_lm · h^{(r)}          # recycle logits as next self-conditioning
warm-start: run the normal generate() loop but with s_T := s^{(R)}  (not ∅)
```
So the ONLY change to the base is: **the first real denoising step starts from a
"pre-thought" self-conditioning `s^{(R)}` instead of cold zeros.** Everything else
(accept/renoise/early-exit) is unchanged. R is a single global knob.

NOTE on the honest name: `s` lives in vocab-logit space and re-enters as a soft-token
embedding, so this is ITERATED SOFT-TOKEN SELF-CONDITIONING, not hidden-space latent
recurrence (that's the separate, not-yet-working trained planner). See METHOD_MATH.md.

## 3. Why it helps — grounded in the measured data

### (a) The base's first step is cold; rehearsal warms it.
figR4 (argmax-canvas preview): at the base cold start the canvas reads
`"Total eggs laid per day: 1 ... for for breakfast bre"` — wrong value (1) and broken
text. After ONE rehearsal pass it already reads `"...per day: 16 ... eaten for
breakfast: 3"` — the correct global structure. So rehearsal supplies the global
semantic scaffold (problem type → which quantities → answer format) that the cold
first step lacks. This is the mechanism behind the gains.

### (b) Rehearsal raises per-slot confidence (figR1/figR2).
figR1 confidence heatmaps: base (r=0) is almost uniformly low-confidence (noise-like);
across r the high-confidence (yellow) region grows top→down — structure precipitates.
figR2: mean per-position confidence rises monotonically (0.17→0.94→…→0.999). The
warm-start hands the decode loop a canvas it is already fairly sure about, so accept
freezes the right slots sooner.

### (c) It helps most where the base is UNCERTAIN (full-eval data).
| dataset | base acc | R=4 | Δ |
|---|---|---|---|
| GSM8K (easy, high base) | 0.760 | 0.770 | +1.0pp |
| MATH-500 (hard, low base) | 0.470 | 0.510 | +4.0pp |
Low-base → more headroom for a global scaffold to help. By MATH-500 level the fix is
spread across difficulties (L1 +4.7, L3 +9.5, L5 +3.0). And crucially the gains are
NET-POSITIVE on full held-out (fix > break) — the first intervention here that didn't
flip negative at scale.

### (d) There is an OPTIMAL amount of rehearsal — inverted-U.
| | R=1 | R=4 | R=8 |
|---|---|---|---|
| MATH-500 Δacc | −0.7 | **+4.0** | +1.4 |
Too little: the scaffold hasn't formed. Too much (R=8): the self-conditioning loop is a
CONFIDENCE AMPLIFIER (figR2 shows confidence runaway to 0.999) that collapses the latent
into ONE rigid interpretation — exactly the signature of WRONG answers in our hyp-B
probe (cross-seed L15 agreement >0.99, AUC 0.75, fig5). So over-rehearsing manufactures
over-confident wrong commitments. R≈4 is the sweet spot; no single R is optimal across
all items (→ motivates a learned adaptive-R controller).

### (e) The cost — and why this is accuracy, not speed.
Each rehearsal forward is a FULL backbone forward (~347 ms, incl. W_lm). Measured
end-to-end (GSM8K): base 2.88 s (~11.4 forwards) vs R=4 4.06 s (~8.5 decode + 4
rehearsal = 12.5 forwards) = 0.71× (41% SLOWER). The "fewer decode steps"
(tokens/forward ↑) is an INTERNAL convergence metric — the rehearsal substitutes some
mask→token reverse steps with latent passes, but those passes aren't free. So the honest
claim is: **a small, net-positive accuracy gain on hard reasoning at ~equal-or-more
compute** — not a latency win (that needs cheaper rehearsal steps: layer early-exit +
skipping W_lm).

## 4. One-sentence statement
The base starts each diffusion block from a COLD (zero) self-conditioning and resolves
the canvas in ~11 confidence-greedy steps; OURS prepends R decode-free passes that
iterate the self-conditioning into a warm, globally-coherent scaffold, which raises
accuracy most where the base is uncertain (MATH-500 +4.0pp, net-positive), follows an
inverted-U in R (over-rehearsal → hyp-B over-collapse), and trades a little extra
compute for that accuracy rather than saving time.
```
