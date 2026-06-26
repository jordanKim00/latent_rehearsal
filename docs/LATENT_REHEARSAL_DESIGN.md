# Latent Rehearsal Planner (LRP) — Architecture Design

**Goal.** A frozen DiffusionGemma-26B-A4B (MoE diffusion LM) augmented with a small
trainable module that runs *decode-free latent rehearsal* before/within the token
denoising loop, to **cut the number of expensive token-decode denoising steps**
(latency / FLOPs) at equal-or-better accuracy.

This is the diffusion-native, frozen-backbone analog of Coconut's continuous
thought — and it occupies the gap left by MetaState (passive memory, no step
reduction), CCDD/LaDiR (trained from scratch, no step-reduction claim). See
memory: latent-rehearsal-direction, metastate-paper-analysis.

---

## 1. What the generate() loop gives us (verified from source)

`generation_diffusion_gemma.py`:
- Outer loop over canvas blocks; inner loop
  `for cur_step in reversed(range(1, max_denoising_steps+1))` calls `_denoising_step`.
- `_denoising_step` (lines 1003–1076):
  1. `decoder_forward(current_canvas, self_conditioning_logits, KV) -> raw_logits`
     — one full (expensive) decoder forward.
  2. `processed_logits = logits_processor(input_ids, raw_logits, cur_step=cur_step)`
     — **our injection hook already exists here** (we use LogitsProcessor elsewhere).
  3. `softmax -> multinomial sample -> denoiser_canvas` — the *decode*.
  4. `sampler.accept_canvas / renoise_canvas` — commit + remask (token commitment).
  5. `self_conditioning_logits = processed_logits.to(embed_dtype)` — **a built-in
     step→step feedback channel fed into the next decoder_forward.** This is the
     Coconut-style "feed the last state back" slot, already in the model.
- Early exit: `if torch.all(finished_denoising): break` (line 788), driven by
  `diffusion_stopping_criteria`. So **fewer effective steps happen automatically**
  when the canvas converges sooner. `tokens_per_forward` (line 828) is the built-in
  efficiency metric = generated tokens / denoising forward passes.

KEY CONSEQUENCE: we do NOT need to fork the model. Two clean levers:
- **(L1) self_conditioning channel** — inject a planner-produced latent into
  `self_conditioning_logits` so the decoder is conditioned on a "plan" without an
  extra token-decode.
- **(L2) early-stop / step budget** — if rehearsal pre-converges the canvas, the
  existing stopping criterion fires earlier → measurable step reduction.

---

## 2. The core idea: cheap latent steps replace expensive decode steps

A *decode* step costs: full forward + lm_head over the 256k-ish vocab + softmax +
multinomial + accept/renoise. A *rehearsal* step should skip the vocab-projection
+ sample + commit, recycling the decoder hidden (or processed_logits) straight back
through `self_conditioning_logits`. Mechanically:

```
PHASE A — REHEARSAL (R cheap latent steps, NO token commit):
  for r in 1..R:
     h = decoder_forward(canvas_masked, plan_state, KV)        # forward only
     plan_state = Planner(plan_state, pool(h))                 # tiny module update
     # NO sample, NO accept/renoise — canvas stays masked
  # plan_state now holds "how/where/in what order to fill"

PHASE B — DECODE (the normal loop, but warm-started by plan_state):
  inject plan_state via self_conditioning_logits each step
  -> canvas converges in FEWER steps -> stopping criterion fires earlier
```

Net: pay R cheap forwards, save >R expensive decode steps (hypothesis to test).

---

## 3. Module: the Planner (small, trainable; backbone frozen)

Minimal first version (deliberately simpler than MetaState's Mixer/GRU/Injector —
we earn complexity only if ablations demand it):

- `plan_state s ∈ R^{M×d}`, M small (try 4/8/16), d = hidden size. init 0.
- **Read**: `c = CrossAttn(query=s, key=value=pool_or_full(h_decoder))`.
- **Update**: GRU-cell `s <- GRU(s, c)` (start with GRU; ablate vs plain MLP/residual).
- **Write**: project `s -> delta_logits` (or `-> hidden bias`) added into the
  `self_conditioning_logits` slot (zero-init the output proj so step 0 == frozen base).

Trainable params only: CrossAttn + GRU + 2 projections. ~<1% of backbone. Backbone
stays frozen (method philosophy: never perturb the base MoE router).

---

## 4. Training (data already in repo: data/train/clean_sft.jsonl)

Two objectives, both pushing toward FEWER decode steps:
- **L_task**: standard masked-diffusion CE on the answer tokens, but with the decode
  loop given a SMALLER step budget than base needs — so the planner is rewarded for
  making the canvas converge fast.
- **L_consistency (optional, from our hyp-B finding)**: discourage L15 over-collapse
  (wrong answers over-converge across seed). A diversity/entropy term on plan_state
  so rehearsal explores before committing (the BFS/superposition intuition).
- Backbone frozen; only Planner trained. K-step unroll through the rehearsal+decode
  steps with BPTT (like MetaState), but K kept small first for speed.

---

## 5. Evaluation = the contribution

Primary (the claim): **at matched accuracy, fewer denoising forward passes.**
- Report `tokens_per_forward` and total decoder_forward_passes, base vs +LRP, on
  gsm8k / math500, seed-fixed.
- Pareto curve: accuracy vs avg denoising steps. LRP should dominate base.
Secondary: accuracy at a FIXED small step budget (e.g. 16 vs 48 steps) — does LRP
recover base-48 accuracy at 24 steps?

---

## 5b. Verified constants (from G0 introspection, 2026-06-25)

- Decoder canvas hidden shape per forward: **[B, 256, 2816]** (canvas_len=256,
  hidden_size=**2816**), bf16. Hook on `model.model.decoder.norm` captures it.
- `forward(self_conditioning_logits=..., decoder_input_ids=...)` both present →
  injection channels confirmed. `lm_head` is a separate call after
  `last_hidden_state` → a decode-free rehearsal forward is feasible (skip lm_head).
- So `LatentRehearsalPlanner(hidden_size=2816, vocab_size=<text_config.vocab_size>)`.

## 5c. Training constraint (verified 2026-06-25)

- `generate()` is decorated `@torch.no_grad()` → CANNOT train through it.
- Therefore training uses a **manual denoising unroll** that calls `model.forward`
  (NOT generate) with grad ON, injecting the planner each step and computing CE on
  the answer positions — exactly MetaState's K-step unroll. Backbone params frozen
  (requires_grad_(False)); only the planner's params get gradients. The frozen
  forward still backprops to the planner inputs (hidden) fine.
- This model has NO [MASK] token: the canvas is initialised with random vocab
  tokens (`initialize_canvas` = torch.randint(0, vocab_size=262144)). Rehearsal /
  training canvases must use random init, not a mask id (mask_token_id is None).
- Inference uses generate() with a planner-produced `self_conditioning_logits`
  warm start (and/or mid-loop injection via a LogitsProcessor we already support).

## 6. Risk gates (test in order; stop if a gate fails)

- **G0 (feasibility)**: can we run a forward through `decoder_forward` WITHOUT the
  sample/commit, and feed something back via `self_conditioning_logits`, inside a
  custom generate wrapper? -> prototype a no-op rehearsal that reproduces base.
- **G1 (signal)**: does injecting even a FIXED averaged plan_state change step count
  at equal accuracy at all? If a hand-crafted rehearsal does nothing, training won't
  save it.
- **G2 (training)**: does a tiny trained Planner beat base on the accuracy-vs-steps
  Pareto on held-out items (not just the tuning slice — our recurring failure mode)?
