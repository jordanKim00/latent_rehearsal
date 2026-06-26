# Latent Rehearsal — the method, mathematically

## 0. Setup: what a block-diffusion LM does

DiffusionGemma generates a block of `L=256` tokens on a **canvas** by iterative
denoising. Let the canvas at denoising step `t` be `x_t ∈ V^L` (V = vocab, |V|=262144).
The decoder is a frozen function

    h_t = f_θ(x_t, c, s_t) ∈ R^{L×d},   d = 2816          (decoder hidden, pre-lm_head)
    z_t = W_lm · h_t ∈ R^{L×|V|}                           (logits)

where `c` is the encoded prompt (in the KV cache) and `s_t` is the **self-conditioning**
signal carried from the previous step (`s_t = z_{t-1}`, fed back as an extra input).
A denoising step then samples and commits a subset of positions:

    x_{t-1} = renoise( accept( x_t, sample(z_t) ) )

`accept(·)` keeps the lowest-entropy positions (an EntropyBound rule); `renoise(·)`
re-randomizes the rest. Generation runs `t = T … 1`; it stops early when the canvas
stabilizes. Cost is dominated by the number of **decode forwards** (each forward =
one `f_θ` + the `W_lm` projection over 262k vocab + sampling).

**The Information-Island problem (Xia et al., MetaState).** Between steps, only the
discrete `x_t` (and `s_t = z_{t-1}`) survive; the rich continuous `h_t` is discarded.
So every step re-derives global structure from a sparse token canvas.

---

## 1. Two distinct mechanisms — name them precisely

A reviewer correctly flagged that our UNTRAINED method is NOT latent recurrence: it
recycles **vocab logits**, not a hidden/memory state. We separate two things.

### 1a. What the UNTRAINED method actually is: soft-token self-conditioning iteration
Before committing tokens, run `R` extra forwards that recycle the model's own LOGITS
through the existing self-conditioning port (no sampling, no commit):

    s^{(0)} = ∅
    for r = 1 … R:                       (canvas stays the random init x_init)
        h^{(r)} = f_θ(x_init, c, s^{(r-1)})         ∈ R^{L×d}
        s^{(r)} = W_lm · h^{(r)}  ∈ R^{L×|V|}        (recycled LOGITS, fed back as s)

NOTE: `s^{(r)}` lives in **vocab logit space `R^{L×|V|}`**, and the model ingests it via
its self-conditioning input (a softmax-weighted embedding of those logits). So each
iteration goes hidden → **vocab** → back in. This is **soft-token self-conditioning
iterated R times**, NOT hidden-space latent recurrence. Calling it "latent rehearsal"
overclaims; the honest name is **iterated self-conditioning** (a Picard-STYLE refinement
of the soft-token canvas). Then generation is warm-started with `s^{(R)}`.

### 1b. The TRAINED version IS proper latent rehearsal (the reviewer's correct form)
To actually rehearse in latent space, keep a hidden/memory state `S^{(r)} ∈ R^{M×d}` and
NEVER pass through vocab during the loop — project to vocab only at the very end:

    H^{(r)}   = F_θ( x_init, c, t ; Inject(S^{(r)}) )          (hidden, d=2816)
    S^{(r+1)} = (1−α_r)·S^{(r)} + α_r · U_φ( S^{(r)}, Pool(H^{(r)}), t )   (gated update)
    ...repeat R times...
    p(x_{t-1} | x_t, c, S^{(R)}) = Softmax( W_lm · H^{(R)} )   (vocab ONLY here)

`U_φ` is the small updater (cross-attn + GRU, src/latent_rehearsal.py); `α_r` is a gate
keeping the state from exploding. **This separates the two paths the untrained version
conflates: hidden→memory→hidden (rehearsal) vs hidden→W_lm→logits (commit).** This is the
true diffusion analog of Coconut's continuous thought (Coconut feeds the AR hidden state
back; here `S` recurs in hidden space, vocab only at commit), and unlike MetaState's
passive working memory it is a *prospective* planner.

### 1c. Status / honesty
All FULL-EVAL numbers below are for the UNTRAINED §1a (iterated self-conditioning). The
TRAINED §1b planner is built but its first run failed (train/inference mismatch) and is
not yet a win — so the current empirical contribution is the §1a soft-token iteration,
described honestly as such.

---

## 2. The trainable version (planner)

Replace the bare recycle with a small trainable controller `g_φ` (87M params; backbone
frozen). It keeps `M` plan slots `S ∈ R^{M×d}` and, each rehearsal step, reads the
hidden, updates the slots, and writes a **hidden-space** delta:

    Read:   C = CrossAttn(query=S, key=val=h^{(r)})           ∈ R^{M×d}
    Update: S ← GRU(S, C)                                      (per-slot)
    Write:  δ = MLP( mean_m S )  ∈ R^{d}                       (zero-init: δ=0 at start)
    Inject: s^{(r)} = W_lm · (h^{(r)} + 1_L ⊗ δ)               (reuse frozen W_lm)

The write is in `R^d` (2816), projected to vocab by the **frozen** `W_lm` — so the
trainable module never holds a 262k×d matrix (that was the 818M→87M / OOM fix). Zero-init
on the last layer makes the planner a no-op at start (a "zero-bridge": augmented = base).

Training (backbone frozen, only `φ`): a `K`-step unroll with CE on the answer tokens.
The current loss denoises a partially-noised gold canvas:

    L(φ) = Σ_{k} CE( softmax(W_lm (h^{(k)}+δ^{(k)}))[ answer ] , y[ answer ] )

---

## 3. Why depth R matters — an inverted-U (our main empirical law)

The iterated map `Φ_t(s) = W_lm · f_θ(x_init, c, s)` is conditioned on the current
canvas `x_t`, prompt `c`, timestep `t`. Its limit `s*` is NOT a "prior" `p(S|c)` — it is
a **conditional equilibrium state** `s_t* ≈ Φ_t(s_t*; x_t, c, t)` (depends on the canvas,
not the prompt alone; our loop starts from a random canvas = the reviewer's per-canvas
"case B"). We do NOT claim a true Picard iteration (a Transformer map need not be
contractive); only a **Picard-STYLE fixed-point refinement**, and we TEST it by measuring
`Δ_r = ‖s^{(r)}−s^{(r-1)}‖ / (‖s^{(r-1)}‖+ε)` (rehearsal_dynamics.py; figR2). Data (n=3,R=6):
- mean confidence rises MONOTONICALLY every item (0.17→0.94, even →0.999) — the loop is
  also a **confidence amplifier** (self-reinforcing overconfidence), not only refinement.
- `Δ_r` is **item-dependent, NOT a clean contraction**: one item shrinks (refines), one
  stays flat, one INCREASES (diverges). So `s` does not reliably reach a stable fixed
  point — for some items the loop is closer to **depth expansion** than convergence.

Accuracy is non-monotone in R (full eval): R=4 best, R=8 worse:
    too small R : equilibrium not formed → hard items under-helped
    optimal  R≈4: enough global structure propagated → biggest accuracy gain
    too large R : confidence over-amplifies → latent COLLAPSES to one rigid mode → wrong
The collapse matches **hyp-B**: wrong answers have cross-seed L15 agreement >0.99 (AUC
0.75). Over-rehearsing manufactures exactly that rigidity (figR2-right = the confidence
runaway). Hence **an optimal, item-dependent depth** → motivation for a learned
adaptive-`R` controller (no fixed `R` is best across difficulty).

### Mechanistic reading (why r=1 and r=4 both help; matches the data)
- **r=1 gain:** the first pass already sets the answer's GLOBAL semantic direction
  (problem type → strategy → answer format → key variables); re-injecting it makes the
  next pass condition on that global hypothesis instead of only the random canvas.
- **r→4 gain:** repeated passes re-propagate global constraints to many positions
  (intent → entities/constraints → subgoal/candidate conclusion → token consistency),
  doing in latent space part of the "re-read partial text, re-settle meaning" work that
  discrete denoising steps would otherwise do — which is WHY decode steps drop: latent
  recurrence substitutes for some mask→token reverse steps (not for free — see §4).

---

## 4. Cost accounting (the honest part)

Each rehearsal forward is a **full** `f_θ` (+ `W_lm`), ≈347 ms — same order as a decode
forward. With `F_base` decode forwards for the base and `F_dec(R)` after warm-start:

    total_base   = F_base
    total_R      = F_dec(R) + R

Measured (gsm8k): `F_base ≈ 11.4`, `F_dec(4) ≈ 8.5`, so `total_4 ≈ 12.5 > 11.4`.
End-to-end **0.71× (41% slower)**. The "−35% decode steps" (higher tokens/forward) is an
**internal convergence** metric, NOT a wall-clock speedup, because the `R` rehearsal
forwards are not free. **So the present method buys accuracy at ~equal-or-more compute,
not speed.**

To convert it into a genuine speedup, a rehearsal forward must be made *cheaper* than a
decode forward — e.g. early-exit a subset of the `N=30` decoder layers during rehearsal
(`f_θ^{(1:ℓ)}`, ℓ<N) and skip `W_lm` (read `h` via a hook; never project to 262k during
rehearsal). Then with adaptive `R` spending *fewer total forwards* on easy items, the
ledger can move back above 1×. That is a separate, explicitly-engineered axis.

---

## 5. One-paragraph summary (honest)

We add `R` decode-free forwards that **iterate the diffusion LM's self-conditioning
channel** (soft-token logits recycled R times) to a per-canvas conditional equilibrium,
then warm-start generation from it. This is NOT yet hidden-space latent recurrence (the
loop passes through vocab each step); the proper latent form (`S^{(r)}` recurring in
hidden space, vocab only at commit) is the TRAINED planner, not yet a win. The untrained
iteration yields a small but **full-held-out, net-positive accuracy gain, largest on hard
math** (MATH-500 +4.0pp, GSM8K +1.0pp), shows an **inverted-U in R** (R≈4 best) that we
trace to a **confidence runaway / latent over-collapse** (figR2, hyp-B AUC 0.75) rather
than to clean fixed-point convergence (Δ_r does not uniformly contract), and — stated
honestly — **costs slightly more compute, not less**, until rehearsal forwards are made
cheaper than decode forwards.
