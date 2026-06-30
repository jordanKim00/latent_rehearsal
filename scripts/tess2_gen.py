"""TESS-2 (simplex diffusion, Mistral-7B) generation + latent REHEARSAL warm-start.

TESS-2 HAS a self-conditioning channel (config.self_condition='logits_mean'): each
denoising step feeds the previous step's logits back via `previous_pred`, which the
forward() mixes into the input embedding (mix_values_based_on_self_condition). This is
the SAME structure DiffusionGemma has — so our rehearsal (recycle logits into the
self-conditioning channel for R decode-free passes, then warm-start the real sampling)
transfers DIRECTLY, unlike LLaDA (no self-cond → had to hard-commit canvas → negative).
  [[llada-rehearsal-gsm8k-negative]]

We reuse the sdlm model + scheduler but reimplement the sampling loop (faithfully copying
sdlm/pipelines/simplex_ddpm.py's __call__) so we can (a) avoid the heavy metrics/mauve
import chain, and (b) insert the R-step rehearsal warm-start cleanly. Helper fns
(sample_logits, logits_projection, convert_to_simplex, self_condition_preds) are copied
verbatim from sdlm to keep behavior identical.

Run (inside moe-dlm, after pip-installing sdlm deps via the wrapper):
  scripts/drun_tess2.sh python scripts/tess2_gen.py --n 10 --R 4
"""
from __future__ import annotations
import argparse, json, os, re, sys
import torch
import torch.nn.functional as F

# --- transformers 5.12 compat shim for diffusers 0.32.2 (removed FLAX/TF weight names) ---
import transformers.utils as _tu
for _n in ["FLAX_WEIGHTS_NAME", "TF_WEIGHTS_NAME", "TF2_WEIGHTS_NAME"]:
    if not hasattr(_tu, _n):
        setattr(_tu, _n, "model.placeholder")

sys.path.insert(0, "/work/external/tess-2")
from sdlm.models.mistral.modeling_mistral import MistralForDiffusionLM       # noqa: E402
from sdlm.models.mistral.configuration_mistral import MistralDiffusionConfig  # noqa: E402
from sdlm.schedulers.scheduling_simplex_ddpm import TokenWiseSimplexDDPMScheduler  # noqa: E402
from transformers import AutoTokenizer                                        # noqa: E402

MODEL = "/work/models/tess2-v0.1"
ANS = re.compile(r"-?\d[\d,]*\.?\d*")


def pred_num(t):
    n = ANS.findall(str(t).replace(",", "")); return n[-1].rstrip(".") if n else None
def gold_of(a):
    n = ANS.findall(str(a).replace(",", "")); return n[-1].rstrip(".") if n else str(a)


# ---- helpers copied verbatim from sdlm (avoid metrics import chain) ----
def convert_to_simplex(token_ids, simplex_value, vocab_size):
    return 2 * simplex_value * F.one_hot(token_ids, vocab_size) - simplex_value


def sample_logits(sampling_type, logits, top_p, temperature):
    if sampling_type == "top_p":
        logits = logits / temperature
        probs = F.softmax(logits, dim=-1)
        if top_p is not None:
            sorted_probs, sorted_indices = torch.sort(probs, dim=-1, descending=True)
            cumsum_probs = torch.cumsum(sorted_probs, dim=-1)
            sorted_indices_to_keep = cumsum_probs < top_p
            sorted_indices_to_keep[..., 1:] = sorted_indices_to_keep[..., :-1].clone()
            sorted_indices_to_keep[..., 0] = 1
            indices_to_keep = sorted_indices_to_keep.scatter(
                dim=2, index=sorted_indices, src=sorted_indices_to_keep)
            filtered_logits = logits.masked_fill(indices_to_keep == 0, -float("Inf"))
            token_ids = torch.distributions.categorical.Categorical(
                logits=filtered_logits).sample()
        else:
            token_ids = torch.distributions.categorical.Categorical(logits=logits).sample()
    else:  # argmax / greedy
        token_ids = torch.argmax(logits, dim=-1)
    return token_ids


def logits_projection(logits, sampling_type, top_p, simplex_value, temperature):
    token_ids = sample_logits(sampling_type, logits, top_p, temperature)
    return convert_to_simplex(token_ids, simplex_value, vocab_size=logits.shape[2])


def self_condition_preds(self_condition, logits, logits_projection_fct=None):
    if self_condition in ["logits", "logits_addition", "logits_mean", "logits_max",
                          "logits_multiply"]:
        return logits.detach()
    if self_condition in ["logits_with_projection", "logits_with_projection_addition"]:
        return logits_projection_fct(logits.detach())
    raise NotImplementedError(self_condition)


def scale(inputs, scale_value):
    return inputs / scale_value


# ---- generation (faithful sdlm simplex_ddpm.__call__ + REHEARSAL warm-start) ----
@torch.no_grad()
def generate(model, tok, scheduler, prompt, gen_length=200, simplex_value=5.0,
             top_p=0.99, temperature=1.0, sampling_type="top_p", R=0, device="cuda:0"):
    # build input_ids = [prompt] + [pad placeholders for gen region]; span_mask True on gen
    pid = tok(prompt, return_tensors="pt").input_ids.to(device)
    plen = pid.shape[1]
    seq_len = plen + gen_length
    input_ids = torch.full((1, seq_len), tok.pad_token_id, dtype=torch.long, device=device)
    input_ids[:, :plen] = pid
    span_mask = torch.zeros((1, seq_len), dtype=torch.bool, device=device)
    span_mask[:, plen:] = True  # gen region

    vocab = model.config.vocab_size
    shape = (1, seq_len, vocab)
    dt = model.dtype  # match model (bf16) so vocab_to_hidden_dim_embed F.linear dtypes agree
    proj = lambda x: logits_projection(x, sampling_type, top_p, simplex_value, temperature)

    simplex = simplex_value * torch.randn(shape, device=device, dtype=dt)
    previous_pred = None
    if model.config.self_condition is not None:
        previous_pred = torch.zeros(shape, device=device, dtype=dt)

    timesteps = scheduler.timesteps

    # ---- REHEARSAL: R decode-free passes at the FIRST timestep, recycling logits into
    # previous_pred (the self-conditioning channel) so the real loop starts warm. This is
    # the exact analog of our DiffusionGemma rehearsal, now on TESS-2's self_condition. ----
    if R > 0 and model.config.self_condition is not None:
        t0 = timesteps[0]
        t0s = scale(torch.tensor([t0], device=device).expand(1, seq_len), len(scheduler))
        for _ in range(R):
            out = model(input_ids=input_ids, span_mask=span_mask, simplex=simplex,
                        timesteps=t0s, previous_pred=previous_pred, reduce_loss="none")
            previous_pred = self_condition_preds(model.config.self_condition,
                                                 out.logits, proj)

    # ---- main denoising loop (sdlm simplex_ddpm.__call__) ----
    for t in timesteps:
        t_exp = torch.tensor([t], device=device).expand(1, seq_len)
        t_scaled = scale(t_exp, len(scheduler))
        out = model(input_ids=input_ids, span_mask=span_mask, simplex=simplex,
                    timesteps=t_scaled, previous_pred=previous_pred
                    if model.config.self_condition else None, reduce_loss="none")
        logits = out.logits
        if model.config.self_condition is not None:
            previous_pred = self_condition_preds(model.config.self_condition, logits, proj)
        projected = proj(logits)
        noise = simplex_value * torch.randn(shape, device=device, dtype=dt)
        prev_t = t_exp - 1
        simplex = scheduler.step(projected, t_exp, prev_t, noise).prev_sample

    final_logits = out.logits
    tokens = final_logits.argmax(-1)[0]
    gen = tokens[plen:].tolist()
    return tok.decode(gen, skip_special_tokens=True)


def load(steps, device="cuda:0", dtype=torch.float32):
    # sdlm's forward hardcodes timesteps.float() and assumes a single global dtype; loading
    # in fp32 keeps timestep_embed + inputs_embeds dtypes consistent (bf16 caused a
    # float-vs-bf16 mismatch in timestep_embed). fp32 Mistral-7B ≈ 28GB → won't fit one
    # 24GB GPU, so shard across GPUs with a simple even layer split (sdlm wraps a standard
    # MistralModel as .model, so the usual layer device_map works).
    cfg = MistralDiffusionConfig.from_pretrained(MODEL)
    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token_id is None:
        tok.pad_token_id = cfg.pad_token_id
    ngpu = torch.cuda.device_count()
    if dtype == torch.float32 and ngpu > 1:
        n_layers = cfg.num_hidden_layers
        dm = {}
        # vocab_to_hidden_dim_embed is a METHOD (reuses model.embed_tokens), not a module.
        for k in ("model.embed_tokens", "model.norm", "model.rotary_emb",
                  "lm_head", "timestep_embed"):
            dm[k] = 0
        for i in range(n_layers):
            dm[f"model.layers.{i}"] = i * ngpu // n_layers
        model = MistralForDiffusionLM.from_pretrained(MODEL, config=cfg, dtype=dtype,
                                                      device_map=dm).eval()
    else:
        model = MistralForDiffusionLM.from_pretrained(MODEL, config=cfg,
                                                      dtype=dtype).to(device).eval()
    scheduler = TokenWiseSimplexDDPMScheduler(
        num_train_timesteps=steps, beta_schedule="squaredcos_improved_ddpm",
        simplex_value=5.0, clip_sample=False, device=torch.device(device))
    return tok, model, scheduler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--R", type=int, default=4)
    ap.add_argument("--steps", type=int, default=100, help="num inference diffusion steps")
    ap.add_argument("--gen_length", type=int, default=200)
    ap.add_argument("--dataset", default="gsm8k")
    args = ap.parse_args()

    print(f"[load] {MODEL} steps={args.steps}", flush=True)
    tok, model, scheduler = load(args.steps)
    print(f"[cfg] self_condition={model.config.self_condition}", flush=True)
    data = [json.loads(l) for l in open(f"data/eval/{args.dataset}.jsonl")][: args.n]
    print(f"[gen] {len(data)} items, base vs R={args.R}", flush=True)
    bc = rc = 0
    for i, ex in enumerate(data):
        q = ex.get("question") or ex.get("problem")
        prompt = f"{q}\nAnswer:"
        gold = gold_of(ex["answer"])
        bt = generate(model, tok, scheduler, prompt, args.gen_length, R=0)
        rt = generate(model, tok, scheduler, prompt, args.gen_length, R=args.R)
        b_ok = (pred_num(bt) == gold); r_ok = (pred_num(rt) == gold)
        bc += b_ok; rc += r_ok
        print(f"  {i+1}/{len(data)} gold={gold} base={pred_num(bt)}({b_ok}) "
              f"R{args.R}={pred_num(rt)}({r_ok})", flush=True)
    print(f"\n[result] base={bc}/{len(data)}  R={args.R}={rc}/{len(data)}", flush=True)


if __name__ == "__main__":
    main()
