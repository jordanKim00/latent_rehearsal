"""LLaDA masked-diffusion generation + latent REHEARSAL adaptation.

LLaDA has NO self_conditioning channel and NO built-in generate(); it's pure masked
diffusion. The standard sampling (official LLaDA code): append gen_length [MASK] after
the prompt, then for `steps` rounds run forward, and unmask the most-confident masked
positions (low-confidence ones stay masked / get remasked).

REHEARSAL ADAPTATION (the warm start lives in the CANVAS, not a self-cond vector):
  base (R=0): start from all-[MASK] and denoise.
  ours (R>0): first run R decode-free forwards on the all-[MASK] canvas, and PRE-UNMASK
    the top-confidence positions (a partial fill). Then denoise from that warmer canvas.
  This is the LLaDA-native analog of feeding s^{(R)} into DiffusionGemma — here the
  "warm start" is the pre-filled canvas.

This module provides base generate + rehearsed generate so we can compare base vs R>0
exactly like g1_confirm/diffgemma. Minimal first version to verify it RUNS.

Run inside moe-dlm:
    scripts/drun_dlm.sh python scripts/llada_gen.py --n 5 --R 4
"""
from __future__ import annotations
import argparse, json, re
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer
import transformers

# LLaDA's vendored modeling_llada.py predates transformers 5.x and lacks the
# `all_tied_weights_keys` attribute that the new loading path (_move_missing_keys_from_
# meta_to_device, infer_auto_device_map) reads. Shim it on PreTrainedModel so the custom
# subclass inherits a benign empty mapping (LLaDA's lm_head/embeddings aren't tied here).
if not hasattr(transformers.PreTrainedModel, "all_tied_weights_keys"):
    transformers.PreTrainedModel.all_tied_weights_keys = property(lambda self: {})

MODEL = "/work/models/LLaDA-8B-Instruct"


def _patch_llada_class(cls):
    """transformers 5.12's loader calls cls.tie_weights(missing_keys=...) and reads
    all_tied_weights_keys; LLaDA's vendored class predates both. Patch the RESOLVED
    dynamic class (the base-class shim doesn't cover the subclass's own tie_weights
    override) so it tolerates the new signature."""
    orig = cls.tie_weights
    def tie_weights(self, *a, **kw):
        try:
            return orig(self)
        except TypeError:
            return None
    cls.tie_weights = tie_weights
    if "all_tied_weights_keys" not in cls.__dict__:
        cls.all_tied_weights_keys = property(lambda self: {})
    return cls
MASK_ID = 126336
ANS = re.compile(r"-?\d[\d,]*")


def pred_num(t):
    n = ANS.findall(str(t).replace(",", "")); return n[-1] if n else None
def gold_of(a):
    n = ANS.findall(str(a).replace(",", "")); return n[-1] if n else str(a)


def add_gumbel_noise(logits, temperature):
    if temperature == 0:
        return logits
    noise = torch.rand_like(logits)
    g = -torch.log(-torch.log(noise + 1e-9) + 1e-9)
    return logits / temperature + g


@torch.no_grad()
def rehearse_canvas(model, prompt_ids, x, R, total_frac=0.25):
    """ITERATIVE warm-start: R decode-free passes, each pre-filling a slice of the most
    confident still-masked positions, so pass r+1 conditions on pass r's fills. Total
    pre-filled ~= total_frac of the gen region. This is the LLaDA-native analog of
    recycling logits into self_conditioning for R rounds (warm start lives in the canvas).
    Only the gen-region (initially masked) slots are ever filled; the prompt is untouched."""
    if R <= 0:
        return x
    gen0 = (x == MASK_ID)                       # gen-region slots (prompt is never masked)
    n_gen = int(gen0.sum().item())
    per_pass = max(1, int(total_frac * n_gen / R))
    for _ in range(R):
        cur_mask = (x == MASK_ID)
        if cur_mask.sum() == 0:
            break
        logits = model(x).logits
        conf, pred = logits.softmax(-1).max(-1)
        conf_m = torch.where(cur_mask, conf, torch.full_like(conf, -1.0))
        k = min(per_pass, int(cur_mask.sum().item()))
        idx = conf_m.view(-1).topk(k).indices
        flat = x.view(-1).clone(); pflat = pred.view(-1)
        flat[idx] = pflat[idx]
        x = flat.view_as(x)
    return x


def _num_transfer_per_step(mask_index, steps):
    """Official LLaDA schedule: split the masked count evenly across `steps`, remainder
    spread over the first steps (so exactly all masks are filled in `steps` rounds)."""
    n = int(mask_index.sum().item())
    base = n // steps
    rem = n % steps
    out = [base] * steps
    for i in range(rem):
        out[i] += 1
    return out


@torch.no_grad()
def generate(model, tok, prompt, gen_length=256, steps=128, block_length=32,
             temperature=0.0, R=0):
    """Faithful official LLaDA recipe: semi-autoregressive BLOCK decoding with
    low-confidence remasking (per ML-GSAI/LLaDA generate.py), so the base is the REAL
    LLaDA. REHEARSAL is the only addition: a canvas warm-start (pre-fill of the most
    confident gen slots) applied BEFORE the block loop. gen_length must be divisible by
    block_length; steps is split evenly per block."""
    msgs = [{"role": "user", "content": prompt}]
    enc = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True,
                                  return_tensors="pt")
    pid = enc["input_ids"] if hasattr(enc, "keys") else enc  # tf5.12 returns BatchEncoding
    pid = pid.to(model.device)
    plen = pid.shape[1]
    x = torch.full((1, plen + gen_length), MASK_ID, dtype=torch.long, device=model.device)
    x[:, :plen] = pid

    # REHEARSAL: warm-start the canvas (only the gen region, prompt untouched)
    if R > 0:
        x = rehearse_canvas(model, pid, x, R)

    assert gen_length % block_length == 0, "gen_length must be divisible by block_length"
    n_blocks = gen_length // block_length
    steps_per_block = max(1, steps // n_blocks)
    for b in range(n_blocks):
        b0 = plen + b * block_length
        b1 = plen + (b + 1) * block_length
        block_mask = (x[:, b0:b1] == MASK_ID)
        sched = _num_transfer_per_step(block_mask, steps_per_block)
        for s in range(steps_per_block):
            cur_mask = (x == MASK_ID)
            if not cur_mask.any():
                break
            logits = model(x).logits
            noised = add_gumbel_noise(logits, temperature)
            x0 = noised.argmax(-1)                              # predicted tokens
            p = logits.softmax(-1)
            x0_conf = torch.gather(p, -1, x0.unsqueeze(-1)).squeeze(-1)
            # only consider masked slots WITHIN the current block
            conf = torch.full_like(x0_conf, -1.0, dtype=torch.float)
            in_block = torch.zeros_like(cur_mask)
            in_block[:, b0:b1] = True
            sel = cur_mask & in_block
            conf = torch.where(sel, x0_conf.float(), torch.full_like(x0_conf, -1.0).float())
            k = sched[s]
            if k <= 0:
                continue
            k = min(k, int(sel.sum().item()))
            if k <= 0:
                continue
            idx = conf.view(-1).topk(k).indices
            flat = x.view(-1).clone(); x0f = x0.view(-1)
            flat[idx] = x0f[idx]
            x = flat.view_as(x)
    out = x[0, plen:].tolist()
    return tok.decode(out, skip_special_tokens=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--R", type=int, default=4)
    ap.add_argument("--steps", type=int, default=128)
    ap.add_argument("--gen_length", type=int, default=256)
    ap.add_argument("--block_length", type=int, default=32)
    ap.add_argument("--dataset", default="gsm8k")
    args = ap.parse_args()

    print(f"[load] {MODEL}", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    # Resolve the dynamic LLaDA class and patch it for transformers 5.12 BEFORE loading.
    from transformers.models.auto.configuration_auto import AutoConfig
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    cfg = AutoConfig.from_pretrained(MODEL, trust_remote_code=True)
    ref = cfg.auto_map["AutoModel"]  # e.g. "modeling_llada.LLaDAModelLM"
    cls = get_class_from_dynamic_module(ref, MODEL)
    _patch_llada_class(cls)
    # LLaDA-8B bf16 (~16GB) fits on one 24GB GPU; single-device load skips the broken
    # infer_auto_device_map path too.
    model = cls.from_pretrained(MODEL, trust_remote_code=True,
                                dtype=torch.bfloat16).to("cuda:0").eval()
    # LLaDA's forward reads config.use_cache, which the vendored config never sets.
    if not hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    data = [json.loads(l) for l in open(f"data/eval/{args.dataset}.jsonl")][: args.n]
    print(f"[gen] {len(data)} items, base vs R={args.R}", flush=True)
    bc = rc = 0
    for i, ex in enumerate(data):
        q = ex.get("question") or ex.get("problem"); gold = gold_of(ex["answer"])
        bt = generate(model, tok, q, args.gen_length, args.steps, args.block_length, 0.0, R=0)
        rt = generate(model, tok, q, args.gen_length, args.steps, args.block_length, 0.0, R=args.R)
        b_ok = (pred_num(bt) == gold); r_ok = (pred_num(rt) == gold)
        bc += b_ok; rc += r_ok
        print(f"  {i+1}/{len(data)} gold={gold} base={pred_num(bt)}({b_ok}) R{args.R}={pred_num(rt)}({r_ok})", flush=True)
    print(f"\n[result] base={bc}/{len(data)}  R={args.R}={rc}/{len(data)}", flush=True)


if __name__ == "__main__":
    main()
