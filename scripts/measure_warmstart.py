#!/usr/bin/env python
"""Mechanism probe v3 — the CONTROLLED A/B at the single point of difference.

base and ours are identical EXCEPT step-0 self_conditioning: base=∅, ours=s^{(R)}.
So measure exactly that, per-slot, on the SAME canvas (no whole-canvas pooling):

  same random canvas x0  →
     A) forward(x0, self_cond=∅)        = base step-0 logits z_A   [L, V]
     B) forward(x0, self_cond=s^{(R)})  = ours step-0 logits z_B   [L, V]
  per slot i:  Δtop1 = (argmax z_A[i] != argmax z_B[i])     (did the warm-start change it?)
               conf_A[i], conf_B[i]                          (max prob)
               for the slots that END UP holding the answer/structure in the FINAL
               generation, does B raise the correct token's logit vs A?

We also locate, in the base FINAL output, where the answer/structure tokens are, and ask:
does the warm-start specifically lift those positions at step 0?

This isolates "what does s^{(R)} inject that ∅ doesn't" — the only causal difference.

Run inside moe-dlm:
    scripts/drun_dlm.sh python scripts/measure_warmstart.py
"""
from __future__ import annotations
import json, re
import torch
import torch.nn.functional as F
from transformers import AutoProcessor, DiffusionGemmaForBlockDiffusion
from trace_denoise import build_device_map, DEFAULT_MODEL

ANS = re.compile(r"-?\d[\d,]*")
def pred_num(t):
    n = ANS.findall(str(t).replace(",", "")); return n[-1] if n else None

CASES = [
    "The sum of the first $N$ positive odd numbers is 121",  # base 64 -> R4 11
    "How many positive whole-number divisors does 196",       # base 196 -> R4 9
    "The set of points $(x,y,z)$ that satisfy\n\\[2x = 3y = -z",  # base 9 -> R4 90
    "What is the positive square root of the product",
    "If $2^8=4^x$",
    "The arithmetic mean of 7, 2",
]


def encode(proc, model, q):
    msgs = [{"role": "system", "content": "<|think|>"}, {"role": "user", "content": q}]
    return proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                    return_dict=True, return_tensors="pt").to(model.device)


@torch.no_grad()
def warm_start(model, enc, R, vocab, dtype, seed, cl=256):
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    canvas = torch.randint(0, vocab, (1, cl), device=model.device); sc = None
    for _ in range(R):
        out = model.forward(input_ids=enc["input_ids"], attention_mask=enc.get("attention_mask"),
                            decoder_input_ids=canvas, self_conditioning_logits=sc)
        sc = out.logits.to(dtype)
    return canvas, sc          # the canvas used for rehearsal + the warm-start logits


@torch.no_grad()
def step0_logits(model, enc, canvas, self_cond):
    out = model.forward(input_ids=enc["input_ids"], attention_mask=enc.get("attention_mask"),
                        decoder_input_ids=canvas, self_conditioning_logits=self_cond)
    return out.logits[0].float()    # [L, V]


@torch.no_grad()
def gen_final(model, proc, tok, enc, seed, warm):
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    kw = {"self_conditioning_logits": warm} if warm is not None else {}
    o = model.generate(**enc, max_new_tokens=512, max_denoising_steps=48, t_max=0.8, t_min=0.4, **kw)
    seq = o.sequences if hasattr(o, "sequences") else o
    return tok.decode(seq[0].tolist(), skip_special_tokens=True)


def main():
    proc = AutoProcessor.from_pretrained(DEFAULT_MODEL)
    cfg = DiffusionGemmaForBlockDiffusion.config_class.from_pretrained(DEFAULT_MODEL)
    dm = build_device_map(cfg.text_config.num_hidden_layers, max(1, torch.cuda.device_count()))
    model = DiffusionGemmaForBlockDiffusion.from_pretrained(
        DEFAULT_MODEL, dtype=torch.bfloat16, device_map=dm, local_files_only=True).eval()
    tok = getattr(proc, "tokenizer", proc)
    vocab = cfg.text_config.vocab_size; dtype = model.model.decoder.embed_tokens.weight.dtype
    data = [json.loads(l) for l in open("data/eval/math500.jsonl")][:200]

    rows = []
    for prefix in CASES:
        ex = next((e for e in data if (e.get("question") or e.get("problem")).startswith(prefix[:40])), None)
        if ex is None: continue
        q = ex.get("question") or ex.get("problem"); gold = str(ex["answer"])
        enc = encode(proc, model, q)
        canvas, sc = warm_start(model, enc, 4, vocab, dtype, 42)
        # controlled A/B at step 0 on the SAME canvas
        zA = step0_logits(model, enc, canvas, None)     # base step-0
        zB = step0_logits(model, enc, canvas, sc)        # ours step-0
        a1 = zA.argmax(-1); b1 = zB.argmax(-1)
        changed = (a1 != b1)
        confA = zA.softmax(-1).max(-1).values
        confB = zB.softmax(-1).max(-1).values
        entA = -(zA.softmax(-1) * zA.log_softmax(-1)).sum(-1)
        entB = -(zB.softmax(-1) * zB.log_softmax(-1)).sum(-1)

        # ours' final answer tokens -> which slots they occupy after generation
        r_final = gen_final(model, proc, tok, enc, 42, sc)
        r_pred = pred_num(r_final)
        # tokens of the correct final number (a few encodings)
        ans_tokset = set()
        for s in ({r_pred, gold} - {None}):
            for tid in tok(" " + str(s), add_special_tokens=False).input_ids:
                ans_tokset.add(tid)
        ans_tokset = torch.tensor(sorted(ans_tokset)) if ans_tokset else None
        # at step 0, does B raise the answer tokens' total logit mass vs A (whole canvas)?
        if ans_tokset is not None and len(ans_tokset):
            massA = zA[:, ans_tokset].max(-1).values.max().item()
            massB = zB[:, ans_tokset].max(-1).values.max().item()
        else:
            massA = massB = 0.0

        rows.append({"q": q[:60], "gold": gold, "r_pred": r_pred,
                     "frac_changed": float(changed.float().mean()),
                     "confA": float(confA.mean()), "confB": float(confB.mean()),
                     "entA": float(entA.mean()), "entB": float(entB.mean()),
                     "ans_logit_A": massA, "ans_logit_B": massB})
        print("=" * 70)
        print(f"Q: {q[:55]}  gold={gold}  R4→{r_pred}")
        print(f"  step-0 slots CHANGED by warm-start: {changed.float().mean()*100:.1f}%")
        print(f"  step-0 mean confidence:  base(∅) {confA.mean():.3f}  ->  ours {confB.mean():.3f}  "
              f"(Δ{confB.mean()-confA.mean():+.3f})")
        print(f"  step-0 mean entropy:     base(∅) {entA.mean():.2f}   ->  ours {entB.mean():.2f}   "
              f"(Δ{entB.mean()-entA.mean():+.2f})")
        print(f"  best-slot answer-token logit @step0:  base {massA:.1f}  ->  ours {massB:.1f}  "
              f"(Δ{massB-massA:+.1f})")

    json.dump(rows, open("outputs/dlm/warmstart_ab.json", "w"), indent=2)
    # aggregate
    n = len(rows)
    print("\n=== AGGREGATE (n=%d) ===" % n)
    print(f"  mean %% slots changed by warm-start: {sum(r['frac_changed'] for r in rows)/n*100:.1f}%")
    print(f"  mean Δconfidence (ours-base):        {sum(r['confB']-r['confA'] for r in rows)/n:+.3f}")
    print(f"  mean Δentropy:                       {sum(r['entB']-r['entA'] for r in rows)/n:+.2f}")
    print(f"  mean Δ answer-token logit @step0:    {sum(r['ans_logit_B']-r['ans_logit_A'] for r in rows)/n:+.1f}")
    print("wrote outputs/dlm/warmstart_ab.json")


if __name__ == "__main__":
    main()
