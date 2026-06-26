#!/usr/bin/env python
"""Label each training question with its OPTIMAL rehearsal depth R* (gold-answer based).

The fixed-R sweep proved no single R is best across difficulty (inverted-U). For a
DYNAMIC-R teacher we need, per item, the smallest R whose rehearsal warm-start lets the
base produce the CORRECT answer. We compute that here offline:

  for each question: for R in [0,1,2,4,6]:
     warm = R decode-free rehearsal forwards (untrained, recycling logits)
     ans  = base.generate(warm-start) ; correct = (pred==gold)
  R* = smallest R that is correct (prefer fewer steps; ties→smaller R).
       if none correct, R* = -1 (drop from dynamic-R training).

Saves {question, best_R, per_R_correct} to data/train/bestR_gsm8k.jsonl.
Uses gsm8k BACK slice (train/test separation from the eval front).

Run inside moe-dlm:
    scripts/dlm/drun_dlm.sh python scripts/dlm/make_bestR_labels.py --n 300
"""
from __future__ import annotations
import argparse, json, re
import torch
from transformers import AutoProcessor, DiffusionGemmaForBlockDiffusion
from trace_denoise import build_device_map, DEFAULT_MODEL

ANS = re.compile(r"-?\d[\d,]*")
def pred(t):
    n = ANS.findall(str(t).replace(",", "")); return n[-1] if n else None
def gold_of(a):
    n = ANS.findall(str(a).replace(",", "")); return n[-1] if n else str(a)


@torch.no_grad()
def rehearse(model, enc, R, vocab, dtype, seed, cl=256):
    if R <= 0:
        return None
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    canvas = torch.randint(0, vocab, (1, cl), device=model.device)
    self_cond = None
    for _ in range(R):
        out = model.forward(input_ids=enc["input_ids"], attention_mask=enc.get("attention_mask"),
                            decoder_input_ids=canvas, self_conditioning_logits=self_cond)
        self_cond = out.logits.to(dtype)
    return self_cond


@torch.no_grad()
def gen(model, proc, tok, enc, seed, warm=None):
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    kw = {"self_conditioning_logits": warm} if warm is not None else {}
    o = model.generate(**enc, max_new_tokens=512, max_denoising_steps=48,
                       t_max=0.8, t_min=0.4, **kw)
    seq = o.sequences if hasattr(o, "sequences") else o
    return tok.decode(seq[0].tolist(), skip_special_tokens=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--Rs", nargs="+", type=int, default=[0, 1, 2, 4, 6])
    ap.add_argument("--out", default="data/train/bestR_gsm8k.jsonl")
    args = ap.parse_args()

    rows = [json.loads(l) for l in open("data/eval/gsm8k.jsonl")][-args.n:]
    print(f"[load] {DEFAULT_MODEL}  labelling {len(rows)} items, Rs={args.Rs}", flush=True)
    proc = AutoProcessor.from_pretrained(DEFAULT_MODEL)
    cfg = DiffusionGemmaForBlockDiffusion.config_class.from_pretrained(DEFAULT_MODEL)
    dm = build_device_map(cfg.text_config.num_hidden_layers, max(1, torch.cuda.device_count()))
    model = DiffusionGemmaForBlockDiffusion.from_pretrained(
        DEFAULT_MODEL, dtype=torch.bfloat16, device_map=dm, local_files_only=True).eval()
    tok = getattr(proc, "tokenizer", proc)
    vocab = cfg.text_config.vocab_size
    dtype = model.model.decoder.embed_tokens.weight.dtype

    out = open(args.out, "w")
    from collections import Counter
    dist = Counter()
    for i, ex in enumerate(rows):
        q = ex["question"]; gold = gold_of(ex["answer"])
        msgs = [{"role": "system", "content": "<|think|>"}, {"role": "user", "content": q}]
        enc = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                       return_dict=True, return_tensors="pt").to(model.device)
        per_R = {}
        best = -1
        for R in args.Rs:
            warm = rehearse(model, enc, R, vocab, dtype, args.seed)
            ok = (pred(gen(model, proc, tok, enc, args.seed, warm)) == gold)
            per_R[R] = int(ok)
            if ok and best < 0:
                best = R                                  # smallest correct R
        dist[best] += 1
        out.write(json.dumps({"question": q, "answer": ex["answer"],
                              "best_R": best, "per_R": per_R}) + "\n"); out.flush()
        if (i + 1) % 20 == 0:
            print(f"  {i+1}/{len(rows)}  R*-dist={dict(sorted(dist.items()))}", flush=True)
    out.close()
    print(f"\nR*-distribution: {dict(sorted(dist.items()))}", flush=True)
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
