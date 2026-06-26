#!/usr/bin/env python
"""Capture how rehearsal reshapes the model's INPUT (self-conditioning) before any
token is committed — the diffusion analog of an image-diffusion 'noise → structure'
panel. Produces the data for 4 figures comparing base vs ours.

For a few gsm8k items we run R rehearsal forwards on the initial canvas, recycling
logits into self_conditioning each step (NO sampling/commit), and record per step:
  - conf[r]      : per-position max-softmax prob over the 256 canvas (16x16 heatmap)
  - argmax[r]    : per-position argmax token id (decode to text canvas)
  - s_norm[r]    : ||self_conditioning||  and  ||s^r - s^{r-1}||  (Picard convergence)
  - h15_pool[r]  : mean-pooled L15 hidden (for PCA trajectory)
  - hN_pool[r]   : mean-pooled final (norm) hidden
Base = the r=0 state (no self-conditioning) is the reference 'before' panel.

Run inside moe-dlm:
    scripts/dlm/drun_dlm.sh python scripts/dlm/rehearsal_dynamics.py --n 3 --R 6
Outputs a compact JSON (scalars + small pooled vectors) to outputs/dlm/rehearsal_dyn.json
"""
from __future__ import annotations

import argparse
import json

import torch

from trace_denoise import build_device_map, DEFAULT_MODEL
from transformers import AutoProcessor, DiffusionGemmaForBlockDiffusion


def encode(proc, model, q):
    msgs = [{"role": "system", "content": "<|think|>"}, {"role": "user", "content": q}]
    return proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                    return_dict=True, return_tensors="pt").to(model.device)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--R", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--canvas_len", type=int, default=256)
    ap.add_argument("--out", default="outputs/dlm/rehearsal_dyn.json")
    args = ap.parse_args()

    data = [json.loads(l) for l in open("data/eval/gsm8k.jsonl")][: args.n]
    print(f"[load] {DEFAULT_MODEL}", flush=True)
    proc = AutoProcessor.from_pretrained(DEFAULT_MODEL)
    cfg = DiffusionGemmaForBlockDiffusion.config_class.from_pretrained(DEFAULT_MODEL)
    dm = build_device_map(cfg.text_config.num_hidden_layers, max(1, torch.cuda.device_count()))
    model = DiffusionGemmaForBlockDiffusion.from_pretrained(
        DEFAULT_MODEL, dtype=torch.bfloat16, device_map=dm, local_files_only=True).eval()
    tok = getattr(proc, "tokenizer", proc)
    vocab = cfg.text_config.vocab_size
    dtype = model.model.decoder.embed_tokens.weight.dtype

    # hooks: L15 hidden and final norm hidden
    cap = {}
    hk15 = model.model.decoder.layers[15].register_forward_hook(
        lambda m, i, o: cap.__setitem__("h15", (o[0] if isinstance(o, tuple) else o).detach()))
    hkN = model.model.decoder.norm.register_forward_hook(
        lambda m, i, o: cap.__setitem__("hN", (o[0] if isinstance(o, tuple) else o).detach()))

    items = []
    for idx, ex in enumerate(data):
        enc = encode(proc, model, ex["question"])
        torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
        canvas = torch.randint(0, vocab, (1, args.canvas_len), device=model.device)
        self_cond = None
        prev_s = None
        steps = []
        for r in range(args.R + 1):  # r=0 is the base (no self-conditioning) reference
            out = model.forward(input_ids=enc["input_ids"],
                                attention_mask=enc.get("attention_mask"),
                                decoder_input_ids=canvas, self_conditioning_logits=self_cond)
            logits = out.logits[0].float()                  # [L, vocab]
            probs = torch.softmax(logits, dim=-1)
            conf = probs.max(-1).values                     # [L]
            amax = logits.argmax(-1)                         # [L]
            h15v = cap["h15"][0].float().mean(0)             # [d]
            hNv = cap["hN"][0].float().mean(0)               # [d]
            s = logits                                       # next self-conditioning
            s_norm = float(s.norm())
            d_norm = float((s - prev_s).norm()) if prev_s is not None else 0.0
            # decode a short preview of the argmax canvas (first 40 tokens)
            preview = tok.decode(amax[:40].tolist(), skip_special_tokens=True)
            steps.append({
                "r": r,
                "conf": [round(float(c), 4) for c in conf.tolist()],   # 256 values
                "s_norm": round(s_norm, 2),
                "d_norm": round(d_norm, 2),
                "conf_mean": round(float(conf.mean()), 4),
                "conf_frac_hi": round(float((conf > 0.5).float().mean()), 4),
                "h15_pool": [round(float(x), 4) for x in h15v.tolist()],
                "hN_pool": [round(float(x), 4) for x in hNv.tolist()],
                "preview": preview,
            })
            prev_s = s
            self_cond = s.unsqueeze(0).to(dtype)
        items.append({"idx": idx, "question": ex["question"][:80], "steps": steps})
        print(f"  item {idx+1}/{len(data)} done "
              f"(conf_mean r0={steps[0]['conf_mean']} r{args.R}={steps[-1]['conf_mean']})", flush=True)

    hk15.remove(); hkN.remove()
    json.dump({"R": args.R, "n": len(items), "canvas_len": args.canvas_len, "items": items},
              open(args.out, "w"))
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
