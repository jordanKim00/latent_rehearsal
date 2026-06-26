#!/usr/bin/env python
"""G1 gate: does an UNTRAINED rehearsal warm-start move tokens_per_forward?

We do NOT fork generate(). Instead we exploit that generate() pops a user-supplied
`self_conditioning_logits` (and optional `decoder_input_ids` canvas) as the warm
start of its denoising loop (verified in source). The rehearsal:

  1. Build the same prompt encoding generate() would.
  2. Initialise an all-[MASK] canvas (sampler.initialize_canvas).
  3. Run R decode-free forwards on that masked canvas, each time feeding the
     PREVIOUS forward's logits back as self_conditioning_logits (Coconut-style
     recycling). NO sampling, NO commit — canvas stays masked.
  4. Take the final self_conditioning_logits as a warm start and pass it to
     generate(). Compare acc and tokens_per_forward vs base (R=0).

This is the untrained / identity version of the planner: if even this fixed
rehearsal shifts tokens_per_forward at matched acc, a trained planner has signal.
If it does nothing for any R, the warm-start lever is inert and we must inject
deeper (mid-loop) instead — important to learn cheaply now.

Run inside moe-dlm:
    scripts/dlm/drun_dlm.sh python scripts/dlm/g1_rehearsal.py --n 40 --Rs 0 1 2 4
"""
from __future__ import annotations

import argparse
import json
import re

import torch
from transformers import AutoProcessor, DiffusionGemmaForBlockDiffusion

from trace_denoise import build_device_map, DEFAULT_MODEL

ANS = re.compile(r"-?\d[\d,]*")


def pred(t):
    n = ANS.findall(str(t).replace(",", "")); return n[-1] if n else None
def gold_of(a):
    n = ANS.findall(str(a).replace(",", "")); return n[-1] if n else str(a)


def encode(proc, model, q):
    msgs = [{"role": "system", "content": "<|think|>"}, {"role": "user", "content": q}]
    return proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                    return_dict=True, return_tensors="pt").to(model.device)


@torch.no_grad()
def rehearse_warmstart(model, enc, R, canvas_len=256, seed=42):
    """Run R decode-free forwards on a RANDOM canvas (this model has no [MASK]; the
    sampler initialises the canvas with random vocab tokens — verified in source:
    initialize_canvas uses torch.randint(0, vocab_size)). Each forward recycles the
    PREVIOUS logits as self_conditioning (Coconut-style), NO sampling/commit.
    Returns (None, warm_self_cond_logits): we hand back only the self_conditioning
    warm start and let generate() build its own canvas, so we don't desync the
    sampler's internal canvas. R==0 -> (None, None).
    """
    if R <= 0:
        return None, None
    try:
        vocab = model.config.text_config.vocab_size
        B = enc["input_ids"].shape[0]
        device = model.device
        # match generate's random-canvas initialisation under the same seed
        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
        canvas = torch.randint(0, vocab, (B, canvas_len), device=device)
        self_cond = None
        for _ in range(R):
            out = model.forward(
                input_ids=enc["input_ids"],
                attention_mask=enc.get("attention_mask"),
                decoder_input_ids=canvas,
                self_conditioning_logits=self_cond,
            )
            self_cond = out.logits.to(model.model.decoder.embed_tokens.weight.dtype)
        # return only the conditioning warm start; let generate make its canvas
        return None, self_cond
    except Exception as e:
        print(f"[rehearse] fallback (no warm start): {type(e).__name__}: {e}", flush=True)
        return None, None


@torch.no_grad()
def gen(model, proc, tok, enc, seed, warm_self_cond=None, warm_canvas=None):
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    kw = {}
    if warm_self_cond is not None:
        kw["self_conditioning_logits"] = warm_self_cond
    if warm_canvas is not None:
        kw["decoder_input_ids"] = warm_canvas
    out = model.generate(**enc, max_new_tokens=512, max_denoising_steps=48,
                         t_max=0.8, t_min=0.4, **kw)
    seq = out.sequences if hasattr(out, "sequences") else out
    tpf = getattr(out, "tokens_per_forward", None)
    text = tok.decode(seq[0].tolist(), skip_special_tokens=True)
    return text, (float(tpf.float().mean()) if tpf is not None else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--Rs", nargs="+", type=int, default=[0, 1, 2, 4])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="outputs/dlm/g1_rehearsal.json")
    args = ap.parse_args()

    data = [json.loads(l) for l in open("data/eval/gsm8k.jsonl")][: args.n]
    print(f"[load] {DEFAULT_MODEL}", flush=True)
    proc = AutoProcessor.from_pretrained(DEFAULT_MODEL)
    cfg = DiffusionGemmaForBlockDiffusion.config_class.from_pretrained(DEFAULT_MODEL)
    dm = build_device_map(cfg.text_config.num_hidden_layers, max(1, torch.cuda.device_count()))
    model = DiffusionGemmaForBlockDiffusion.from_pretrained(
        DEFAULT_MODEL, dtype=torch.bfloat16, device_map=dm, local_files_only=True).eval()
    tok = getattr(proc, "tokenizer", proc)
    model._tok = tok

    # report mask token discovery
    mask_id = getattr(model.config, "mask_token_id", None) or \
        getattr(model.config.text_config, "mask_token_id", None)
    print(f"[info] mask_token_id={mask_id}", flush=True)

    results = {"n": len(data), "configs": {}}
    for R in args.Rs:
        correct = 0
        tpfs = []
        warm_used = 0
        for i, ex in enumerate(data):
            enc = encode(proc, model, ex["question"])
            wc, wsc = rehearse_warmstart(model, enc, R)
            if wsc is not None:
                warm_used += 1
            text, tpf = gen(model, proc, tok, enc, args.seed, warm_self_cond=wsc, warm_canvas=wc)
            correct += (pred(text) == gold_of(ex["answer"]))
            if tpf is not None:
                tpfs.append(tpf)
            if (i + 1) % 10 == 0:
                print(f"  R={R} {i+1}/{len(data)} acc={correct/(i+1):.3f}", flush=True)
        acc = correct / len(data)
        avg_tpf = sum(tpfs) / len(tpfs) if tpfs else None
        results["configs"][f"R{R}"] = {
            "acc": acc, "avg_tokens_per_forward": avg_tpf, "warm_used": warm_used}
        print(f"[R={R}] acc={acc:.4f} tpf={avg_tpf:.3f} warm_used={warm_used}/{len(data)}", flush=True)
        json.dump(results, open(args.out, "w"), indent=2)

    base = results["configs"].get("R0", {})
    print("\n=== G1 SUMMARY (vs R0 base) ===")
    for k, v in results["configs"].items():
        dtpf = (v["avg_tokens_per_forward"] - base.get("avg_tokens_per_forward", 0)) \
            if v.get("avg_tokens_per_forward") and base.get("avg_tokens_per_forward") else 0
        dacc = (v["acc"] - base.get("acc", 0)) * 100
        print(f"  {k}: acc={v['acc']:.4f} (Δ{dacc:+.2f}pp)  tpf={v['avg_tokens_per_forward']:.3f} (Δ{dtpf:+.3f})")
    print(f"\nwrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
