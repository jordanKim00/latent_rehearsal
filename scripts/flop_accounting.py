#!/usr/bin/env python
"""FLOP / wall-clock accounting for the rehearsal method.

The eval reported decode-step (tokens_per_forward) reductions, but R rehearsal
forwards are themselves FULL backbone forwards. The honest question: does the method
actually REDUCE end-to-end compute/latency, or does the rehearsal cost cancel the
decode-step savings?

We measure, seed-fixed, on a handful of gsm8k items:
  - t_base   : wall-clock of base generate()
  - t_reh(R) : wall-clock of [R rehearsal forwards] + generate(warm-started)
  - per-forward costs: time of one bare model.forward (rehearsal-style, no sample)
                       vs the average decode step inside generate.
Report the ratio. If t_reh(R=4) >= t_base, the latency claim is dead and the method
is only "compute-neutral, slightly-better-accuracy". If t_reh < t_base, quantify the
real speedup.

Run inside moe-dlm:
    scripts/drun_dlm.sh python scripts/flop_accounting.py --n 20 --R 4
"""
from __future__ import annotations

import argparse
import json
import time

import torch
from transformers import AutoProcessor, DiffusionGemmaForBlockDiffusion

from trace_denoise import build_device_map, DEFAULT_MODEL


def encode(proc, model, q):
    msgs = [{"role": "system", "content": "<|think|>"}, {"role": "user", "content": q}]
    return proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                    return_dict=True, return_tensors="pt").to(model.device)


@torch.no_grad()
def rehearse(model, enc, R, canvas_len, seed, vocab, dtype):
    if R <= 0:
        return None
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    canvas = torch.randint(0, vocab, (enc["input_ids"].shape[0], canvas_len), device=model.device)
    self_cond = None
    for _ in range(R):
        out = model.forward(input_ids=enc["input_ids"], attention_mask=enc.get("attention_mask"),
                            decoder_input_ids=canvas, self_conditioning_logits=self_cond)
        self_cond = out.logits.to(dtype)
    return self_cond


@torch.no_grad()
def gen(model, enc, seed, warm=None):
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    kw = {"self_conditioning_logits": warm} if warm is not None else {}
    out = model.generate(**enc, max_new_tokens=512, max_denoising_steps=48,
                         t_max=0.8, t_min=0.4, **kw)
    fwd = getattr(out, "tokens_per_forward", None)
    seq = out.sequences if hasattr(out, "sequences") else out
    return seq, fwd


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--R", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="outputs/dlm/flop_accounting.json")
    ap.add_argument("--dataset", default="gsm8k",
                    help="gsm8k | ifeval (ifeval has longer prompts/outputs)")
    args = ap.parse_args()

    if args.dataset == "ifeval":
        # IFEval prompts are the instruction text itself (field 'prompt').
        from datasets import load_dataset
        ds = load_dataset("google/IFEval", split="train")
        data = [{"question": ds[i]["prompt"]} for i in range(min(args.n, len(ds)))]
    else:
        data = [json.loads(l) for l in open("data/eval/gsm8k.jsonl")][: args.n]
    print(f"[load] {DEFAULT_MODEL}", flush=True)
    proc = AutoProcessor.from_pretrained(DEFAULT_MODEL)
    cfg = DiffusionGemmaForBlockDiffusion.config_class.from_pretrained(DEFAULT_MODEL)
    dm = build_device_map(cfg.text_config.num_hidden_layers, max(1, torch.cuda.device_count()))
    model = DiffusionGemmaForBlockDiffusion.from_pretrained(
        DEFAULT_MODEL, dtype=torch.bfloat16, device_map=dm, local_files_only=True).eval()
    vocab = cfg.text_config.vocab_size
    dtype = model.model.decoder.embed_tokens.weight.dtype

    # warmup (exclude compile/alloc from timing)
    enc0 = encode(proc, model, data[0]["question"])
    gen(model, enc0, args.seed); sync()

    t_base_l, t_reh_l = [], []
    fwd_base_l, fwd_reh_l = [], []
    t_one_fwd_l = []
    for i, ex in enumerate(data):
        enc = encode(proc, model, ex["question"])
        # time one bare rehearsal-style forward
        sync(); t0 = time.time()
        _ = model.forward(input_ids=enc["input_ids"], attention_mask=enc.get("attention_mask"),
                          decoder_input_ids=torch.randint(0, vocab, (1, 256), device=model.device),
                          self_conditioning_logits=None)
        sync(); t_one_fwd_l.append(time.time() - t0)
        # base end-to-end
        sync(); t0 = time.time()
        _, fb = gen(model, enc, args.seed)
        sync(); t_base_l.append(time.time() - t0)
        if fb is not None: fwd_base_l.append(float(fb.float().mean()))
        # rehearsal + warm-started gen end-to-end
        sync(); t0 = time.time()
        warm = rehearse(model, enc, args.R, 256, args.seed, vocab, dtype)
        _, fr = gen(model, enc, args.seed, warm=warm)
        sync(); t_reh_l.append(time.time() - t0)
        if fr is not None: fwd_reh_l.append(float(fr.float().mean()))
        if (i + 1) % 5 == 0:
            print(f"  {i+1}/{len(data)} t_base={sum(t_base_l)/len(t_base_l):.2f}s "
                  f"t_reh={sum(t_reh_l)/len(t_reh_l):.2f}s", flush=True)

    def avg(x): return sum(x) / len(x) if x else 0.0
    tb, tr, tf = avg(t_base_l), avg(t_reh_l), avg(t_one_fwd_l)
    # decode forwards used (canvas 256 / tokens_per_forward)
    fb_steps = 256 / avg(fwd_base_l) if fwd_base_l else None
    fr_steps = 256 / avg(fwd_reh_l) if fwd_reh_l else None
    res = {
        "n": len(data), "R": args.R,
        "t_base_s": tb, "t_reh_s": tr, "speedup_x": tb / tr if tr else None,
        "t_one_forward_s": tf,
        "base_decode_forwards": fb_steps, "reh_decode_forwards": fr_steps,
        "reh_total_forwards_est": (fr_steps + args.R) if fr_steps else None,
        "base_total_forwards_est": fb_steps,
    }
    json.dump(res, open(args.out, "w"), indent=2)
    print("\n=== FLOP / WALL-CLOCK ACCOUNTING ===")
    print(f"  one bare forward       : {tf*1000:.0f} ms")
    print(f"  base end-to-end        : {tb:.2f} s  (~{fb_steps:.1f} decode forwards)")
    print(f"  rehearsal(R={args.R})+gen   : {tr:.2f} s  (~{fr_steps:.1f} decode + {args.R} rehearsal "
          f"= {fr_steps+args.R:.1f} total forwards)")
    print(f"  END-TO-END SPEEDUP     : {tb/tr:.3f}x  ({'FASTER' if tr<tb else 'SLOWER'})")
    print(f"  forward count: base {fb_steps:.1f} vs reh {fr_steps+args.R:.1f} "
          f"({'fewer' if fr_steps+args.R<fb_steps else 'MORE'})")
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
