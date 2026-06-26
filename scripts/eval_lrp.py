#!/usr/bin/env python
"""Evaluate a TRAINED LatentRehearsalPlanner vs base and vs fixed-R rehearsal.

The trained planner produces, during R decode-free rehearsal forwards, a hidden-space
delta each step; we project it via the frozen lm_head and accumulate it into a
self_conditioning warm start handed to generate(). Compare to base (R=0) and to the
untrained fixed-R warm start, paired, on gsm8k / math500.

The whole point (G2 gate): does the trained planner beat the best FIXED R on the
accuracy-vs-steps Pareto, especially on the harder levels a fixed R couldn't fix?

Run inside moe-dlm:
    scripts/dlm/drun_dlm.sh python scripts/dlm/eval_lrp.py \
        --dataset gsm8k --n 150 --R 4 --ckpt outputs/dlm/lrp_planner_K4.pt
"""
from __future__ import annotations

import argparse
import json
import re
import sys

import torch
from transformers import AutoProcessor, DiffusionGemmaForBlockDiffusion

sys.path.insert(0, "src")
from latent_rehearsal import LatentRehearsalPlanner  # noqa: E402
from trace_denoise import build_device_map, DEFAULT_MODEL  # noqa: E402

ANS = re.compile(r"-?\d[\d,]*")


def pred_num(t):
    n = ANS.findall(str(t).replace(",", "")); return n[-1] if n else None
def gold_num(a):
    n = ANS.findall(str(a).replace(",", "")); return n[-1] if n else str(a)


def grade(text, ex, is_math):
    if is_math:
        m = re.findall(r"\\boxed\{([^}]*)\}", text)
        if m and m[-1].strip() == str(ex["answer"]).strip():
            return True
    return pred_num(text) == gold_num(ex["answer"])


def encode(proc, model, q):
    msgs = [{"role": "system", "content": "<|think|>"}, {"role": "user", "content": q}]
    return proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                    return_dict=True, return_tensors="pt").to(model.device)


@torch.no_grad()
def rehearse(model, planner, enc, R, canvas_len, seed, vocab, dtype):
    """R decode-free rehearsal forwards. If planner is not None, accumulate its
    hidden-space delta (projected via lm_head) into the self_conditioning warm start;
    else plain logit-recycling (untrained fixed-R)."""
    if R <= 0:
        return None
    B = enc["input_ids"].shape[0]
    cap = {}
    h = model.model.decoder.norm.register_forward_hook(
        lambda m, i, o: cap.__setitem__("h", o[0] if isinstance(o, tuple) else o))
    if planner is not None:
        planner.reset(B, model.device, dtype)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    canvas = torch.randint(0, vocab, (B, canvas_len), device=model.device)
    self_cond = None
    try:
        for _ in range(R):
            out = model.forward(input_ids=enc["input_ids"], attention_mask=enc.get("attention_mask"),
                                decoder_input_ids=canvas, self_conditioning_logits=self_cond)
            if planner is not None:
                delta = planner.step(cap["h"].to(dtype))           # [B,1,hidden]
                cond_hidden = (cap["h"] + delta).to(dtype)
                self_cond = model.lm_head(cond_hidden).to(dtype)
            else:
                self_cond = out.logits.to(dtype)
    finally:
        h.remove()
    return self_cond


@torch.no_grad()
def gen(model, proc, tok, enc, seed, warm=None):
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    kw = {"self_conditioning_logits": warm} if warm is not None else {}
    out = model.generate(**enc, max_new_tokens=512, max_denoising_steps=48,
                         t_max=0.8, t_min=0.4, **kw)
    seq = out.sequences if hasattr(out, "sequences") else out
    tpf = getattr(out, "tokens_per_forward", None)
    return tok.decode(seq[0].tolist(), skip_special_tokens=True), \
        (float(tpf.float().mean()) if tpf is not None else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="gsm8k")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--R", type=int, default=4)
    ap.add_argument("--ckpt", default="outputs/dlm/lrp_planner_K4.pt")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = args.out or f"outputs/dlm/eval_lrp_{args.dataset}_R{args.R}.json"

    data = [json.loads(l) for l in open(f"data/eval/{args.dataset}.jsonl")][: args.n]
    is_math = args.dataset == "math500"
    print(f"[load] {DEFAULT_MODEL} {args.dataset} n={len(data)} R={args.R} ckpt={args.ckpt}", flush=True)
    proc = AutoProcessor.from_pretrained(DEFAULT_MODEL)
    cfg = DiffusionGemmaForBlockDiffusion.config_class.from_pretrained(DEFAULT_MODEL)
    dm = build_device_map(cfg.text_config.num_hidden_layers, max(1, torch.cuda.device_count()))
    model = DiffusionGemmaForBlockDiffusion.from_pretrained(
        DEFAULT_MODEL, dtype=torch.bfloat16, device_map=dm, local_files_only=True).eval()
    tok = getattr(proc, "tokenizer", proc)
    vocab = cfg.text_config.vocab_size
    dtype = model.model.decoder.embed_tokens.weight.dtype

    planner = LatentRehearsalPlanner(hidden_size=cfg.text_config.hidden_size,
                                     vocab_size=vocab, n_slots=8).to(model.device).to(dtype)
    sd = torch.load(args.ckpt, map_location="cpu")
    planner.load_state_dict(sd["planner"]); planner.eval()
    print(f"[planner] loaded {args.ckpt}", flush=True)

    rows = {"base": [], "fixedR": [], "trained": []}
    tpf = {"base": [], "fixedR": [], "trained": []}
    by_level = {}
    for i, ex in enumerate(data):
        q = ex.get("question") or ex.get("problem")
        enc = encode(proc, model, q)
        # base
        bt, btpf = gen(model, proc, tok, enc, args.seed, warm=None)
        b_ok = grade(bt, ex, is_math)
        # untrained fixed-R
        wf = rehearse(model, None, enc, args.R, 256, args.seed, vocab, dtype)
        ft, ftpf = gen(model, proc, tok, enc, args.seed, warm=wf)
        f_ok = grade(ft, ex, is_math)
        # trained planner
        wt = rehearse(model, planner, enc, args.R, 256, args.seed, vocab, dtype)
        tt, ttpf = gen(model, proc, tok, enc, args.seed, warm=wt)
        t_ok = grade(tt, ex, is_math)
        rows["base"].append(b_ok); rows["fixedR"].append(f_ok); rows["trained"].append(t_ok)
        for k, v in (("base", btpf), ("fixedR", ftpf), ("trained", ttpf)):
            if v: tpf[k].append(v)
        if is_math:
            lv = ex.get("level", "?")
            d = by_level.setdefault(str(lv), [0, 0, 0, 0])
            d[0] += 1; d[1] += b_ok; d[2] += f_ok; d[3] += t_ok
        if (i + 1) % 25 == 0:
            print(f"  {i+1}/{len(data)} base={sum(rows['base'])/len(rows['base']):.3f} "
                  f"fixedR={sum(rows['fixedR'])/len(rows['fixedR']):.3f} "
                  f"trained={sum(rows['trained'])/len(rows['trained']):.3f}", flush=True)

    def acc(k): return sum(rows[k]) / len(rows[k])
    def mtpf(k): return sum(tpf[k]) / len(tpf[k]) if tpf[k] else None
    res = {"dataset": args.dataset, "n": len(data), "R": args.R,
           "base_acc": acc("base"), "fixedR_acc": acc("fixedR"), "trained_acc": acc("trained"),
           "base_tpf": mtpf("base"), "fixedR_tpf": mtpf("fixedR"), "trained_tpf": mtpf("trained")}
    if is_math:
        res["by_level"] = {k: {"n": v[0], "base": v[1]/v[0], "fixedR": v[2]/v[0], "trained": v[3]/v[0]}
                           for k, v in sorted(by_level.items(), key=lambda x: str(x[0]))}
    json.dump(res, open(out, "w"), indent=2)
    print(f"\n=== EVAL-LRP {args.dataset} R={args.R} (n={len(data)}) ===")
    print(f"  base    acc={acc('base'):.4f} tpf={mtpf('base'):.2f}")
    print(f"  fixedR  acc={acc('fixedR'):.4f} tpf={mtpf('fixedR'):.2f}  Δ{(acc('fixedR')-acc('base'))*100:+.2f}pp")
    print(f"  TRAINED acc={acc('trained'):.4f} tpf={mtpf('trained'):.2f}  Δ{(acc('trained')-acc('base'))*100:+.2f}pp "
          f"(vs fixedR {(acc('trained')-acc('fixedR'))*100:+.2f}pp)")
    if is_math:
        for k, v in res["by_level"].items():
            print(f"    L{k}: n={v['n']} base={v['base']:.2f} fixedR={v['fixedR']:.2f} trained={v['trained']:.2f}")
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
