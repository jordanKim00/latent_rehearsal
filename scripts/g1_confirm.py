#!/usr/bin/env python
"""G1-confirm: paired R=0 vs R=best on a LARGER set + multiple datasets.

G1 (n=40 gsm8k) showed untrained R=1 rehearsal warm-start gives +10pp acc AND
higher tokens_per_forward (fewer decode steps). This confirms it paired (same items,
same seed) at larger n and on math500, reporting fix/break and the step-count win.

Run inside moe-dlm:
    scripts/dlm/drun_dlm.sh python scripts/dlm/g1_confirm.py \
        --dataset gsm8k --n 200 --R 1
    scripts/dlm/drun_dlm.sh python scripts/dlm/g1_confirm.py \
        --dataset math500 --n 200 --R 1
"""
from __future__ import annotations

import argparse
import json
import re

import torch
from transformers import AutoProcessor, DiffusionGemmaForBlockDiffusion

from trace_denoise import build_device_map, DEFAULT_MODEL

ANS = re.compile(r"-?\d[\d,]*")


def pred_num(t):
    n = ANS.findall(str(t).replace(",", "")); return n[-1] if n else None
def gold_num(a):
    n = ANS.findall(str(a).replace(",", "")); return n[-1] if n else str(a)


def boxed_or_num(text, answer):
    """math500 answers are often LaTeX; try \\boxed{...} match first, fall back to
    last-number match (matches our gsm8k convention)."""
    m = re.findall(r"\\boxed\{([^}]*)\}", text)
    pa = m[-1].strip() if m else None
    ga = str(answer).strip()
    if pa is not None and pa == ga:
        return True
    return pred_num(text) == gold_num(answer)


def encode(proc, model, q):
    msgs = [{"role": "system", "content": "<|think|>"}, {"role": "user", "content": q}]
    return proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                    return_dict=True, return_tensors="pt").to(model.device)


@torch.no_grad()
def rehearse(model, enc, R, canvas_len, seed, vocab):
    if R <= 0:
        return None
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    canvas = torch.randint(0, vocab, (enc["input_ids"].shape[0], canvas_len), device=model.device)
    self_cond = None
    for _ in range(R):
        out = model.forward(input_ids=enc["input_ids"], attention_mask=enc.get("attention_mask"),
                            decoder_input_ids=canvas, self_conditioning_logits=self_cond)
        self_cond = out.logits.to(model.model.decoder.embed_tokens.weight.dtype)
    return self_cond


@torch.no_grad()
def gen(model, proc, tok, enc, seed, warm=None):
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    kw = {"self_conditioning_logits": warm} if warm is not None else {}
    out = model.generate(**enc, max_new_tokens=512, max_denoising_steps=48,
                         t_max=0.8, t_min=0.4, **kw)
    seq = out.sequences if hasattr(out, "sequences") else out
    tpf = getattr(out, "tokens_per_forward", None)
    text = tok.decode(seq[0].tolist(), skip_special_tokens=True)
    return text, (float(tpf.float().mean()) if tpf is not None else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="gsm8k")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--R", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = args.out or f"outputs/dlm/g1_confirm_{args.dataset}_R{args.R}.json"

    data = [json.loads(l) for l in open(f"data/eval/{args.dataset}.jsonl")][: args.n]
    is_math = args.dataset == "math500"
    print(f"[load] {DEFAULT_MODEL} dataset={args.dataset} n={len(data)} R={args.R}", flush=True)
    proc = AutoProcessor.from_pretrained(DEFAULT_MODEL)
    cfg = DiffusionGemmaForBlockDiffusion.config_class.from_pretrained(DEFAULT_MODEL)
    dm = build_device_map(cfg.text_config.num_hidden_layers, max(1, torch.cuda.device_count()))
    model = DiffusionGemmaForBlockDiffusion.from_pretrained(
        DEFAULT_MODEL, dtype=torch.bfloat16, device_map=dm, local_files_only=True).eval()
    tok = getattr(proc, "tokenizer", proc)
    vocab = cfg.text_config.vocab_size

    def grade(text, ex):
        if is_math:
            return boxed_or_num(text, ex["answer"])
        return pred_num(text) == gold_num(ex["answer"])

    base_ok, rh_ok = [], []
    base_tpf, rh_tpf = [], []
    fix = brk = 0
    # per-level tracking for math500
    by_level = {}
    for i, ex in enumerate(data):
        q = ex.get("question") or ex.get("problem")
        enc = encode(proc, model, q)
        bt, btpf = gen(model, proc, tok, enc, args.seed, warm=None)
        warm = rehearse(model, enc, args.R, 256, args.seed, vocab)
        rt, rtpf = gen(model, proc, tok, enc, args.seed, warm=warm)
        b_ok = grade(bt, ex); r_ok = grade(rt, ex)
        base_ok.append(b_ok); rh_ok.append(r_ok)
        if btpf: base_tpf.append(btpf)
        if rtpf: rh_tpf.append(rtpf)
        if r_ok and not b_ok: fix += 1
        if not r_ok and b_ok: brk += 1
        if is_math:
            lv = ex.get("level", "?")
            d = by_level.setdefault(lv, [0, 0, 0])  # n, base_c, rh_c
            d[0] += 1; d[1] += b_ok; d[2] += r_ok
        if (i + 1) % 25 == 0:
            ba = sum(base_ok)/len(base_ok); ra = sum(rh_ok)/len(rh_ok)
            print(f"  {i+1}/{len(data)} base={ba:.3f} R{args.R}={ra:.3f} fix={fix} brk={brk}", flush=True)
            # incremental save so a long full-eval never loses progress
            partial = {"dataset": args.dataset, "n_done": i + 1, "n_total": len(data),
                       "R": args.R, "base_acc": ba, "rehearsal_acc": ra,
                       "delta_pp": (ra - ba) * 100, "fix": fix, "break": brk,
                       "net": fix - brk,
                       "base_tpf": (sum(base_tpf)/len(base_tpf) if base_tpf else None),
                       "rehearsal_tpf": (sum(rh_tpf)/len(rh_tpf) if rh_tpf else None)}
            if is_math:
                partial["by_level"] = {str(k): {"n": v[0], "base": v[1]/v[0], "rh": v[2]/v[0]}
                                       for k, v in sorted(by_level.items(), key=lambda x: str(x[0]))}
            json.dump(partial, open(out, "w"), indent=2)

    ba = sum(base_ok)/len(base_ok); ra = sum(rh_ok)/len(rh_ok)
    btpf = sum(base_tpf)/len(base_tpf) if base_tpf else None
    rtpf = sum(rh_tpf)/len(rh_tpf) if rh_tpf else None
    res = {"dataset": args.dataset, "n": len(data), "R": args.R,
           "base_acc": ba, "rehearsal_acc": ra, "delta_pp": (ra-ba)*100,
           "fix": fix, "break": brk, "net": fix-brk,
           "base_tpf": btpf, "rehearsal_tpf": rtpf,
           "tpf_delta": (rtpf-btpf) if (rtpf and btpf) else None}
    if is_math:
        res["by_level"] = {str(k): {"n": v[0], "base": v[1]/v[0], "rh": v[2]/v[0]}
                           for k, v in sorted(by_level.items(), key=lambda x: str(x[0]))}
    json.dump(res, open(out, "w"), indent=2)
    print(f"\n=== G1-CONFIRM {args.dataset} R={args.R} (n={len(data)}) ===")
    print(f"  base acc={ba:.4f} tpf={btpf:.2f}")
    print(f"  R{args.R}  acc={ra:.4f} tpf={rtpf:.2f}  Δacc={(ra-ba)*100:+.2f}pp "
          f"Δtpf={(rtpf-btpf):+.2f}  fix={fix} break={brk} net={fix-brk:+d}")
    if is_math:
        for k, v in res["by_level"].items():
            print(f"    L{k}: n={v['n']} base={v['base']:.3f} R{args.R}={v['rh']:.3f} "
                  f"Δ{(v['rh']-v['base'])*100:+.1f}pp")
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
