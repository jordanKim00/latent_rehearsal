"""Selective Calibrated Opening (SCO) — calibrated warm-start instead of raw sR injection.

Motivation (user analysis, data-backed): raw warm-start `open = sR` couples a GOOD effect
(locks global scaffold fast) with a BAD one (over-collapses → breaks easy/short/high-base
items). Fix: don't inject sR wholesale; inject only the stabilized residual over the cold
start, with an entropy floor.

  cold:      c  = F(prompt, canvas, self_cond=None)          # base trajectory (1 extra fwd)
  rehearsal: s1 = F(prompt, canvas, c); ...; sR = F(.., sR-1)
  RAW (old): open = sR
  SCO (new): open = c + alpha * (sR - c)        # 1. cold-anchored residual
             open = open / tau                  # 3. entropy-preserving (tau > 1)
  alpha=1, tau=1 recovers the raw warm-start exactly.

Optionally base-confidence gating (don't touch positions the base is already sure about):
  --base_gate: scale residual down where cold-start max-prob is high (easy positions).

Sweep alpha/tau on IFEval-style or any data/eval dataset; report fix/break + long/short
buckets (the metrics that matter, since mean acc hides the fix-break trade-off).

Run: scripts/drun_dlm.sh python scripts/calibrated_opening.py \
       --dataset gsm8k --n 100 --R 4 --alpha 0.5 --tau 1.5
"""
from __future__ import annotations
import argparse, json, re, os
import torch
import torch.nn.functional as F
from transformers import AutoProcessor, DiffusionGemmaForBlockDiffusion

import sys
sys.path.insert(0, "scripts")
from trace_denoise import build_device_map, DEFAULT_MODEL

ANS = re.compile(r"-?\d[\d,]*")


def pred_num(t):
    n = ANS.findall(str(t).replace(",", "")); return n[-1] if n else None
def gold_num(a):
    n = ANS.findall(str(a).replace(",", "")); return n[-1] if n else str(a)
def boxed_or_num(text, answer):
    m = re.findall(r"\\boxed\{([^}]*)\}", text)
    pa = m[-1].strip() if m else None
    if pa is not None and pa == str(answer).strip():
        return True
    return pred_num(text) == gold_num(answer)


def encode(proc, model, q):
    msgs = [{"role": "system", "content": "<|think|>"}, {"role": "user", "content": q}]
    return proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                    return_dict=True, return_tensors="pt").to(model.device)


@torch.no_grad()
def calibrated_open(model, enc, R, canvas_len, seed, vocab, alpha, tau, base_gate, gamma=0.0):
    """Returns the calibrated opening self_conditioning_logits (or None if R<=0)."""
    if R <= 0:
        return None
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    canvas = torch.randint(0, vocab, (enc["input_ids"].shape[0], canvas_len), device=model.device)
    dt = model.model.decoder.embed_tokens.weight.dtype

    # cold logits c (self_cond=None) — the base trajectory anchor (1 extra forward)
    c = model.forward(input_ids=enc["input_ids"], attention_mask=enc.get("attention_mask"),
                      decoder_input_ids=canvas, self_conditioning_logits=None).logits.to(dt)
    # rehearsal with TEMPORAL RESIDUAL EMA (temporal consensus filter):
    #   l_r  = F(x, s_{r-1})              ; the step-r prediction we condition the NEXT step on
    #   d_r  = l_r - c                    ; residual over the cold anchor
    #   m_r  = gamma*m_{r-1} + (1-gamma)*d_r   ; EMA → only directions stable across steps survive
    # The model still RUNS on the raw last logits s=l_r (we don't perturb the rehearsal dynamics);
    # gamma only smooths the residual we finally OPEN with. gamma=0 == raw last-step (old SCO).
    s = c
    m = torch.zeros_like(c)
    g = float(gamma)
    for _ in range(R):
        l = model.forward(input_ids=enc["input_ids"], attention_mask=enc.get("attention_mask"),
                          decoder_input_ids=canvas, self_conditioning_logits=s).logits.to(dt)
        d = l - c
        m = g * m + (1.0 - g) * d
        s = l  # next rehearsal step conditions on the raw prediction (unchanged dynamics)

    # cold-anchored residual with the temporally-smoothed m_R
    a = alpha
    if base_gate:
        conf = F.softmax(c.float(), dim=-1).max(dim=-1).values  # (1, T)
        gate = (1.0 - conf).clamp(0.0, 1.0).unsqueeze(-1).to(dt)  # (1, T, 1)
        a = alpha * gate
    open_logits = c + a * m

    # entropy-preserving opening: soften by temperature tau (>1 keeps uncertainty / scale-drift)
    if tau and tau != 1.0:
        open_logits = open_logits / tau
    return open_logits.to(dt)


@torch.no_grad()
def gen(model, proc, tok, enc, seed, warm=None):
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    kw = {"self_conditioning_logits": warm} if warm is not None else {}
    out = model.generate(**enc, max_new_tokens=512, max_denoising_steps=48,
                         t_max=0.8, t_min=0.4, **kw)
    tpf = getattr(out, "tokens_per_forward", None)
    seq = out.sequences if hasattr(out, "sequences") else out
    text = tok.decode(seq[0].tolist(), skip_special_tokens=True)
    return text, (float(tpf.float().mean()) if tpf is not None else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="gsm8k")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--R", type=int, default=4)
    ap.add_argument("--alpha", type=float, default=0.5, help="cold-anchored residual scale (1=raw)")
    ap.add_argument("--tau", type=float, default=1.0, help="opening temperature (>1 keeps entropy)")
    ap.add_argument("--base_gate", action="store_true", help="shrink residual where cold is confident")
    ap.add_argument("--gamma", type=float, default=0.0,
                    help="temporal residual EMA (0=raw last-step; higher=more temporal consensus)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    tag = f"a{args.alpha}_t{args.tau}_g{args.gamma}{'_bg' if args.base_gate else ''}"
    out = args.out or f"outputs/dlm/sco/{args.dataset}_R{args.R}_{tag}.json"

    data = [json.loads(l) for l in open(f"data/eval/{args.dataset}.jsonl")][: args.n]
    is_math = "math500" in args.dataset
    print(f"[load] {DEFAULT_MODEL} ds={args.dataset} n={len(data)} R={args.R} "
          f"alpha={args.alpha} tau={args.tau} gate={args.base_gate}", flush=True)
    proc = AutoProcessor.from_pretrained(DEFAULT_MODEL)
    cfg = DiffusionGemmaForBlockDiffusion.config_class.from_pretrained(DEFAULT_MODEL)
    dm = build_device_map(cfg.text_config.num_hidden_layers, max(1, torch.cuda.device_count()))
    model = DiffusionGemmaForBlockDiffusion.from_pretrained(
        DEFAULT_MODEL, dtype=torch.bfloat16, device_map=dm, local_files_only=True).eval()
    tok = getattr(proc, "tokenizer", proc)
    vocab = cfg.text_config.vocab_size

    def grade(t, ex):
        return boxed_or_num(t, ex["answer"]) if is_math else (pred_num(t) == gold_num(ex["answer"]))

    bc = rc = fix = brk = 0; btpf = []; rtpf = []
    for i, ex in enumerate(data):
        q = ex.get("question") or ex.get("problem")
        enc = encode(proc, model, q)
        bt, bf = gen(model, proc, tok, enc, args.seed, warm=None)
        warm = calibrated_open(model, enc, args.R, 256, args.seed, vocab,
                               args.alpha, args.tau, args.base_gate, args.gamma)
        rt, rf = gen(model, proc, tok, enc, args.seed, warm=warm)
        b_ok = grade(bt, ex); r_ok = grade(rt, ex)
        bc += b_ok; rc += r_ok
        if r_ok and not b_ok: fix += 1
        if not r_ok and b_ok: brk += 1
        if bf: btpf.append(bf)
        if rf: rtpf.append(rf)
        if (i + 1) % 25 == 0:
            print(f"  {i+1}/{len(data)} base={bc/(i+1):.3f} R{args.R}={rc/(i+1):.3f} "
                  f"fix={fix} brk={brk}", flush=True)
    n = len(data)
    res = {"dataset": args.dataset, "n": n, "R": args.R, "alpha": args.alpha, "tau": args.tau,
           "gamma": args.gamma,
           "base_gate": args.base_gate, "base_acc": bc/n, "sco_acc": rc/n,
           "delta_pp": 100*(rc-bc)/n, "fix": fix, "break": brk, "net": fix-brk,
           "base_tpf": sum(btpf)/len(btpf) if btpf else None,
           "sco_tpf": sum(rtpf)/len(rtpf) if rtpf else None}
    os.makedirs("outputs/dlm/sco", exist_ok=True)
    json.dump(res, open(out, "w"), indent=2)
    print(f"\n[result] {args.dataset} {tag}: base={bc/n:.3f} SCO={rc/n:.3f} "
          f"Δ={100*(rc-bc)/n:+.1f}pp fix={fix} brk={brk} net={fix-brk}", flush=True)


if __name__ == "__main__":
    main()
