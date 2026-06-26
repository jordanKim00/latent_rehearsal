#!/usr/bin/env python
"""Analyze WHAT changes when fixed-R=4 rehearsal turns a math500 WRONG answer RIGHT.

For each math500 item: generate base (R=0) and rehearsed (R=4), seed-fixed. Collect
the FIX cases (base wrong, R=4 right) and BREAK cases (base right, R=4 wrong), and for
each record:
  - the two output texts (so we can read HOW the reasoning/answer differs)
  - decode forward count & tokens_per_forward for each (the step/efficiency change)
  - the extracted predicted answers and the gold
Writes outputs/dlm/fix_analysis.json with full texts, plus prints aggregate stats:
how step-count and tpf differ on fixes vs breaks vs unchanged.

Run inside moe-dlm:
    scripts/dlm/drun_dlm.sh python scripts/dlm/analyze_fixes.py --n 200 --R 4
"""
from __future__ import annotations
import argparse, json, re
import torch
from transformers import AutoProcessor, DiffusionGemmaForBlockDiffusion
from trace_denoise import build_device_map, DEFAULT_MODEL

ANS = re.compile(r"-?\d[\d,]*")
def pred_num(t):
    n = ANS.findall(str(t).replace(",", "")); return n[-1] if n else None
def grade(text, ans):
    m = re.findall(r"\\boxed\{([^}]*)\}", text)
    if m and m[-1].strip() == str(ans).strip():
        return True
    return pred_num(text) == pred_num(str(ans))


def encode(proc, model, q):
    msgs = [{"role": "system", "content": "<|think|>"}, {"role": "user", "content": q}]
    return proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                    return_dict=True, return_tensors="pt").to(model.device)


@torch.no_grad()
def rehearse(model, enc, R, vocab, dtype, seed, cl=256):
    if R <= 0:
        return None
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    canvas = torch.randint(0, vocab, (1, cl), device=model.device)
    sc = None
    for _ in range(R):
        out = model.forward(input_ids=enc["input_ids"], attention_mask=enc.get("attention_mask"),
                            decoder_input_ids=canvas, self_conditioning_logits=sc)
        sc = out.logits.to(dtype)
    return sc


@torch.no_grad()
def gen(model, proc, tok, enc, seed, warm=None):
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    kw = {"self_conditioning_logits": warm} if warm is not None else {}
    o = model.generate(**enc, max_new_tokens=512, max_denoising_steps=48,
                       t_max=0.8, t_min=0.4, **kw)
    seq = o.sequences if hasattr(o, "sequences") else o
    tpf = getattr(o, "tokens_per_forward", None)
    txt = tok.decode(seq[0].tolist(), skip_special_tokens=True)
    tpf_v = float(tpf.float().mean()) if tpf is not None else None
    # canvas_len / tpf ≈ number of decode forwards used
    fwd = (256 / tpf_v) if tpf_v else None
    return txt, tpf_v, fwd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--R", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="outputs/dlm/fix_analysis.json")
    args = ap.parse_args()

    data = [json.loads(l) for l in open("data/eval/math500.jsonl")][: args.n]
    print(f"[load] {DEFAULT_MODEL}  math500 n={len(data)} R={args.R}", flush=True)
    proc = AutoProcessor.from_pretrained(DEFAULT_MODEL)
    cfg = DiffusionGemmaForBlockDiffusion.config_class.from_pretrained(DEFAULT_MODEL)
    dm = build_device_map(cfg.text_config.num_hidden_layers, max(1, torch.cuda.device_count()))
    model = DiffusionGemmaForBlockDiffusion.from_pretrained(
        DEFAULT_MODEL, dtype=torch.bfloat16, device_map=dm, local_files_only=True).eval()
    tok = getattr(proc, "tokenizer", proc)
    vocab = cfg.text_config.vocab_size
    dtype = model.model.decoder.embed_tokens.weight.dtype

    fixes, breaks, both_right, both_wrong = [], [], [], []
    agg = {"fix": [], "break": [], "both_right": [], "both_wrong": []}
    for i, ex in enumerate(data):
        q = ex.get("question") or ex.get("problem")
        enc = encode(proc, model, q)
        bt, btpf, bfwd = gen(model, proc, tok, enc, args.seed, warm=None)
        warm = rehearse(model, enc, args.R, vocab, dtype, args.seed)
        rt, rtpf, rfwd = gen(model, proc, tok, enc, args.seed, warm=warm)
        b_ok = grade(bt, ex["answer"]); r_ok = grade(rt, ex["answer"])
        rec = {"level": ex.get("level"), "question": q[:200], "gold": str(ex["answer"]),
               "base_pred": pred_num(bt), "reh_pred": pred_num(rt),
               "base_fwd": bfwd, "reh_fwd": rfwd, "base_tpf": btpf, "reh_tpf": rtpf,
               "base_text": bt[:600], "reh_text": rt[:600]}
        key = ("fix" if (r_ok and not b_ok) else "break" if (b_ok and not r_ok)
               else "both_right" if b_ok else "both_wrong")
        {"fix": fixes, "break": breaks, "both_right": both_right, "both_wrong": both_wrong}[key].append(rec)
        if bfwd and rfwd:
            agg[key].append((bfwd, rfwd))
        if (i + 1) % 25 == 0:
            print(f"  {i+1}/{len(data)} fix={len(fixes)} break={len(breaks)} "
                  f"br={len(both_right)} bw={len(both_wrong)}", flush=True)

    res = {"n": len(data), "R": args.R, "n_fix": len(fixes), "n_break": len(breaks),
           "fixes": fixes, "breaks": breaks}
    json.dump(res, open(args.out, "w"), indent=2)

    def stat(name):
        xs = agg[name]
        if not xs:
            return f"{name}: 0 cases"
        bf = sum(a for a, _ in xs) / len(xs); rf = sum(b for _, b in xs) / len(xs)
        return f"{name:11} n={len(xs):3d}  base_fwd={bf:.1f}  reh_fwd={rf:.1f}  Δ={rf-bf:+.1f}"
    print("\n=== STEP/FORWARD by outcome (fwd = 256/tpf ≈ decode forwards) ===")
    for k in ("fix", "break", "both_right", "both_wrong"):
        print("  " + stat(k))
    print(f"\nFIX cases: {len(fixes)}, BREAK cases: {len(breaks)}")
    # show a couple of fix examples
    for rec in fixes[:3]:
        print("\n" + "=" * 60)
        print(f"L{rec['level']} gold={rec['gold']}  base_pred={rec['base_pred']} -> reh_pred={rec['reh_pred']}")
        print(f"fwd {rec['base_fwd']:.1f} -> {rec['reh_fwd']:.1f}")
        print(f"  BASE: ...{rec['base_text'][-180:]}")
        print(f"  REH : ...{rec['reh_text'][-180:]}")
    print(f"\nwrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
