#!/usr/bin/env python
"""Hypothesis B: N-seed L15 hidden agreement as correctness signal.

If wrong answers scatter across seed while right answers converge in L15 hidden
space, cross-seed cosine similarity discriminates right from wrong.
This is "latent self-consistency" — the internal signal behind why maj@5 works.

Run inside moe-dlm:
    scripts/dlm/drun_dlm.sh python scripts/dlm/hyp_b_probe.py --n 60 --seeds 42 123
"""
from __future__ import annotations

import argparse
import json
import re
import statistics as st

import torch
import torch.nn.functional as F
from transformers import AutoProcessor, DiffusionGemmaForBlockDiffusion

from trace_denoise import build_device_map, DEFAULT_MODEL

ANS = re.compile(r"-?\d[\d,]*")


def pred(t):
    n = ANS.findall(str(t).replace(",", "")); return n[-1] if n else None
def gold_of(a):
    n = ANS.findall(str(a).replace(",", "")); return n[-1] if n else str(a)


class L15PoolTap:
    """Capture mean-pooled L15 hidden at the LAST denoising step."""
    def __init__(self):
        self.hidden = None
        self._step = 0

    def reset(self):
        self.hidden = None
        self._step = 0

    def hook(self, m, inp, out):
        h = (out[0] if isinstance(out, tuple) else out)
        if h.dim() == 3:
            self.hidden = h[0].float().mean(0).detach().cpu()
        else:
            self.hidden = h.float().mean(0).detach().cpu()
        self._step += 1


def gen_with_hidden(model, proc, tok, q, seed, tap):
    msgs = [{"role": "system", "content": "<|think|>"}, {"role": "user", "content": q}]
    enc = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                   return_dict=True, return_tensors="pt").to(model.device)
    tap.reset()
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=512, max_denoising_steps=48,
                             t_max=0.8, t_min=0.4)
    seq = out.sequences if hasattr(out, "sequences") else out
    text = tok.decode(seq[0].tolist(), skip_special_tokens=True)
    return text, tap.hidden


def auc(pos, neg):
    if not pos or not neg: return float("nan")
    wins = ties = 0
    for a in pos:
        for b in neg:
            if a > b: wins += 1
            elif a == b: ties += 1
    return (wins + 0.5 * ties) / (len(pos) * len(neg))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 123])
    ap.add_argument("--out", default="outputs/dlm/hyp_b_probe.json")
    args = ap.parse_args()

    data = [json.loads(l) for l in open("data/eval/gsm8k.jsonl")][:args.n]
    print(f"[load] {DEFAULT_MODEL}  n={len(data)} seeds={args.seeds}", flush=True)

    proc = AutoProcessor.from_pretrained(DEFAULT_MODEL)
    cfg = DiffusionGemmaForBlockDiffusion.config_class.from_pretrained(DEFAULT_MODEL)
    dm = build_device_map(cfg.text_config.num_hidden_layers, max(1, torch.cuda.device_count()))
    model = DiffusionGemmaForBlockDiffusion.from_pretrained(
        DEFAULT_MODEL, dtype=torch.bfloat16, device_map=dm, local_files_only=True).eval()
    tok = getattr(proc, "tokenizer", proc)

    tap = L15PoolTap()
    hook = model.model.decoder.layers[15].register_forward_hook(tap.hook)

    records = []
    for i, ex in enumerate(data):
        hiddens = []
        preds = []
        for seed in args.seeds:
            text, h = gen_with_hidden(model, proc, tok, ex["question"], seed, tap)
            preds.append(pred(text))
            if h is not None:
                hiddens.append(F.normalize(h, dim=0))

        # correctness: majority vote (or seed-0 if split)
        gld = gold_of(ex["answer"])
        corrects = [p == gld for p in preds]
        ok_maj = sum(corrects) > len(corrects) / 2
        ok_s0 = corrects[0]

        rec = {"ok": ok_s0, "ok_maj": ok_maj, "preds": preds}

        if len(hiddens) >= 2:
            # pairwise cosine similarity between seed runs
            sims = []
            for a in range(len(hiddens)):
                for b in range(a + 1, len(hiddens)):
                    sims.append(float(hiddens[a] @ hiddens[b]))
            rec["hidden_agree"] = float(st.mean(sims))
            rec["hidden_agree_min"] = float(min(sims))

            # norm difference
            norms = [float(h.norm()) for h in hiddens]
            rec["hidden_norm_var"] = float(st.pvariance(norms))

        records.append(rec)

        if (i + 1) % 10 == 0:
            acc = sum(r["ok"] for r in records) / len(records)
            print(f"  {i+1}/{len(data)} acc={acc:.3f}", flush=True)

    hook.remove()

    json.dump(records, open(args.out, "w"), indent=2)
    acc = sum(r["ok"] for r in records) / len(records)
    acc_maj = sum(r["ok_maj"] for r in records) / len(records)
    print(f"\n[base] acc_s0={acc:.4f} acc_maj={acc_maj:.4f}  n={len(records)}", flush=True)

    has_sig = [r for r in records if "hidden_agree" in r]
    wrong = [r for r in has_sig if not r["ok"]]
    right = [r for r in has_sig if r["ok"]]
    print(f"wrong={len(wrong)} right={len(right)}\n")
    print("=== AUC of Hypothesis B signals (right vs wrong) ===")
    print("  [AUC < 0.5 means wrong has LOWER signal = still informative, negate it]")
    for key in ("hidden_agree", "hidden_agree_min", "hidden_norm_var"):
        if key not in has_sig[0]:
            continue
        a = auc([r[key] for r in wrong], [r[key] for r in right])
        strength = max(a, 1 - a)
        mw = st.mean(r[key] for r in wrong)
        mr = st.mean(r[key] for r in right)
        print(f"  {key:22} AUC={a:.3f}  strength={strength:.3f}  wrong={mw:.4f} right={mr:.4f}")

    # Combined: lens_pvar (from prior run) not available here, but check if
    # hidden_agree alone crosses 0.65 threshold
    if has_sig and "hidden_agree" in has_sig[0]:
        a = auc([r["hidden_agree"] for r in wrong], [r["hidden_agree"] for r in right])
        verdict = "EXPLOITABLE — gate perturbation on this" if max(a, 1-a) > 0.65 else "sub-threshold"
        print(f"\nVerdict: hidden_agree AUC={a:.3f} ({verdict})")

    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
