#!/usr/bin/env python
"""Hunt for an INTERNAL correctness signal in a SINGLE forward pass.

self-consistency works because agreement across N samples = correctness. We want
that signal from one generation's internals. Test, per gsm8k item (seed-fixed),
candidate signals and report each one's AUC for right-vs-wrong.

Signals captured at the FINAL denoising step:
  (A) Layer-lens agreement: push each decoder layer's hidden at the answer
      position through norm+lm_head, read prob of the predicted answer token.
      Correct -> agreed across DEPTH (high mean, low var, high min).
  (D) Canvas coherence: mean off-diagonal cosine sim between L15 token hiddens
      across canvas positions. Coherent canvas -> correct?

AUC strength (max(auc,1-auc)) > ~0.65 on any signal = exploitable internal signal.

Run inside moe-dlm:
    scripts/dlm/drun_dlm.sh python scripts/dlm/signal_probe.py --n 100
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


class Tap:
    """Capture each tracked layer's hidden + L15 canvas at the LAST forward."""
    def __init__(self, model, layers):
        self.model = model; self.layers = layers
        self.norm = model.model.decoder.norm
        self.lm_head = model.lm_head
        self.hid = {}          # layer -> [canvas, hid] last step
        self.l15 = None
        self.handles = []

    def attach(self):
        for li in self.layers:
            self.handles.append(self.model.model.decoder.layers[li]
                                .register_forward_hook(self._mk(li)))

    def _mk(self, li):
        def hook(m, i, o):
            h = o[0] if isinstance(o, tuple) else o
            self.hid[li] = h[0].detach()
            if li == 15:
                self.l15 = h[0].detach()
        return hook

    def reset(self):
        self.hid = {}; self.l15 = None

    def remove(self):
        for h in self.handles: h.remove()


def auc(pos, neg):
    pos = [x for x in pos if x == x]; neg = [x for x in neg if x == x]
    if not pos or not neg: return float("nan")
    w = t = 0
    for a in pos:
        for b in neg:
            if a > b: w += 1
            elif a == b: t += 1
    return (w + 0.5 * t) / (len(pos) * len(neg))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--layers", nargs="+", type=int, default=[7, 15, 22, 29])
    ap.add_argument("--out", default="outputs/dlm/signal_probe.json")
    args = ap.parse_args()

    data = [json.loads(l) for l in open("data/eval/gsm8k.jsonl")][: args.n]
    print(f"[load] {DEFAULT_MODEL}", flush=True)
    proc = AutoProcessor.from_pretrained(DEFAULT_MODEL)
    cfg = DiffusionGemmaForBlockDiffusion.config_class.from_pretrained(DEFAULT_MODEL)
    dm = build_device_map(cfg.text_config.num_hidden_layers, max(1, torch.cuda.device_count()))
    model = DiffusionGemmaForBlockDiffusion.from_pretrained(
        DEFAULT_MODEL, dtype=torch.bfloat16, device_map=dm, local_files_only=True).eval()
    tok = getattr(proc, "tokenizer", proc)

    tap = Tap(model, args.layers); tap.attach()
    records = []
    for i, ex in enumerate(data):
        tap.reset()
        msgs = [{"role": "system", "content": "<|think|>"}, {"role": "user", "content": ex["question"]}]
        enc = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                       return_dict=True, return_tensors="pt").to(model.device)
        torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=512, max_denoising_steps=48,
                                 t_max=0.8, t_min=0.4)
        seq = out.sequences if hasattr(out, "sequences") else out
        text = tok.decode(seq[0].tolist(), skip_special_tokens=True)
        p = pred(text); ok = (p == gold_of(ex["answer"]))

        rec = {"ok": ok}

        if tap.l15 is not None:
            clen = tap.l15.shape[0]
            # (A) LAYER-AXIS AGREEMENT (logit-lens), answer-token-free.
            # At each canvas position, each tracked layer's logit-lens argmax;
            # measure how much layers agree on the top token (depth consensus).
            layer_argmax, layer_top_p = [], []
            for li in args.layers:
                h = tap.hid.get(li)
                if h is None:
                    continue
                lg = model.lm_head(tap.norm(h)).float()           # [canvas, vocab]
                layer_argmax.append(lg.argmax(-1))                 # [canvas]
                layer_top_p.append(torch.softmax(lg, -1).max(-1).values)
            if len(layer_argmax) >= 2:
                A = torch.stack(layer_argmax)                      # [L, canvas]
                agree = (A == A[-1].unsqueeze(0)).float().mean(0)  # vs deepest
                rec["lens_agree"] = float(agree.mean())
                P = torch.stack(layer_top_p)                       # [L, canvas]
                rec["lens_pvar"] = float(P.var(0).mean())
                rec["lens_pmin"] = float(P.min(0).values.mean())

            # (D) CANVAS COHERENCE: mean off-diag cosine of L15 token hiddens.
            c = F.normalize(tap.l15.float(), dim=-1)
            idx = torch.randperm(clen, device=c.device)[:64]
            sub = c[idx]; sim = sub @ sub.t(); nn = sim.shape[0]
            rec["canvas_coh"] = float((sim.sum() - sim.diag().sum()) / (nn*nn - nn))

        records.append(rec)
        if (i+1) % 20 == 0:
            print(f"  {i+1}/{len(data)} acc={sum(r['ok'] for r in records)/len(records):.3f}", flush=True)

    tap.remove()
    json.dump(records, open(args.out, "w"), indent=2)
    acc = sum(r["ok"] for r in records)/len(records)
    wrong = [r for r in records if not r["ok"]]; right = [r for r in records if r["ok"]]
    print(f"\n[base] acc={acc:.4f} wrong={len(wrong)} right={len(right)}\n")
    print("=== AUC of internal signals (right vs wrong); strength>0.65 = exploitable ===")
    for key in ("lens_agree", "lens_pvar", "lens_pmin", "canvas_coh"):
        if any(key in r for r in records):
            a = auc([r[key] for r in wrong if key in r], [r[key] for r in right if key in r])
            mw = st.mean(r[key] for r in wrong if key in r)
            mr = st.mean(r[key] for r in right if key in r)
            print(f"  {key:12} AUC={a:.3f} (strength {max(a,1-a):.3f})  wrong={mw:.4f} right={mr:.4f}")
    print(f"\nwrote {args.out}")


def self_lm(model):
    return model.lm_head
def self_logits(lm, v):
    return lm(v)


if __name__ == "__main__":
    main()
