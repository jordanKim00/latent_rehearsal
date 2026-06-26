#!/usr/bin/env python
"""Measure the ARCHITECTURAL mechanism: why does base compute the answer but never
COMMIT the conclusion, and why does R=4 warm-start fix it?

Hypotheses to test, per denoising step, base vs R=4, on clean fix cases:
  (H1) self-conditioning propagation: at the CONCLUSION region of the canvas, does the
       self_conditioning carry the gold-answer token's logit early/strongly? base late/weak?
  (H2) Information-Island: is the step-to-step L15 hidden at the conclusion region
       DISCONTINUOUS for base (plan not propagated) vs stable for R=4?
  (H3) conclusion-slot confidence: at the slots where the final answer lands, is base's
       max-prob low (so accept never freezes it) and R=4's high?

We run base (R=0) and ours (R=4) with a hook capturing, per denoising step:
  - L15 hidden (pooled over the LAST 64 canvas slots = the 'conclusion region')
  - final-norm logits there -> gold-token logit, max-prob (confidence), entropy
and report step-resolved curves + summary scalars.

Run inside moe-dlm:
    scripts/dlm/drun_dlm.sh python scripts/dlm/measure_mechanism.py
"""
from __future__ import annotations
import json, re
import torch
import torch.nn.functional as F
from transformers import AutoProcessor, DiffusionGemmaForBlockDiffusion
from trace_denoise import build_device_map, DEFAULT_MODEL, CanvasTraceStreamer, _resolve_mask_token_id

# clean cases where base computes the answer but mis-extracts / stops early
CASES = [
    "The arithmetic mean of 7, 2",            # base 9 (verification value) vs gold 17
    "If $2^8=4^x$",                            # base 2 vs gold 4
    "What is the positive square root of the product",  # base 3 vs gold 60
    "The sum of the first $N$ positive odd numbers is 121",  # base 64 vs gold 11
]
TAIL = 96   # conclusion region = last TAIL canvas slots


def encode(proc, model, q):
    msgs = [{"role": "system", "content": "<|think|>"}, {"role": "user", "content": q}]
    return proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                    return_dict=True, return_tensors="pt").to(model.device)


@torch.no_grad()
def rehearse(model, enc, R, vocab, dtype, seed, cl=256):
    if R <= 0: return None
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    canvas = torch.randint(0, vocab, (1, cl), device=model.device); sc = None
    for _ in range(R):
        out = model.forward(input_ids=enc["input_ids"], attention_mask=enc.get("attention_mask"),
                            decoder_input_ids=canvas, self_conditioning_logits=sc)
        sc = out.logits.to(dtype)
    return sc


@torch.no_grad()
def gen_measured(model, proc, tok, enc, seed, gold_tok_ids, warm=None):
    """generate with hooks; per step capture conclusion-region L15 hidden + answer-token
    logit stats. Uses the model's own _denoising path via a forward hook on decoder.norm
    and decoder.layers[15]. We re-run forward is not needed: we read during generate by
    hooking, and align steps via the streamer."""
    cap = {"l15": [], "norm": []}
    h15 = model.model.decoder.layers[15].register_forward_hook(
        lambda m, i, o: cap["l15"].append((o[0] if isinstance(o, tuple) else o)[0, -TAIL:].float().mean(0).cpu()))
    hN = model.model.decoder.norm.register_forward_hook(
        lambda m, i, o: cap["norm"].append((o[0] if isinstance(o, tuple) else o)[0, -TAIL:].float().cpu()))
    streamer = CanvasTraceStreamer(proc, getattr(tok, "pad_token_id", 0) or 0, None)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    kw = {"self_conditioning_logits": warm} if warm is not None else {}
    o = model.generate(**enc, max_new_tokens=512, max_denoising_steps=48,
                       t_max=0.8, t_min=0.4, streamer=streamer, **kw)
    h15.remove(); hN.remove()
    seq = o.sequences if hasattr(o, "sequences") else o
    final = tok.decode(seq[0].tolist(), skip_special_tokens=True)

    # per-step stats at the conclusion region
    lm_w = model.lm_head.weight.float().cpu()   # [V, d]  (we only need rows for gold toks)
    gold_rows = lm_w[gold_tok_ids]              # [g, d]
    steps = []
    prev_h = None
    for t, (h15v, normh) in enumerate(zip(cap["l15"], cap["norm"])):
        # logits at conclusion slots from final-norm hidden
        logits = normh @ lm_w.t()               # [TAIL, V] — big but cpu, fine for a few steps
        probs = logits.softmax(-1)
        conf = probs.max(-1).values             # [TAIL]
        ent = -(probs * (probs + 1e-9).log()).sum(-1)  # [TAIL]
        # gold-answer-token logit strength at the conclusion region (max over slots)
        gold_logit = (normh @ gold_rows.t()).max().item()   # best slot's gold-token logit
        # H2: step-to-step L15 drift at conclusion region
        drift = float((h15v - prev_h).norm()) if prev_h is not None else 0.0
        prev_h = h15v
        steps.append({"step": t,
                      "conf_mean": float(conf.mean()), "conf_max": float(conf.max()),
                      "ent_mean": float(ent.mean()),
                      "gold_logit": gold_logit, "l15_drift": drift})
    return final, steps


def main():
    proc = AutoProcessor.from_pretrained(DEFAULT_MODEL)
    cfg = DiffusionGemmaForBlockDiffusion.config_class.from_pretrained(DEFAULT_MODEL)
    dm = build_device_map(cfg.text_config.num_hidden_layers, max(1, torch.cuda.device_count()))
    model = DiffusionGemmaForBlockDiffusion.from_pretrained(
        DEFAULT_MODEL, dtype=torch.bfloat16, device_map=dm, local_files_only=True).eval()
    tok = getattr(proc, "tokenizer", proc)
    vocab = cfg.text_config.vocab_size; dtype = model.model.decoder.embed_tokens.weight.dtype
    data = [json.loads(l) for l in open("data/eval/math500.jsonl")][:200]

    out = []
    for prefix in CASES:
        ex = next((e for e in data if (e.get("question") or e.get("problem")).startswith(prefix)), None)
        if ex is None: continue
        q = ex.get("question") or ex.get("problem"); gold = str(ex["answer"])
        # gold answer token ids (the number itself, a couple of encodings)
        gtoks = set()
        for s in (gold, " " + gold, gold + ".", " is " + gold):
            for tid in tok(s, add_special_tokens=False).input_ids:
                gtoks.add(tid)
        gtoks = sorted(gtoks)
        enc = encode(proc, model, q)
        b_final, b_steps = gen_measured(model, proc, tok, enc, 42, gtoks, warm=None)
        warm = rehearse(model, enc, 4, vocab, dtype, 42)
        r_final, r_steps = gen_measured(model, proc, tok, enc, 42, gtoks, warm=warm)
        out.append({"q": q, "gold": gold, "base_steps": b_steps, "reh_steps": r_steps})

        # summary scalars for this case
        def summ(steps):
            gl = [s["gold_logit"] for s in steps]
            cm = [s["conf_mean"] for s in steps]
            dr = [s["l15_drift"] for s in steps if s["l15_drift"] > 0]
            return (max(gl), sum(gl) / len(gl), max(cm),
                    (sum(dr) / len(dr) if dr else 0),
                    (max(dr) if dr else 0))
        bgl_max, bgl_mean, bcm, bdr_mean, bdr_max = summ(b_steps)
        rgl_max, rgl_mean, rcm, rdr_mean, rdr_max = summ(r_steps)
        print("=" * 70)
        print(f"Q: {q[:60]}  gold={gold}")
        print(f"  [H1 gold-token logit @ conclusion]  base max={bgl_max:.1f} mean={bgl_mean:.1f}"
              f"  | R4 max={rgl_max:.1f} mean={rgl_mean:.1f}   Δmax={rgl_max-bgl_max:+.1f}")
        print(f"  [H3 conclusion confidence max]      base={bcm:.3f}  | R4={rcm:.3f}   Δ={rcm-bcm:+.3f}")
        print(f"  [H2 L15 step drift @ conclusion]    base mean={bdr_mean:.1f} max={bdr_max:.1f}"
              f"  | R4 mean={rdr_mean:.1f} max={rdr_max:.1f}")

    json.dump(out, open("outputs/dlm/mechanism.json", "w"), indent=2)
    print("\nwrote outputs/dlm/mechanism.json")


if __name__ == "__main__":
    main()
