#!/usr/bin/env python
"""Mechanism probe v2 — look EARLY and WHOLE-CANVAS, on GENUINE wrong→right fixes.

v1 (conclusion-tail) found no base-vs-R4 difference, and 81% of fixes are genuine wrong
answers (not early-stop). New hypothesis: base and R=4 DIVERGE EARLY; the warm-start sets
a different initial trajectory that determines the final answer.

We pick genuine-fix cases (gold ABSENT from base text). For base (R=0) and ours (R=4),
per denoising step we capture WHOLE-canvas:
  - mean confidence (how committed the canvas is)
  - the model's CURRENT predicted final answer (argmax→decode→extract number)
  - L15 hidden (pooled over whole canvas) → step-to-step drift + cosine to FINAL hidden
    (how early does the trajectory 'lock in'?)
and the warm-start effect: at step 0, base self_cond=∅ vs R=4 self_cond=s^(R).

Outputs per-step trajectories so we can answer:
  (Q1) At which step does base lock onto its WRONG answer, and R=4 onto the RIGHT one?
  (Q2) Does R=4 reach a stable trajectory EARLIER (cos-to-final rises faster)?
  (Q3) Is base's early canvas already committed to the wrong path (high early confidence)?

Run inside moe-dlm:
    scripts/drun_dlm.sh python scripts/measure_mechanism2.py
"""
from __future__ import annotations
import json, re
import torch
import torch.nn.functional as F
from transformers import AutoProcessor, DiffusionGemmaForBlockDiffusion
from trace_denoise import build_device_map, DEFAULT_MODEL, CanvasTraceStreamer

ANS = re.compile(r"-?\d[\d,]*")
def pred_num(t):
    n = ANS.findall(str(t).replace(",", "")); return n[-1] if n else None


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
def gen_traj(model, proc, tok, enc, seed, warm=None):
    """per-step: whole-canvas L15 hidden (pooled), and the decoded argmax canvas (to read
    the model's current predicted answer). Returns final + per-step list."""
    l15 = []
    h = model.model.decoder.layers[15].register_forward_hook(
        lambda m, i, o: l15.append((o[0] if isinstance(o, tuple) else o)[0].float().mean(0).cpu()))
    streamer = CanvasTraceStreamer(proc, getattr(tok, "pad_token_id", 0) or 0, None)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    kw = {"self_conditioning_logits": warm} if warm is not None else {}
    o = model.generate(**enc, max_new_tokens=512, max_denoising_steps=48,
                       t_max=0.8, t_min=0.4, streamer=streamer, **kw)
    h.remove()
    seq = o.sequences if hasattr(o, "sequences") else o
    final = tok.decode(seq[0].tolist(), skip_special_tokens=True)
    pad = getattr(tok, "pad_token_id", 0) or 0
    # align: streamer has one entry per step; l15 has one per forward (== per step)
    steps = []
    final_h = l15[-1] if l15 else None
    for t, st in enumerate(streamer.steps):
        txt = tok.decode([x for x in st["ids"] if x != pad], skip_special_tokens=True)
        cur_pred = pred_num(txt)
        hv = l15[t] if t < len(l15) else None
        drift = float((l15[t] - l15[t-1]).norm()) if 0 < t < len(l15) else 0.0
        cos_final = float(F.cosine_similarity(hv, final_h, dim=0)) if hv is not None and final_h is not None else 0.0
        steps.append({"step": t, "n_committed": len(st.get("committed", [])),
                     "cur_pred": cur_pred, "l15_drift": drift, "cos_to_final": round(cos_final, 4)})
    return final, steps


def main():
    proc = AutoProcessor.from_pretrained(DEFAULT_MODEL)
    cfg = DiffusionGemmaForBlockDiffusion.config_class.from_pretrained(DEFAULT_MODEL)
    dm = build_device_map(cfg.text_config.num_hidden_layers, max(1, torch.cuda.device_count()))
    model = DiffusionGemmaForBlockDiffusion.from_pretrained(
        DEFAULT_MODEL, dtype=torch.bfloat16, device_map=dm, local_files_only=True).eval()
    tok = getattr(proc, "tokenizer", proc)
    vocab = cfg.text_config.vocab_size; dtype = model.model.decoder.embed_tokens.weight.dtype

    # take GENUINE fixes (gold absent from base text) from the fix_analysis dump
    fa = json.load(open("outputs/dlm/fix_analysis.json"))
    genuine = []
    for r in fa["fixes"]:
        gold = str(r["gold"]).strip()
        if not re.search(rf"(?<!\d){re.escape(gold)}(?!\d)", r["base_text"]):
            genuine.append(r)
    genuine = genuine[:6]
    data = [json.loads(l) for l in open("data/eval/math500.jsonl")][:200]

    out = []
    for r in genuine:
        ex = next((e for e in data if (e.get("question") or e.get("problem"))[:120] == r["question"][:120]
                   or (e.get("question") or e.get("problem")).startswith(r["question"][:60])), None)
        if ex is None: continue
        q = ex.get("question") or ex.get("problem"); gold = str(ex["answer"])
        enc = encode(proc, model, q)
        b_final, b_steps = gen_traj(model, proc, tok, enc, 42, warm=None)
        warm = rehearse(model, enc, 4, vocab, dtype, 42)
        r_final, r_steps = gen_traj(model, proc, tok, enc, 42, warm=warm)

        def lock_step(steps, ans):       # first step whose cur_pred == ans and stays
            for s in steps:
                if s["cur_pred"] == ans:
                    return s["step"]
            return None
        def cos_cross(steps, thr=0.9):   # first step cos_to_final >= thr (trajectory locks)
            for s in steps:
                if s["cos_to_final"] >= thr:
                    return s["step"]
            return None
        b_lock = lock_step(b_steps, pred_num(b_final)); r_lock = lock_step(r_steps, pred_num(r_final))
        b_cos = cos_cross(b_steps); r_cos = cos_cross(r_steps)
        out.append({"q": q, "gold": gold, "base_final_pred": pred_num(b_final),
                   "reh_final_pred": pred_num(r_final), "base_steps": b_steps, "reh_steps": r_steps})
        print("=" * 70)
        print(f"Q: {q[:58]}  gold={gold}  base→{pred_num(b_final)}  R4→{pred_num(r_final)}")
        print(f"  answer LOCK step:        base @{b_lock}  | R4 @{r_lock}  (of {len(b_steps)}/{len(r_steps)})")
        print(f"  trajectory lock (cos>=.9): base @{b_cos}  | R4 @{r_cos}")
        # early-phase (first 1/3) mean confidence proxy = committed fraction
        third = max(1, len(b_steps)//3)
        be = sum(s['n_committed'] for s in b_steps[:third])/third
        re_ = sum(s['n_committed'] for s in r_steps[:max(1,len(r_steps)//3)])/max(1,len(r_steps)//3)
        print(f"  early committed (1/3):   base {be:.0f}  | R4 {re_:.0f}")

    json.dump(out, open("outputs/dlm/mechanism2.json", "w"), indent=2)
    print("\nwrote outputs/dlm/mechanism2.json")


if __name__ == "__main__":
    main()
