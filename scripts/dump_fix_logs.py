#!/usr/bin/env python
"""Dump base vs R=4 solutions for clean FIX cases, SAVED PER DENOISING STEP.

generate() emits the argmax canvas at every denoising step via the streamer's
put_draft(); we capture each step for both base (cold start) and ours (R=4 warm-start),
decode it, and write a side-by-side per-step log so we can see EXACTLY at which step the
two diverge and where base derails vs R=4 commits the right continuation.

Outputs:
  outputs/dlm/fix_compare_steps.txt   (human-readable per-step diff)
  outputs/dlm/fix_compare_steps.json  (full structured per-step canvases)

Run inside moe-dlm:
    scripts/dlm/drun_dlm.sh python scripts/dlm/dump_fix_logs.py
"""
from __future__ import annotations
import json, re
import torch
from transformers import AutoProcessor, DiffusionGemmaForBlockDiffusion
from trace_denoise import build_device_map, DEFAULT_MODEL, CanvasTraceStreamer, _resolve_mask_token_id

ANS = re.compile(r"-?\d[\d,]*")
def pred_num(t):
    n = ANS.findall(str(t).replace(",", "")); return n[-1] if n else None

WANT = [
    "What is the least positive integer multiple of 30",
    "If $2^8=4^x$",
    "The sum of the first $N$ positive odd numbers is 121",
    "The arithmetic mean of 7, 2",
    "What is the positive square root of the product",
    "How many positive whole-number divisors does 196",
]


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
def gen_traced(model, proc, tok, enc, seed, pad_id, mask_id, warm=None):
    """generate() with a per-step canvas streamer; returns (final_text, [step_texts])."""
    streamer = CanvasTraceStreamer(proc, pad_id, mask_id)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    kw = {"self_conditioning_logits": warm} if warm is not None else {}
    o = model.generate(**enc, max_new_tokens=512, max_denoising_steps=48,
                       t_max=0.8, t_min=0.4, streamer=streamer, **kw)
    seq = o.sequences if hasattr(o, "sequences") else o
    final = tok.decode(seq[0].tolist(), skip_special_tokens=True)
    # decode each step's argmax canvas to text (compact: strip pads)
    step_texts = []
    for st in streamer.steps:
        txt = tok.decode([t for t in st["ids"] if t != pad_id], skip_special_tokens=True)
        step_texts.append({"step": st["step"], "n_committed": len(st["committed"]),
                           "text": txt})
    return final, step_texts


def main():
    data = [json.loads(l) for l in open("data/eval/math500.jsonl")][:200]
    def find(prefix):
        for ex in data:
            q = ex.get("question") or ex.get("problem")
            if q.startswith(prefix): return ex
        return None
    picks = [p for p in (find(w) for w in WANT) if p]

    proc = AutoProcessor.from_pretrained(DEFAULT_MODEL)
    cfg = DiffusionGemmaForBlockDiffusion.config_class.from_pretrained(DEFAULT_MODEL)
    dm = build_device_map(cfg.text_config.num_hidden_layers, max(1, torch.cuda.device_count()))
    model = DiffusionGemmaForBlockDiffusion.from_pretrained(
        DEFAULT_MODEL, dtype=torch.bfloat16, device_map=dm, local_files_only=True).eval()
    tok = getattr(proc, "tokenizer", proc)
    vocab = cfg.text_config.vocab_size; dtype = model.model.decoder.embed_tokens.weight.dtype
    pad_id = getattr(tok, "pad_token_id", 0) or 0
    mask_id = _resolve_mask_token_id(proc, model)

    txt_out = open("outputs/dlm/fix_compare_steps.txt", "w")
    all_json = []
    def w(s=""): txt_out.write(s + "\n"); print(s[:200], flush=True)

    for ex in picks:
        q = ex.get("question") or ex.get("problem"); gold = str(ex["answer"])
        enc = encode(proc, model, q)
        b_final, b_steps = gen_traced(model, proc, tok, enc, 42, pad_id, mask_id, warm=None)
        warm = rehearse(model, enc, 4, vocab, dtype, 42)
        r_final, r_steps = gen_traced(model, proc, tok, enc, 42, pad_id, mask_id, warm=warm)
        w("=" * 90)
        w(f"Q (L{ex.get('level')}): {q}")
        w(f"GOLD={gold}   base={pred_num(b_final)}  ->  R=4={pred_num(r_final)}   "
          f"(base {len(b_steps)} steps, R=4 {len(r_steps)} steps)")
        w("")
        # per-step side by side: show each step's committed-token count + a short preview
        n = max(len(b_steps), len(r_steps))
        for i in range(n):
            bs = b_steps[i] if i < len(b_steps) else None
            rs = r_steps[i] if i < len(r_steps) else None
            w(f"--- step {i} ---")
            if bs: w(f"  BASE [{bs['n_committed']:3d} committed]: {bs['text'][:110]!r}")
            else:  w("  BASE [done]")
            if rs: w(f"  OURS [{rs['n_committed']:3d} committed]: {rs['text'][:110]!r}")
            else:  w("  OURS [done]")
        w("\n[BASE FINAL]\n" + b_final.strip())
        w("\n[OURS FINAL]\n" + r_final.strip())
        w("")
        all_json.append({"question": q, "level": ex.get("level"), "gold": gold,
                         "base_pred": pred_num(b_final), "reh_pred": pred_num(r_final),
                         "base_steps": b_steps, "reh_steps": r_steps,
                         "base_final": b_final, "reh_final": r_final})
    txt_out.close()
    json.dump(all_json, open("outputs/dlm/fix_compare_steps.json", "w"), indent=2)
    print("\nwrote outputs/dlm/fix_compare_steps.{txt,json}", flush=True)


if __name__ == "__main__":
    main()
