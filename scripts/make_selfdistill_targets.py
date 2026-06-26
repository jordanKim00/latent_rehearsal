#!/usr/bin/env python
"""Build self-distillation targets: the FROZEN base's own seed-fixed generation.

The previous training target (SFT completion at fixed canvas positions) was
unreachable (base-CE 40-70, diag_train.py). Self-distillation fixes this: the target
IS what the base produces, so it is reachable by construction. For each prompt we run
base.generate() seed-fixed and save the produced answer token canvas + the prompt.
The planner is then trained to reproduce/accelerate this in fewer steps.

We save per item: prompt, the generated answer token ids (first block / canvas),
and whether the base's answer is non-trivial. Output JSONL to
data/train/selfdistill_gsm8k.jsonl.

Run inside moe-dlm:
    scripts/dlm/drun_dlm.sh python scripts/dlm/make_selfdistill_targets.py --n 400
"""
from __future__ import annotations
import argparse, json
import torch
from transformers import AutoProcessor, DiffusionGemmaForBlockDiffusion
from trace_denoise import build_device_map, DEFAULT_MODEL


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--src", default="data/eval/gsm8k.jsonl")
    ap.add_argument("--out", default="data/train/selfdistill_gsm8k.jsonl")
    ap.add_argument("--canvas_len", type=int, default=256)
    args = ap.parse_args()

    # use the BACK of gsm8k (front is the eval slice we report) to avoid train/test leak
    rows = [json.loads(l) for l in open(args.src)]
    rows = rows[-args.n:]
    print(f"[load] {DEFAULT_MODEL}  building {len(rows)} self-distill targets", flush=True)
    proc = AutoProcessor.from_pretrained(DEFAULT_MODEL)
    cfg = DiffusionGemmaForBlockDiffusion.config_class.from_pretrained(DEFAULT_MODEL)
    dm = build_device_map(cfg.text_config.num_hidden_layers, max(1, torch.cuda.device_count()))
    model = DiffusionGemmaForBlockDiffusion.from_pretrained(
        DEFAULT_MODEL, dtype=torch.bfloat16, device_map=dm, local_files_only=True).eval()
    tok = getattr(proc, "tokenizer", proc)

    out = open(args.out, "w")
    kept = 0
    for i, ex in enumerate(rows):
        q = ex.get("question") or ex.get("problem")
        msgs = [{"role": "system", "content": "<|think|>"}, {"role": "user", "content": q}]
        enc = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                       return_dict=True, return_tensors="pt").to(model.device)
        torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
        with torch.no_grad():
            o = model.generate(**enc, max_new_tokens=args.canvas_len, max_denoising_steps=48,
                               t_max=0.8, t_min=0.4)
        seq = o.sequences if hasattr(o, "sequences") else o
        # the generated block = tokens after the prompt
        plen = enc["input_ids"].shape[1]
        gen_ids = seq[0, plen:].tolist()[: args.canvas_len]
        text = tok.decode(gen_ids, skip_special_tokens=True)
        rec = {"question": q, "target_ids": gen_ids, "gen_text": text[:300]}
        out.write(json.dumps(rec) + "\n"); out.flush()
        kept += 1
        if (i + 1) % 25 == 0:
            print(f"  {i+1}/{len(rows)} kept={kept}  last='{text[:50]}'", flush=True)
    out.close()
    print(f"\nwrote {args.out}  ({kept} targets)", flush=True)


if __name__ == "__main__":
    main()
