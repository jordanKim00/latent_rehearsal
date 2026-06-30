"""Multiple-choice (choices + answer_idx) base R=0 vs warm-start R=4 on DiffusionGemma.
For data/eval/{arc_challenge,arc_easy,openbookqa,siqa,hellaswag}.jsonl.

Presents the question with lettered options (A/B/C/D...), generates an answer, and scores by
matching the predicted letter OR the predicted option text against the gold (answer_idx).
Reuses g1_confirm's encode/rehearse/gen (same verified rehearsal warm-start).
"""
from __future__ import annotations
import argparse, json, re
import torch
from transformers import AutoProcessor, DiffusionGemmaForBlockDiffusion

import sys
sys.path.insert(0, "scripts")
from trace_denoise import build_device_map, DEFAULT_MODEL

LET = "ABCDEFGH"


def build_q(ex):
    opts = "\n".join(f"{LET[i]}) {c}" for i, c in enumerate(ex["choices"]))
    return (f"{ex['question']}\n{opts}\n\nAnswer with the letter of the correct option.")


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
    sc = None
    for _ in range(R):
        out = model.forward(input_ids=enc["input_ids"], attention_mask=enc.get("attention_mask"),
                            decoder_input_ids=canvas, self_conditioning_logits=sc)
        sc = out.logits.to(model.model.decoder.embed_tokens.weight.dtype)
    return sc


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


def grade(text, ex):
    """Match the predicted answer to gold (answer_idx). Try the answer letter first
    (last standalone A-H near 'answer'), then fall back to option-text containment."""
    gold_i = ex["answer_idx"]
    gold_letter = LET[gold_i]
    gold_text = str(ex["choices"][gold_i]).strip().lower()
    # 1) letter match: find the LAST standalone option letter in the generation
    letters = re.findall(r"\b([A-H])\b", text)
    if letters:
        # restrict to letters that are valid options
        valid = [l for l in letters if LET.index(l) < len(ex["choices"])]
        if valid and valid[-1] == gold_letter:
            return True
        if valid and valid[-1] != gold_letter:
            # a confident different letter → wrong (don't fall through to text match)
            return False
    # 2) text containment fallback
    return gold_text and gold_text in text.lower()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="arc_challenge")
    ap.add_argument("--n", type=int, default=100000)
    ap.add_argument("--R", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = args.out or f"outputs/dlm/mc/g1_{args.dataset}_R{args.R}.json"

    data = [json.loads(l) for l in open(f"data/eval/{args.dataset}.jsonl")][: args.n]
    print(f"[load] {DEFAULT_MODEL} dataset={args.dataset} n={len(data)} R={args.R}", flush=True)
    proc = AutoProcessor.from_pretrained(DEFAULT_MODEL)
    cfg = DiffusionGemmaForBlockDiffusion.config_class.from_pretrained(DEFAULT_MODEL)
    dm = build_device_map(cfg.text_config.num_hidden_layers, max(1, torch.cuda.device_count()))
    model = DiffusionGemmaForBlockDiffusion.from_pretrained(
        DEFAULT_MODEL, dtype=torch.bfloat16, device_map=dm, local_files_only=True).eval()
    tok = getattr(proc, "tokenizer", proc)
    vocab = cfg.text_config.vocab_size

    bc = rc = fix = brk = 0
    btpf, rtpf = [], []
    for i, ex in enumerate(data):
        enc = encode(proc, model, build_q(ex))
        bt, bf = gen(model, proc, tok, enc, args.seed, warm=None)
        warm = rehearse(model, enc, args.R, 256, args.seed, vocab)
        rt, rf = gen(model, proc, tok, enc, args.seed, warm=warm)
        b_ok = grade(bt, ex); r_ok = grade(rt, ex)
        bc += b_ok; rc += r_ok
        if r_ok and not b_ok: fix += 1
        if not r_ok and b_ok: brk += 1
        if bf: btpf.append(bf)
        if rf: rtpf.append(rf)
        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(data)} base={bc/(i+1):.3f} R{args.R}={rc/(i+1):.3f} "
                  f"fix={fix} brk={brk}", flush=True)
    n = len(data)
    res = {"dataset": args.dataset, "n": n, "R": args.R,
           "base_acc": bc/n, "rehearsal_acc": rc/n, "delta_pp": 100*(rc-bc)/n,
           "fix": fix, "break": brk, "net": fix-brk,
           "base_tpf": sum(btpf)/len(btpf) if btpf else None,
           "rehearsal_tpf": sum(rtpf)/len(rtpf) if rtpf else None}
    import os; os.makedirs("outputs/dlm/mc", exist_ok=True)
    json.dump(res, open(out, "w"), indent=2)
    print(f"\n[result] {args.dataset} base={bc}/{n}={bc/n:.3f} R{args.R}={rc}/{n}={rc/n:.3f} "
          f"Δ={100*(rc-bc)/n:+.1f}pp fix={fix} brk={brk}", flush=True)


if __name__ == "__main__":
    main()
