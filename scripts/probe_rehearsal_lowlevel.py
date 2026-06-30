#!/usr/bin/env python
"""Low-level probe for latent rehearsal dynamics.

This script is designed for reviewer-facing mechanism evidence. It compares
base generation (R=0) with fixed-R latent rehearsal warm-starts on the same
items/seed and records:

  - canvas draft trajectory from DiffusionGemma's put_draft streamer
  - pooled decoder hidden trajectories from several layers plus decoder.norm
  - top-token probability/margin and top-id agreement trajectory via lm_head hook
  - numeric token / last-number instability across denoising steps
  - rehearsal warm-start alignment to the final generated trajectory

It does not modify model code. Run inside moe-dlm after any long full eval is
done, e.g.:

  scripts/drun_dlm.sh python scripts/probe_rehearsal_lowlevel.py \
    --dataset math500 --indices 0 1 2 3 4 --Rs 0 4 8 --layers 8 15 22 \
    --out outputs/dlm/rehearsal_lowlevel_math500.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn.functional as F
from transformers import AutoProcessor, DiffusionGemmaForBlockDiffusion

from trace_denoise import DEFAULT_MODEL, build_device_map

NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
NUM_LIKE = re.compile(r"[0-9+\-*/=.]")


def pred_num(text: str) -> Optional[str]:
    xs = NUM.findall(str(text).replace(",", ""))
    return xs[-1] if xs else None


def gold_num(answer) -> str:
    xs = NUM.findall(str(answer).replace(",", ""))
    return xs[-1] if xs else str(answer).strip()


def number_match(pred, gold) -> bool:
    if pred is None or gold is None:
        return False
    try:
        return abs(float(str(pred)) - float(str(gold))) <= 1e-6
    except ValueError:
        return str(pred).strip() == str(gold).strip()


def boxed_or_num(text: str, answer) -> tuple[bool, Optional[str], str]:
    boxed = re.findall(r"\\boxed\{([^}]*)\}", text)
    if boxed and boxed[-1].strip() == str(answer).strip():
        return True, boxed[-1].strip(), str(answer).strip()
    p = pred_num(text)
    g = gold_num(answer)
    return number_match(p, g), p, g


def encode(proc, model, q):
    msgs = [{"role": "system", "content": "<|think|>"}, {"role": "user", "content": q}]
    return proc.apply_chat_template(
        msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
    ).to(model.device)


class DraftStreamer:
    _takes_logits = False

    def __init__(self):
        self.steps: list[list[int]] = []

    def put_draft(self, value=None, logits=None):
        if value is None:
            return
        if isinstance(value, torch.Tensor):
            x = value.detach().to("cpu")
            if x.ndim == 2:
                x = x[0]
            self.steps.append([int(v) for v in x.tolist()])
        elif isinstance(value, (list, tuple)):
            if value and isinstance(value[0], (list, tuple)):
                value = value[0]
            self.steps.append([int(v) for v in value])

    def put(self, value):
        self.put_draft(value)

    def end(self):
        pass


@dataclass
class StepTap:
    hidden: list[torch.Tensor] = field(default_factory=list)
    hidden_by_name: dict[str, list[torch.Tensor]] = field(default_factory=dict)
    conf_mean: list[float] = field(default_factory=list)
    conf_max: list[float] = field(default_factory=list)
    margin_mean: list[float] = field(default_factory=list)
    top_ids: list[torch.Tensor] = field(default_factory=list)

    def _add_hidden(self, name, output):
        h = output[0] if isinstance(output, tuple) else output
        # Keep only pooled vectors. Moving this tiny vector to CPU in hook is OK
        # and avoids retaining GPU tensors after generate.
        v = (h[0] if h.dim() == 3 else h).float().mean(dim=0).detach().to("cpu")
        self.hidden_by_name.setdefault(name, []).append(v)
        if name == "norm":
            self.hidden.append(v)

    def make_hidden_hook(self, name):
        def hook(module, inputs, output):
            self._add_hidden(name, output)

        return hook

    def hidden_hook(self, module, inputs, output):
        self._add_hidden("norm", output)

    def logit_hook(self, module, inputs, output):
        logits = output[0] if isinstance(output, tuple) else output
        x = logits[0].float() if logits.dim() == 3 else logits.float()
        top2 = torch.topk(x, k=2, dim=-1)
        # Exact top-1 probability without materializing a full softmax tensor.
        top1 = torch.exp(top2.values[:, 0] - torch.logsumexp(x, dim=-1))
        self.conf_mean.append(float(top1.mean().detach().cpu()))
        self.conf_max.append(float(top1.max().detach().cpu()))
        self.margin_mean.append(float((top2.values[:, 0] - top2.values[:, 1]).mean().detach().cpu()))
        self.top_ids.append(top2.indices[:, 0].detach().to("cpu"))


def decode_steps(tok, canvas_steps):
    return [tok.decode(ids, skip_special_tokens=True) for ids in canvas_steps]


def numeric_mask(tok, ids):
    mask = []
    for t in ids:
        piece = tok.decode([int(t)], skip_special_tokens=False)
        mask.append(bool(NUM_LIKE.search(piece)))
    return mask


def canvas_metrics(tok, canvas_steps):
    if not canvas_steps:
        return {}
    final_ids = canvas_steps[-1]
    n = max(1, len(final_ids))
    decoded = decode_steps(tok, canvas_steps)
    last_nums = [pred_num(x) for x in decoded]
    agree = [sum(int(a == b) for a, b in zip(ids, final_ids)) / n for ids in canvas_steps]
    tail_n = min(64, n)
    tail_agree = [
        sum(int(a == b) for a, b in zip(ids[-tail_n:], final_ids[-tail_n:])) / max(1, tail_n)
        for ids in canvas_steps
    ]
    changed = [0.0]
    numeric_changed = [0.0]
    numeric_any = [sum(numeric_mask(tok, ids)) / n for ids in canvas_steps]
    for prev, cur in zip(canvas_steps[:-1], canvas_steps[1:]):
        ch = [a != b for a, b in zip(prev, cur)]
        nm = [a or b for a, b in zip(numeric_mask(tok, prev), numeric_mask(tok, cur))]
        changed.append(sum(ch) / n)
        denom = max(1, sum(nm))
        numeric_changed.append(sum(c and m for c, m in zip(ch, nm)) / denom)
    last_num_changes = sum(a != b for a, b in zip(last_nums[:-1], last_nums[1:]))
    final_num = last_nums[-1]
    stabilize = None
    for i in range(len(last_nums)):
        if all(x == final_num for x in last_nums[i:]):
            stabilize = i
            break
    return {
        "n_steps": len(canvas_steps),
        "draft_to_final_agree": agree,
        "draft_to_final_tail64_agree": tail_agree,
        "token_change_frac": changed,
        "numeric_change_frac": numeric_changed,
        "numeric_token_frac": numeric_any,
        "last_numbers": last_nums,
        "last_number_changes": last_num_changes,
        "last_number_stabilize_step": stabilize,
        "final_ids": final_ids,
        "final_tail": decoded[-1][-1000:],
    }


def hidden_metrics(hidden_steps):
    if len(hidden_steps) < 2:
        return {}
    final = hidden_steps[-1]
    cos = [float(F.cosine_similarity(h, final, dim=0)) for h in hidden_steps]
    settle90 = next((i for i, c in enumerate(cos) if c >= 0.90), None)
    settle95 = next((i for i, c in enumerate(cos) if c >= 0.95), None)
    drift = [0.0] + [float((b - a).norm()) for a, b in zip(hidden_steps[:-1], hidden_steps[1:])]
    return {
        "hidden_cos_to_final": cos,
        "hidden_drift_l2": drift,
        "hidden_settle90_step": settle90,
        "hidden_settle95_step": settle95,
    }


def hidden_metrics_by_name(hidden_by_name):
    return {name: hidden_metrics(steps) for name, steps in hidden_by_name.items()}


def topid_metrics(top_ids):
    if len(top_ids) < 2:
        return {}
    final = top_ids[-1]
    n = max(1, int(final.numel()))
    agree = [float((ids == final).float().mean()) for ids in top_ids]
    changed = [0.0] + [float((a != b).float().mean()) for a, b in zip(top_ids[:-1], top_ids[1:])]
    settle90 = next((i for i, v in enumerate(agree) if v >= 0.90), None)
    return {
        "logit_topid_to_final_agree": agree,
        "logit_topid_change_frac": changed,
        "logit_topid_settle90_step": settle90,
        "final_top_ids": [int(x) for x in final.tolist()],
        "n_positions": n,
    }


def register_hidden_hooks(model, tap, layers):
    handles = [model.model.decoder.norm.register_forward_hook(tap.make_hidden_hook("norm"))]
    n_layers = len(model.model.decoder.layers)
    for layer in layers:
        if layer < 0 or layer >= n_layers:
            raise ValueError(f"layer {layer} is outside valid range [0, {n_layers - 1}]")
        handles.append(model.model.decoder.layers[layer].register_forward_hook(tap.make_hidden_hook(f"layer{layer}")))
    return handles


@torch.no_grad()
def rehearse(model, enc, R, canvas_len, seed, vocab, layers):
    if R <= 0:
        return None, {"R": R, "warm_used": False}
    tap = StepTap()
    handles = register_hidden_hooks(model, tap, layers)
    h2 = model.lm_head.register_forward_hook(tap.logit_hook)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    canvas = torch.randint(0, vocab, (enc["input_ids"].shape[0], canvas_len), device=model.device)
    self_cond = None
    try:
        for _ in range(R):
            out = model.forward(
                input_ids=enc["input_ids"],
                attention_mask=enc.get("attention_mask"),
                decoder_input_ids=canvas,
                self_conditioning_logits=self_cond,
            )
            self_cond = out.logits.to(model.model.decoder.embed_tokens.weight.dtype)
    finally:
        for h in handles:
            h.remove()
        h2.remove()
    # top-id stability of the warm start itself
    warm_top_ids = tap.top_ids[-1].tolist() if tap.top_ids else []
    return self_cond, {
        "R": R,
        "warm_used": True,
        "rehearsal_hidden": hidden_metrics(tap.hidden),
        "rehearsal_hidden_layers": hidden_metrics_by_name(tap.hidden_by_name),
        "rehearsal_conf_mean": tap.conf_mean,
        "rehearsal_conf_max": tap.conf_max,
        "rehearsal_margin_mean": tap.margin_mean,
        "rehearsal_logit_topid": topid_metrics(tap.top_ids),
        "warm_top_ids": warm_top_ids,
        "warm_top_ids_head": warm_top_ids[:64],
    }


@torch.no_grad()
def generate_trace(model, proc, tok, enc, seed, warm, max_new_tokens, max_steps, layers):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    streamer = DraftStreamer()
    tap = StepTap()
    handles = register_hidden_hooks(model, tap, layers)
    h2 = model.lm_head.register_forward_hook(tap.logit_hook)
    kw = {"self_conditioning_logits": warm} if warm is not None else {}
    t0 = time.time()
    try:
        out = model.generate(
            **enc,
            streamer=streamer,
            max_new_tokens=max_new_tokens,
            max_denoising_steps=max_steps,
            t_max=0.8,
            t_min=0.4,
            **kw,
        )
    finally:
        for h in handles:
            h.remove()
        h2.remove()
    wall = time.time() - t0
    seq = out.sequences if hasattr(out, "sequences") else out
    text = tok.decode(seq[0].tolist(), skip_special_tokens=True)
    tpf = getattr(out, "tokens_per_forward", None)
    return {
        "text": text,
        "wall_s": wall,
        "tokens_per_forward": float(tpf.float().mean()) if tpf is not None else None,
        "canvas": canvas_metrics(tok, streamer.steps),
        "hidden": hidden_metrics(tap.hidden),
        "hidden_layers": hidden_metrics_by_name(tap.hidden_by_name),
        "conf_mean": tap.conf_mean,
        "conf_max": tap.conf_max,
        "margin_mean": tap.margin_mean,
        "logit_topid": topid_metrics(tap.top_ids),
        "n_logit_steps": len(tap.conf_mean),
        "n_hidden_steps": len(tap.hidden),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("DLM_MODEL", DEFAULT_MODEL))
    ap.add_argument("--dataset", default="math500")
    ap.add_argument("--indices", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--Rs", nargs="+", type=int, default=[0, 4, 8])
    ap.add_argument("--layers", nargs="+", type=int, default=[8, 15, 22])
    ap.add_argument(
        "--controls",
        nargs="+",
        choices=["clean", "zero", "shuffle"],
        default=["clean"],
        help="For R>0, also run causal controls on the warm self-conditioning tensor.",
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_new_tokens", type=int, default=512)
    ap.add_argument("--max_denoising_steps", type=int, default=48)
    ap.add_argument("--out", default="outputs/dlm/rehearsal_lowlevel.json")
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(f"data/eval/{args.dataset}.jsonl")]
    print(
        f"[load] {args.model} dataset={args.dataset} idx={args.indices} "
        f"Rs={args.Rs} layers={args.layers} controls={args.controls}",
        flush=True,
    )
    proc = AutoProcessor.from_pretrained(args.model)
    cfg = DiffusionGemmaForBlockDiffusion.config_class.from_pretrained(args.model)
    dm = build_device_map(cfg.text_config.num_hidden_layers, max(1, torch.cuda.device_count()))
    model = DiffusionGemmaForBlockDiffusion.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map=dm, local_files_only=True
    ).eval()
    tok = getattr(proc, "tokenizer", proc)
    vocab = cfg.text_config.vocab_size

    result = {"cfg": vars(args), "items": []}
    for idx in args.indices:
        ex = rows[idx]
        q = ex.get("question") or ex.get("problem")
        enc = encode(proc, model, q)
        item = {
            "idx": idx,
            "question": q,
            "answer": ex.get("answer"),
            "level": ex.get("level"),
            "runs": {},
        }
        for R in args.Rs:
            warm, rehearse_info = rehearse(model, enc, R, 256, args.seed, vocab, args.layers)
            controls = ["clean"] if R <= 0 else args.controls
            for control in controls:
                if control == "clean":
                    use_warm = warm
                elif control == "zero":
                    use_warm = torch.zeros_like(warm)
                elif control == "shuffle":
                    perm = torch.randperm(warm.shape[1], device=warm.device)
                    use_warm = warm[:, perm, :]
                else:
                    raise ValueError(control)

                run = generate_trace(
                    model,
                    proc,
                    tok,
                    enc,
                    args.seed,
                    use_warm,
                    args.max_new_tokens,
                    args.max_denoising_steps,
                    args.layers,
                )
                warm_ids = rehearse_info.get("warm_top_ids") if control == "clean" else []
                final_ids = (run.get("canvas") or {}).get("final_ids") or []
                if warm_ids and final_ids:
                    run["warm_to_final_agree"] = sum(int(a == b) for a, b in zip(warm_ids, final_ids)) / max(
                        1, len(final_ids)
                    )
                ok, pred, gold = boxed_or_num(run["text"], ex.get("answer"))
                rname = f"R{R}" if control == "clean" else f"R{R}_{control}"
                run.update(
                    {
                        "ok": bool(ok),
                        "pred": pred,
                        "gold": gold,
                        "control": control,
                        "rehearsal": {**rehearse_info, "control": control},
                    }
                )
                item["runs"][rname] = run
                print(
                    f"[{args.dataset} #{idx} {rname}] ok={ok} pred={pred} gold={gold} "
                    f"tpf={run['tokens_per_forward']} steps={run['canvas'].get('n_steps')} "
                    f"warm_final_agree={run.get('warm_to_final_agree')}",
                    flush=True,
                )
        result["items"].append(item)
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        json.dump(result, open(args.out, "w"), indent=2)
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
