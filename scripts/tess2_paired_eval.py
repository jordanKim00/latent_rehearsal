"""Paired TESS-2 evaluation for base/raw/cold-anchored opening on local JSONL tasks.

This is intentionally separate from lm-eval: math500 needs paired fix/break accounting
under our boxed-or-last-number grader, and all methods must share the same initial
simplex/noise RNG per item. The model is loaded once, then each item is generated with:

  base: previous_pred = zero
  raw:  R-step rehearsal, open = s_R
  cold: R-step rehearsal, open = c + alpha * (s_R - c)

For cold, R is the total opening-forward budget; alpha=1 recovers raw with the same NFE.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

import torch
import torch.nn.functional as F

import transformers.utils as _tu
for _n in ["FLAX_WEIGHTS_NAME", "TF_WEIGHTS_NAME", "TF2_WEIGHTS_NAME"]:
    if not hasattr(_tu, _n):
        setattr(_tu, _n, "model.placeholder")

sys.path.insert(0, "/work/external/tess-2")
from sdlm.models.mistral.modeling_mistral import MistralForDiffusionLM  # noqa: E402
from sdlm.models.mistral.configuration_mistral import MistralDiffusionConfig  # noqa: E402
from sdlm.schedulers.scheduling_simplex_ddpm import TokenWiseSimplexDDPMScheduler  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

MODEL = "/work/models/tess2-v0.1"
ANS = re.compile(r"-?\d[\d,]*\.?\d*")


def pred_num(t):
    n = ANS.findall(str(t).replace(",", ""))
    return n[-1].rstrip(".") if n else None


def gold_num(a):
    n = ANS.findall(str(a).replace(",", ""))
    return n[-1].rstrip(".") if n else str(a).strip()


def boxed_or_num(text, answer):
    boxed = re.findall(r"\\boxed\{([^}]*)\}", str(text))
    if boxed and boxed[-1].strip() == str(answer).strip():
        return True
    return pred_num(text) == gold_num(answer)


def convert_to_simplex(token_ids, simplex_value, vocab_size):
    return 2 * simplex_value * F.one_hot(token_ids, vocab_size) - simplex_value


def sample_logits(sampling_type, logits, top_p, temperature):
    if sampling_type == "top_p":
        logits = logits / temperature
        probs = F.softmax(logits, dim=-1)
        if top_p is not None:
            sp, si = torch.sort(probs, dim=-1, descending=True)
            cum = torch.cumsum(sp, dim=-1)
            keep = cum < top_p
            keep[..., 1:] = keep[..., :-1].clone()
            keep[..., 0] = 1
            keep = keep.scatter(dim=2, index=si, src=keep)
            logits = logits.masked_fill(keep == 0, -float("Inf"))
        return torch.distributions.categorical.Categorical(logits=logits).sample()
    return torch.argmax(logits, dim=-1)


def logits_projection(logits, sampling_type, top_p, simplex_value, temperature):
    tid = sample_logits(sampling_type, logits, top_p, temperature)
    return convert_to_simplex(tid, simplex_value, vocab_size=logits.shape[2])


def self_condition_preds(sc, logits, proj):
    if sc in ["logits", "logits_addition", "logits_mean", "logits_max", "logits_multiply"]:
        return logits.detach()
    if sc in ["logits_with_projection", "logits_with_projection_addition"]:
        return proj(logits.detach())
    raise NotImplementedError(sc)


def scale(x, s):
    return x / s


def load(steps, dtype=torch.float32):
    cfg = MistralDiffusionConfig.from_pretrained(MODEL)
    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token_id is None:
        tok.pad_token_id = cfg.pad_token_id
    ngpu = torch.cuda.device_count()
    if dtype == torch.float32 and ngpu > 1:
        dm = {k: 0 for k in ("model.embed_tokens", "model.norm", "model.rotary_emb",
                             "lm_head", "timestep_embed")}
        for i in range(cfg.num_hidden_layers):
            dm[f"model.layers.{i}"] = i * ngpu // cfg.num_hidden_layers
        model = MistralForDiffusionLM.from_pretrained(
            MODEL, config=cfg, dtype=dtype, device_map=dm).eval()
    else:
        model = MistralForDiffusionLM.from_pretrained(
            MODEL, config=cfg, dtype=dtype).to("cuda:0").eval()
    scheduler = TokenWiseSimplexDDPMScheduler(
        num_train_timesteps=steps, beta_schedule="squaredcos_improved_ddpm",
        simplex_value=5.0, clip_sample=False, device=torch.device("cuda:0"))
    return tok, model, scheduler


@torch.no_grad()
def opening_prev(model, scheduler, input_ids, span_mask, simplex, proj, R, alpha, tau, dt):
    prev0 = torch.zeros_like(simplex) if model.config.self_condition else None
    if R <= 0 or model.config.self_condition is None:
        return prev0
    dev = simplex.device
    seq_len = input_ids.shape[1]
    t0s = scale(torch.tensor([scheduler.timesteps[0]], device=dev).expand(1, seq_len),
                len(scheduler))

    def f(prev):
        out = model(input_ids=input_ids, span_mask=span_mask, simplex=simplex,
                    timesteps=t0s, previous_pred=prev, reduce_loss="none")
        return self_condition_preds(model.config.self_condition, out.logits, proj).to(dt)

    c = f(prev0)
    s = c
    for _ in range(max(0, R - 1)):
        s = f(s)
    if alpha == 1.0 and tau == 1.0:
        return s
    opened = c + alpha * (s - c)
    if tau != 1.0:
        opened = opened / tau
    return opened.to(dt)


@torch.no_grad()
def generate(model, tok, scheduler, prompt, seed, R=0, alpha=1.0, tau=1.0,
             gen_length=200, simplex_value=5.0, top_p=0.99, temperature=1.0,
             sampling_type="top_p"):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    dev = torch.device("cuda:0")
    dt = model.dtype
    pid = tok(prompt, return_tensors="pt").input_ids.to(dev)
    plen = pid.shape[1]
    seq_len = plen + gen_length
    input_ids = torch.full((1, seq_len), tok.pad_token_id, dtype=torch.long, device=dev)
    input_ids[:, :plen] = pid
    span_mask = torch.zeros((1, seq_len), dtype=torch.bool, device=dev)
    span_mask[:, plen:] = True

    shape = (1, seq_len, model.config.vocab_size)
    proj = lambda x: logits_projection(x, sampling_type, top_p, simplex_value, temperature)
    simplex = simplex_value * torch.randn(shape, device=dev, dtype=dt)
    prev = opening_prev(model, scheduler, input_ids, span_mask, simplex, proj, R, alpha, tau, dt)

    forwards = 0
    for t in scheduler.timesteps:
        te = torch.tensor([t], device=dev).expand(1, seq_len)
        out = model(input_ids=input_ids, span_mask=span_mask, simplex=simplex,
                    timesteps=scale(te, len(scheduler)),
                    previous_pred=prev if model.config.self_condition else None,
                    reduce_loss="none")
        forwards += 1
        logits = out.logits
        if model.config.self_condition is not None:
            prev = self_condition_preds(model.config.self_condition, logits, proj)
        noise = simplex_value * torch.randn(shape, device=dev, dtype=dt)
        simplex = scheduler.step(proj(logits), te, te - 1, noise).prev_sample

    tokens = out.logits.argmax(-1)[0]
    return tok.decode(tokens[plen:].tolist(), skip_special_tokens=True), forwards


def format_prompt(tok, question):
    try:
        return tok.apply_chat_template(
            [{"role": "user", "content": question}],
            tokenize=False,
            add_generation_prompt=True,
        )
    except Exception:
        return f"{question}\nAnswer:"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="math500")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--R", type=int, default=4)
    ap.add_argument("--alpha", type=float, default=0.75)
    ap.add_argument("--tau", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--gen_length", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    out = args.out or f"outputs/dlm/tess2_paired/{args.dataset}_R{args.R}_a{args.alpha}.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    rows_path = out.replace(".json", ".jsonl")

    print(f"[load] {MODEL} dataset={args.dataset} n={args.n} R={args.R} alpha={args.alpha}",
          flush=True)
    tok, model, scheduler = load(args.steps)
    print(f"[cfg] self_condition={model.config.self_condition}", flush=True)
    data = [json.loads(l) for l in open(f"data/eval/{args.dataset}.jsonl")]
    data = data[args.offset: args.offset + args.n]

    methods = [
        ("base", 0, 1.0, 1.0),
        ("raw", args.R, 1.0, 1.0),
        ("cold", args.R, args.alpha, args.tau),
    ]
    correct = {m[0]: 0 for m in methods}
    fix = {"raw": 0, "cold": 0}
    brk = {"raw": 0, "cold": 0}
    total_forwards = {m[0]: 0 for m in methods}

    with open(rows_path, "w") as wf:
        for i, ex in enumerate(data):
            q = ex.get("question") or ex.get("problem")
            prompt = format_prompt(tok, q)
            item_seed = args.seed + args.offset + i
            rec = {"idx": args.offset + i, "question": q, "answer": ex["answer"], "seed": item_seed}
            oks = {}
            for name, R, alpha, tau in methods:
                text, fw = generate(model, tok, scheduler, prompt, item_seed, R=R, alpha=alpha,
                                    tau=tau, gen_length=args.gen_length)
                ok = boxed_or_num(text, ex["answer"])
                correct[name] += int(ok)
                total_forwards[name] += fw + R
                oks[name] = ok
                rec[name] = {"pred_num": pred_num(text), "ok": ok, "text": text, "forwards": fw + R}
            for name in ("raw", "cold"):
                if oks[name] and not oks["base"]:
                    fix[name] += 1
                if (not oks[name]) and oks["base"]:
                    brk[name] += 1
            wf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if (i + 1) % 10 == 0 or i + 1 == len(data):
                n = i + 1
                print(f"  {n}/{len(data)} "
                      f"base={correct['base']/n:.3f} raw={correct['raw']/n:.3f} "
                      f"cold={correct['cold']/n:.3f} "
                      f"raw_fix/brk={fix['raw']}/{brk['raw']} "
                      f"cold_fix/brk={fix['cold']}/{brk['cold']}", flush=True)

    n = len(data)
    res = {
        "dataset": args.dataset, "n": n, "R": args.R, "alpha": args.alpha, "tau": args.tau,
        "steps": args.steps, "gen_length": args.gen_length,
        "acc": {k: correct[k] / n for k in correct},
        "delta_pp": {k: 100 * (correct[k] - correct["base"]) / n for k in ("raw", "cold")},
        "fix": fix, "break": brk,
        "net": {k: fix[k] - brk[k] for k in ("raw", "cold")},
        "mean_forwards": {k: total_forwards[k] / n for k in total_forwards},
        "rows": rows_path,
    }
    json.dump(res, open(out, "w"), indent=2, ensure_ascii=False)
    print(f"[result] {json.dumps(res, ensure_ascii=False)}", flush=True)


if __name__ == "__main__":
    main()
