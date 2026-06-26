#!/usr/bin/env python
"""Train the Latent Rehearsal Planner (LRP) over a FROZEN DiffusionGemma.

Design: docs/dlm/LATENT_REHEARSAL_DESIGN.md. generate() is @torch.no_grad, so we
train with a MANUAL denoising unroll calling model.forward (grad ON). Backbone is
frozen; only src/latent_rehearsal.LatentRehearsalPlanner is optimised. We reward
the planner for making the answer tokens recoverable in FEWER steps: we unroll a
short K-step denoising trajectory where the planner injects a conditioning bias via
the self_conditioning channel each step, and apply CE on the gold answer tokens at
every step (so earlier recovery = lower loss).

This is a FIRST training loop intended to pass the G2 gate (does a tiny trained
planner beat base on accuracy-vs-steps on held-out items). Kept deliberately small.

Run inside moe-dlm:
    scripts/dlm/drun_dlm.sh python scripts/dlm/train_lrp.py --steps 200 --K 4 --bs 1
"""
from __future__ import annotations

import argparse
import json
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, "src")
from latent_rehearsal import LatentRehearsalPlanner  # noqa: E402
from transformers import AutoProcessor, DiffusionGemmaForBlockDiffusion  # noqa: E402
from trace_denoise import build_device_map, DEFAULT_MODEL  # noqa: E402


def load_model():
    proc = AutoProcessor.from_pretrained(DEFAULT_MODEL)
    cfg = DiffusionGemmaForBlockDiffusion.config_class.from_pretrained(DEFAULT_MODEL)
    dm = build_device_map(cfg.text_config.num_hidden_layers, max(1, torch.cuda.device_count()))
    model = DiffusionGemmaForBlockDiffusion.from_pretrained(
        DEFAULT_MODEL, dtype=torch.bfloat16, device_map=dm, local_files_only=True).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    tok = getattr(proc, "tokenizer", proc)
    return model, proc, tok, cfg


def encode_target(proc, model, tok, question, target_ids, canvas_len):
    """Self-distillation: encode the prompt; the target canvas is the base model's OWN
    generated token ids (REACHABLE by construction, unlike SFT completion). answer_mask
    excludes pad positions so CE only covers the real generated answer tokens."""
    msgs = [{"role": "system", "content": "<|think|>"}, {"role": "user", "content": question}]
    enc = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                   return_dict=True, return_tensors="pt").to(model.device)
    pad = tok.pad_token_id or 0
    target = torch.full((canvas_len,), pad, dtype=torch.long, device=model.device)
    ids = target_ids[:canvas_len]
    L = len(ids)
    target[:L] = torch.tensor(ids, dtype=torch.long, device=model.device)
    answer_mask = torch.zeros(canvas_len, dtype=torch.bool, device=model.device)
    # supervise only non-pad generated positions (the base's actual answer)
    answer_mask[:L] = target[:L] != pad
    return enc, target.unsqueeze(0), answer_mask.unsqueeze(0)


def unroll_loss(model, planner, enc, target, answer_mask, K, vocab, canvas_len, seed,
                ponder=0.02, R_teacher=4, kl_T=0.5):
    """TEACHER-DISTILLATION training (alignment-free; supersedes position-wise CE).

    Position-wise CE is the WRONG loss here: the diffusion model places the same answer
    tokens at DIFFERENT canvas positions across runs, so a token shift explodes CE even
    when content is right (verified, diag_train.py). Instead we distill at the LOGIT
    distribution level at a SHARED state, so positions correspond by construction:

      teacher z* : run the base (NO planner) for R_teacher decode-free rehearsal
                   forwards on the random canvas -> its self_conditioning logits. This
                   is exactly the untrained fixed-R warm-start (already +4pp). no_grad.
      student z  : run the base for ONE planner-conditioned rehearsal forward -> the
                   planner's conditioned logits. grad ON.
      loss       : KL( student || sharpen(z*, kl_T) ) at the SAME canvas — teach the
                   planner to reach the multi-step warm-start in ONE step (=> the step
                   saving) and to be at least as confident (sharpen).

    Adaptive depth: the halt head still emits p_stop per student step so we can stop
    early on easy items (fewer breaks). We do K student steps and distill each toward
    the teacher; the expected-over-halt KL + ponder cost trains the controller.

    Hidden via hook on decoder.norm. Planner writes hidden-space delta; vocab via frozen
    lm_head (no 262k matrix in the trainable module)."""
    B = enc["input_ids"].shape[0]
    device = model.device
    dtype = model.model.decoder.embed_tokens.weight.dtype
    planner.reset(B, device, dtype)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    canvas = torch.randint(0, vocab, (B, canvas_len), device=device)

    cap = {}
    handle = model.model.decoder.norm.register_forward_hook(
        lambda m, i, o: cap.__setitem__("h", o[0] if isinstance(o, tuple) else o))
    try:
        # ===== TEACHER: untrained fixed-R warm-start logits at this canvas (no_grad) =====
        with torch.no_grad():
            t_self = None
            for _ in range(R_teacher):
                model.forward(input_ids=enc["input_ids"], attention_mask=enc.get("attention_mask"),
                              decoder_input_ids=canvas, self_conditioning_logits=t_self)
                t_logits = model.lm_head(cap["h"].to(dtype))
                t_self = t_logits.to(dtype)
            teacher = (t_logits.float() / kl_T).log_softmax(-1)        # sharpened teacher [B,L,V]

        # ===== STUDENT: K planner-conditioned steps, each distilled toward teacher =====
        s_self = None
        step_kls, p_stops = [], []
        for k in range(K):
            model.forward(input_ids=enc["input_ids"], attention_mask=enc.get("attention_mask"),
                          decoder_input_ids=canvas, self_conditioning_logits=s_self)
            read_h = cap["h"]
            delta_h, p_stop = planner.step(read_h.to(dtype), return_halt=True)
            s_logits = model.lm_head((read_h + delta_h).to(dtype)).float()   # [B,L,V] grad ON
            student = s_logits.log_softmax(-1)
            # KL(teacher || student) averaged over positions (forward KL: cover teacher mass)
            kl = F.kl_div(student, teacher, log_target=True, reduction="none").sum(-1).mean()
            step_kls.append(kl)
            p_stops.append(p_stop[0] if k < K - 1 else torch.ones_like(p_stop[0]))
            with torch.no_grad():
                s_self = s_logits.to(dtype)
    finally:
        handle.remove()

    remain = torch.ones((), device=device)
    halt_w, exp_steps = [], torch.zeros((), device=device)
    for k, ps in enumerate(p_stops):
        w = remain * ps
        halt_w.append(w); exp_steps = exp_steps + w * (k + 1); remain = remain * (1 - ps)
    loss = sum(w * kl for w, kl in zip(halt_w, step_kls)) + ponder * exp_steps
    return loss, float(exp_steps), float(step_kls[-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--bs", type=int, default=1)
    ap.add_argument("--canvas_len", type=int, default=256)
    ap.add_argument("--n_slots", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--data", default="data/train/selfdistill_gsm8k.jsonl")
    ap.add_argument("--max_ans_tokens", type=int, default=200,
                    help="cap supervised answer length so CE is well-conditioned")
    ap.add_argument("--ckpt", default="outputs/dlm/lrp_planner.pt")
    args = ap.parse_args()

    model, proc, tok, cfg = load_model()
    vocab = cfg.text_config.vocab_size
    hidden = cfg.text_config.hidden_size
    print(f"[load] vocab={vocab} hidden={hidden}", flush=True)

    planner = LatentRehearsalPlanner(hidden_size=hidden, vocab_size=vocab,
                                     n_slots=args.n_slots).to(model.device).to(torch.bfloat16)
    planner.train()
    opt = torch.optim.AdamW([p for p in planner.parameters() if p.requires_grad], lr=args.lr)
    n_params = sum(p.numel() for p in planner.parameters() if p.requires_grad)
    print(f"[planner] trainable params={n_params/1e6:.2f}M", flush=True)

    # SELF-DISTILLATION data: targets are the base model's own generations (reachable
    # by construction). Each row: {question, target_ids, gen_text}.
    data = []
    for line in open(args.data):
        d = json.loads(line)
        ids = d.get("target_ids")
        if ids and len(ids) >= 2:
            d["target_ids"] = ids[: args.max_ans_tokens]
            data.append(d)
    print(f"[data] loaded {len(data)} self-distill targets from {args.data}", flush=True)

    losses, esteps = [], []
    for step in range(args.steps):
        ex = data[step % len(data)]
        enc, target, amask = encode_target(proc, model, tok, ex["question"],
                                            ex["target_ids"], args.canvas_len)
        loss, exp_steps, final_ce = unroll_loss(
            model, planner, enc, target, amask, args.K, vocab, args.canvas_len, args.seed)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(planner.parameters(), 1.0)
        opt.step()
        losses.append(float(loss)); esteps.append(exp_steps)
        if (step + 1) % 10 == 0:
            avg = sum(losses[-10:]) / len(losses[-10:])
            es = sum(esteps[-10:]) / len(esteps[-10:])
            print(f"  step {step+1}/{args.steps} loss={avg:.4f} E[steps]={es:.2f} "
                  f"mem={torch.cuda.max_memory_allocated()/1e9:.1f}GB", flush=True)

    torch.save({"planner": planner.state_dict(), "args": vars(args)}, args.ckpt)
    print(f"\n[done] final loss={sum(losses[-20:])/min(20,len(losses)):.4f}", flush=True)
    print(f"wrote {args.ckpt}", flush=True)


if __name__ == "__main__":
    main()
