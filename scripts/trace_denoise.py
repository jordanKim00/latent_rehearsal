#!/usr/bin/env python
"""Log how DiffusionGemma fills its canvas at every denoising step.

DiffusionGemma generates a block ("canvas") of tokens by iteratively denoising
it: each step the sampler accepts the lowest-entropy tokens and renoises the
rest. The HF generate() loop exposes each step's current draft through a
streamer's optional ``put_draft(canvas)`` hook (see
transformers/models/diffusion_gemma/generation_diffusion_gemma.py). We attach a
custom streamer that records the canvas at every step, so we can watch the text
materialize position-by-position without modifying any model code.

Run inside the moe-dlm container:
    scripts/drun_dlm.sh python scripts/trace_denoise.py \
        --prompt "Why is the sky blue?" --max_denoising_steps 48

Outputs a per-step console log (newly-committed positions highlighted) and, with
--out, a JSON trace of every step's decoded canvas.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import torch
from transformers import AutoProcessor, DiffusionGemmaForBlockDiffusion

DEFAULT_MODEL = "/work/models/diffusiongemma-26B-A4B-it"


class CanvasTraceStreamer:
    """Streamer that captures the canvas draft emitted at each denoising step.

    DiffusionGemma's generate() calls ``put_draft(value=argmax_canvas.cpu())``
    once per denoising step (see generation_diffusion_gemma.py ~L238-241). It
    can instead send logits via ``put_draft(logits=...)`` only if the streamer
    sets ``_takes_logits = True``; we leave that False so we always receive the
    token canvas. It may also fall back to the standard ``put()/end()`` token
    protocol; we accept both so one object works on either path.
    """

    # leave False -> generate() sends token ids via put_draft(value=...)
    _takes_logits = False

    def __init__(self, processor, pad_token_id: int, mask_token_id: int | None):
        self.processor = processor
        self.pad_token_id = pad_token_id
        self.mask_token_id = mask_token_id
        self.steps: list[dict] = []
        self._t0 = time.time()

    # --- draft-aware path (the one DiffusionGemma actually uses) -------------
    def put_draft(self, value=None, logits=None) -> None:
        ids = self._to_1d_list(value)
        if ids is None:
            return
        self.steps.append(
            {
                "step": len(self.steps),
                "t_ms": round((time.time() - self._t0) * 1000, 1),
                "ids": ids,
                "committed": self._committed_positions(ids),
            }
        )

    # --- fallback token-streamer protocol -----------------------------------
    def put(self, value) -> None:  # pragma: no cover - used only if no put_draft
        self.put_draft(value)

    def end(self) -> None:
        pass

    # --- helpers ------------------------------------------------------------
    def _to_1d_list(self, canvas):
        if canvas is None:
            return None
        if isinstance(canvas, torch.Tensor):
            t = canvas.detach().to("cpu")
            if t.ndim == 2:  # (batch, canvas_len) -> first sequence
                t = t[0]
            return t.tolist()
        if isinstance(canvas, (list, tuple)):
            return list(canvas)
        return None

    def _committed_positions(self, ids):
        """A position is 'committed' once it is no longer the mask/pad sentinel."""
        sentinels = {self.pad_token_id}
        if self.mask_token_id is not None:
            sentinels.add(self.mask_token_id)
        return [i for i, tok in enumerate(ids) if tok not in sentinels]


def build_device_map(n_layers: int, n_gpu: int) -> dict:
    """Explicit layer-to-GPU map for DiffusionGemma.

    transformers 5.12 + accelerate 1.14 fail to dispatch this model with
    device_map="auto": infer_auto_device_map() hits an IndexError on the model's
    tie metadata and every parameter is left on the 'meta' device, which then
    blows up generate() with "Tensor.item() cannot be called on meta tensors".
    We sidestep that by mapping the encoder/decoder text layers across GPUs by
    hand and pinning the small shared modules (embeddings, norms, lm_head, the
    1.1 GB vision tower) to GPU 0. Verified to load ~20 GB per GPU on 4x3090.
    """
    dm = {}
    # Everything that is not a transformer layer (embeddings, norms, rotary,
    # vision tower, the diffusion self-conditioning head, vision projection,
    # lm_head, ...) stays on GPU 0. We pin the known small/shared modules here
    # explicitly and the layers below; check_device_map() requires *every*
    # parameter to be covered, so anything new must be added here.
    for k in (
        "model.encoder.vision_tower",
        "model.encoder.embed_vision",
        "model.encoder.language_model.embed_tokens",
        "model.encoder.language_model.norm",
        "model.encoder.language_model.rotary_emb",
        "model.decoder.embed_tokens",
        "model.decoder.norm",
        "model.decoder.rotary_emb",
        "model.decoder.self_conditioning",
        "lm_head",
    ):
        dm[k] = 0
    for i in range(n_layers):
        g = i * n_gpu // n_layers
        dm[f"model.encoder.language_model.layers.{i}"] = g
        dm[f"model.decoder.layers.{i}"] = g
    return dm


def _resolve_mask_token_id(processor, model) -> int | None:
    """Best-effort lookup of the canvas mask/sentinel id used before commit."""
    gen = getattr(model, "generation_config", None)
    for attr in ("mask_token_id", "canvas_mask_token_id"):
        v = getattr(gen, attr, None)
        if isinstance(v, int):
            return v
    tok = getattr(processor, "tokenizer", processor)
    return getattr(tok, "mask_token_id", None)


def _render_step(processor, prev_ids, step, mask_token_id, pad_token_id):
    """One-line view of a step: decoded text with newly committed tokens marked."""
    tok = getattr(processor, "tokenizer", processor)
    ids = step["ids"]
    prev_committed = set(
        i for i, t in enumerate(prev_ids or []) if t not in {mask_token_id, pad_token_id}
    )
    pieces = []
    for i, t in enumerate(ids):
        if t in {mask_token_id, pad_token_id}:
            pieces.append("·")  # still masked
            continue
        piece = tok.decode([t], skip_special_tokens=False)
        piece = piece.replace("\n", "\\n")
        if i not in prev_committed:
            piece = f"[{piece}]"  # newly committed this step
        pieces.append(piece)
    n_committed = len(step["committed"])
    return f"  step {step['step']:>2} | {n_committed:>3} tok | {''.join(pieces)}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("DLM_MODEL", DEFAULT_MODEL))
    ap.add_argument("--prompt", default="Why is the sky blue? Answer in one sentence.")
    ap.add_argument("--max_new_tokens", type=int, default=128)
    ap.add_argument("--max_denoising_steps", type=int, default=48)
    ap.add_argument("--think", action="store_true", help="enable thinking mode")
    ap.add_argument("--out", default=None, help="path to write JSON trace")
    ap.add_argument("--dtype", default="bfloat16")
    args = ap.parse_args()

    print(f"[load] {args.model}  (dtype={args.dtype})", flush=True)
    processor = AutoProcessor.from_pretrained(args.model)

    cfg = DiffusionGemmaForBlockDiffusion.config_class.from_pretrained(args.model)
    n_layers = cfg.text_config.num_hidden_layers
    n_gpu = max(1, torch.cuda.device_count())
    device_map = build_device_map(n_layers, n_gpu)
    print(f"[load] explicit device_map over {n_gpu} gpu(s), {n_layers} layers", flush=True)

    model = DiffusionGemmaForBlockDiffusion.from_pretrained(
        args.model,
        dtype=getattr(torch, args.dtype),
        device_map=device_map,
        local_files_only=True,
    )
    model.eval()

    pad_token_id = getattr(model.config, "pad_token_id", 0) or 0
    mask_token_id = _resolve_mask_token_id(processor, model)
    print(f"[ids] pad={pad_token_id} mask={mask_token_id}", flush=True)

    # Thinking mode: the model card enables it by putting <|think|> at the start
    # of the *system prompt* (a system-role message), not via a generate() arg.
    messages = []
    if args.think:
        messages.append({"role": "system", "content": "<|think|>"})
    messages.append({"role": "user", "content": args.prompt})
    enc = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)

    streamer = CanvasTraceStreamer(processor, pad_token_id, mask_token_id)

    print(f"\n[prompt] {args.prompt!r}\n[generate] max_denoising_steps={args.max_denoising_steps}\n", flush=True)
    t0 = time.time()
    with torch.no_grad():
        out = model.generate(
            **enc,
            streamer=streamer,
            max_new_tokens=args.max_new_tokens,
            max_denoising_steps=args.max_denoising_steps,
        )
    dt = time.time() - t0

    tok = getattr(processor, "tokenizer", processor)
    print("=" * 80)
    print("PER-STEP CANVAS (· = masked, [x] = committed this step)")
    print("=" * 80)
    prev = None
    for step in streamer.steps:
        print(_render_step(processor, prev, step, mask_token_id, pad_token_id), flush=True)
        prev = step["ids"]

    seq = out.sequences if hasattr(out, "sequences") else out
    final = tok.decode(seq[0], skip_special_tokens=True)
    print("=" * 80)
    print(f"[final] {final}")
    print(f"[stats] {len(streamer.steps)} steps captured | {dt:.2f}s wall")
    if hasattr(out, "tokens_per_forward"):
        print(f"[stats] tokens_per_forward={out.tokens_per_forward}")

    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(
                {
                    "prompt": args.prompt,
                    "model": args.model,
                    "max_denoising_steps": args.max_denoising_steps,
                    "wall_s": dt,
                    "final": final,
                    "steps": streamer.steps,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )
        print(f"[out] wrote {args.out}")


if __name__ == "__main__":
    main()
