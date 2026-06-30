"""lm-eval adapter for DiffusionGemma-26B-A4B with optional latent REHEARSAL warm-start.

Registered as model "diffgemma". Key arg: rehearse_R (0 = base, 4 = our method).
At rehearse_R>0 we run R decode-free forwards recycling self_conditioning_logits, then
warm-start model.generate() with that — exactly scripts/g1_confirm.py, but inside
lm-eval so we get standard scoring for math500/ifeval/humaneval/gpqa/arc/mmlu.

model_args example:
  pretrained=/work/models/diffusiongemma-26B-A4B-it,rehearse_R=4,max_new_tokens=512,
  max_denoising_steps=48,t_max=0.8,t_min=0.4,dtype=bfloat16
"""
from __future__ import annotations
from typing import List, Optional, Type, TypeVar

import torch
from tqdm import tqdm

from lm_eval.api.instance import Instance
from lm_eval.api.model import LM
from lm_eval.api.registry import register_model
from lm_eval import utils

T = TypeVar("T", bound="DiffGemma")


def _build_device_map(n_layers, n_gpu):
    """The VERIFIED map from scripts/trace_denoise.build_device_map — must cover the
    decoder.self_conditioning head and use the encoder.language_model.layers / decoder.
    layers naming, else accelerate's check_device_map() rejects it."""
    dm = {}
    for k in (
        "model.encoder.vision_tower", "model.encoder.embed_vision",
        "model.encoder.language_model.embed_tokens", "model.encoder.language_model.norm",
        "model.encoder.language_model.rotary_emb",
        "model.decoder.embed_tokens", "model.decoder.norm", "model.decoder.rotary_emb",
        "model.decoder.self_conditioning", "lm_head",
    ):
        dm[k] = 0
    for i in range(n_layers):
        g = i * n_gpu // n_layers
        dm[f"model.encoder.language_model.layers.{i}"] = g
        dm[f"model.decoder.layers.{i}"] = g
    return dm


@register_model("diffgemma")
class DiffGemma(LM):
    def __init__(self, pretrained: str, rehearse_R: int = 0,
                 max_new_tokens: int = 512, max_denoising_steps: int = 48,
                 t_max: float = 0.8, t_min: float = 0.4, dtype: str = "bfloat16",
                 seed: int = 42, batch_size: int = 1, max_prompt_len: int = 1536,
                 **kwargs):
        super().__init__()
        self.rehearse_R = int(rehearse_R)
        self.max_new_tokens = int(max_new_tokens)
        self.max_denoising_steps = int(max_denoising_steps)
        self.t_max = float(t_max); self.t_min = float(t_min)
        self.seed = int(seed); self._batch_size = int(batch_size)
        self.max_prompt_len = int(max_prompt_len)
        self._tpf = []  # per-run actual tokens_per_forward (real decode-cost log)

        from transformers import AutoProcessor, DiffusionGemmaForBlockDiffusion
        self.proc = AutoProcessor.from_pretrained(pretrained)
        cfg = DiffusionGemmaForBlockDiffusion.config_class.from_pretrained(pretrained)
        ngpu = max(1, torch.cuda.device_count())
        dm = _build_device_map(cfg.text_config.num_hidden_layers, ngpu)
        td = torch.bfloat16 if "bf" in dtype else torch.float16
        self.model = DiffusionGemmaForBlockDiffusion.from_pretrained(
            pretrained, dtype=td, device_map=dm, local_files_only=True).eval()
        self.tok = getattr(self.proc, "tokenizer", self.proc)
        self.vocab = cfg.text_config.vocab_size
        self._dtype = self.model.model.decoder.embed_tokens.weight.dtype
        self._device = self.model.device

    # ---- lm-eval plumbing ----
    @property
    def batch_size(self): return self._batch_size
    @property
    def device(self): return self._device
    @property
    def rank(self): return 0
    @property
    def world_size(self): return 1

    @classmethod
    def create_from_arg_string(cls: Type[T], arg_string, additional_config=None) -> T:
        args = utils.simple_parse_args_string(arg_string)
        extra = {k: v for k, v in (additional_config or {}).items() if v is not None}
        return cls(**args, **extra)

    def apply_chat_template(self, chat_history, add_generation_prompt: bool = True) -> str:
        # DiffusionGemma uses a <|think|> system turn (matches our pipeline)
        msgs = [{"role": "system", "content": "<|think|>"}] + list(chat_history)
        return self.proc.apply_chat_template(msgs, tokenize=False,
                                             add_generation_prompt=add_generation_prompt)

    @property
    def tokenizer_name(self) -> str:
        return self.tok.name_or_path.replace("/", "__")

    # ---- rehearsal + generation ----
    @torch.no_grad()
    def _rehearse(self, enc):
        if self.rehearse_R <= 0:
            return None
        torch.manual_seed(self.seed); torch.cuda.manual_seed_all(self.seed)
        canvas = torch.randint(0, self.vocab, (1, 256), device=self.device)
        sc = None
        for _ in range(self.rehearse_R):
            out = self.model.forward(input_ids=enc["input_ids"],
                                     attention_mask=enc.get("attention_mask"),
                                     decoder_input_ids=canvas, self_conditioning_logits=sc)
            sc = out.logits.to(self._dtype)
        return sc

    @torch.no_grad()
    def _generate_one(self, context: str) -> str:
        enc = self.proc(text=context, return_tensors="pt").to(self.device) \
            if False else self.tok(context, return_tensors="pt").to(self.device)
        enc = {"input_ids": enc["input_ids"], "attention_mask": enc.get("attention_mask")}
        warm = self._rehearse(enc)
        torch.manual_seed(self.seed); torch.cuda.manual_seed_all(self.seed)
        kw = {"self_conditioning_logits": warm} if warm is not None else {}
        out = self.model.generate(**enc, max_new_tokens=self.max_new_tokens,
                                  max_denoising_steps=self.max_denoising_steps,
                                  t_max=self.t_max, t_min=self.t_min, **kw)
        seq = out.sequences if hasattr(out, "sequences") else out
        # record ACTUAL decode efficiency (real NFE proxy): tokens_per_forward. The model
        # early-stops dynamically, so this is the true per-item compute, needed for a correct
        # matched-NFE / step-efficiency analysis (max_denoising_steps is only an upper bound).
        tpf = getattr(out, "tokens_per_forward", None)
        if tpf is not None:
            try:
                self._tpf.append(float(tpf.float().mean()))
            except Exception:
                pass
        gen = seq[0, enc["input_ids"].shape[1]:].tolist()
        return self.tok.decode(gen, skip_special_tokens=True)

    def generate_until(self, requests: List[Instance], disable_tqdm: bool = False):
        import sys, json as _json
        self._tpf = []
        res = []
        for req in tqdm(requests, disable=disable_tqdm, desc=f"diffgemma R={self.rehearse_R}"):
            context, gen_args = req.arguments
            text = self._generate_one(context)
            for s in gen_args.get("until", []):
                text = text.split(s)[0]
            res.append(text)
        # emit the average tokens_per_forward so the harness log captures real decode cost.
        if self._tpf:
            avg = sum(self._tpf) / len(self._tpf)
            sys.stderr.write(f"[diffgemma R={self.rehearse_R}] mean_tokens_per_forward="
                             f"{avg:.4f} over n={len(self._tpf)} "
                             f"(higher = fewer decode passes)\n")
            sys.stderr.flush()
        return res

    def loglikelihood(self, requests, disable_tqdm: bool = False):
        raise NotImplementedError("diffgemma: MC/loglikelihood not supported; use generative tasks")

    def loglikelihood_rolling(self, requests, disable_tqdm: bool = False):
        raise NotImplementedError
