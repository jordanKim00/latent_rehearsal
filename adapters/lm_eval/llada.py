"""lm-eval adapter for LLaDA-8B-Instruct with optional latent REHEARSAL warm-start.

Registered as model "llada". Cross-model generalization test for our rehearsal method:
LLaDA is PURE masked diffusion with NO self_conditioning channel, so the warm start is
re-expressed in the CANVAS state — we run R decode-free forwards on the masked canvas and
pre-fill the most-confident gen slots before the real (official block) decoding.

Base path is the FAITHFUL official LLaDA recipe (semi-autoregressive block decoding with
low-confidence remasking, per ML-GSAI/LLaDA generate.py), so rehearse_R=0 == real LLaDA.
rehearse_R>0 adds only the canvas warm-start. Mirrors diffgemma.py.

model_args example:
  pretrained=/work/models/LLaDA-8B-Instruct,rehearse_R=4,gen_length=256,block_length=32,
  steps=128,rehearse_frac=0.25,dtype=bfloat16
"""
from __future__ import annotations
from typing import List, Type, TypeVar

import torch
import transformers
from tqdm import tqdm

from lm_eval.api.instance import Instance
from lm_eval.api.model import LM
from lm_eval.api.registry import register_model
from lm_eval import utils

T = TypeVar("T", bound="LLaDA")
MASK_ID = 126336

# NOTE: do NOT set a getter-only `property` for all_tied_weights_keys on the global
# transformers.PreTrainedModel — tf 5.12's post_init does `self.all_tied_weights_keys = ...`
# on EVERY model, so a property without a setter breaks unrelated models (e.g. TESS-2's
# MistralModel sharing this process). We patch ONLY the LLaDA class, with a plain
# settable class attribute (not a property).


def _patch_llada_class(cls):
    """Patch the RESOLVED dynamic LLaDA class for transformers 5.12: tolerate the new
    tie_weights(missing_keys=...) signature and provide a SETTABLE all_tied_weights_keys
    default (post_init assigns to it, so it must not be a getter-only property)."""
    orig = cls.tie_weights
    def tie_weights(self, *a, **kw):
        try:
            return orig(self)
        except TypeError:
            return None
    cls.tie_weights = tie_weights
    if "all_tied_weights_keys" not in cls.__dict__:
        cls.all_tied_weights_keys = {}   # plain class attr → instance assignment works
    return cls


def _add_gumbel_noise(logits, temperature):
    if temperature == 0:
        return logits
    noise = torch.rand_like(logits)
    g = -torch.log(-torch.log(noise + 1e-9) + 1e-9)
    return logits / temperature + g


def _sched(n_mask, steps):
    base = n_mask // steps; rem = n_mask % steps
    out = [base] * steps
    for i in range(rem):
        out[i] += 1
    return out


@register_model("llada")
class LLaDA(LM):
    def __init__(self, pretrained: str, rehearse_R: int = 0, gen_length: int = 256,
                 block_length: int = 32, steps: int = 128, rehearse_frac: float = 0.25,
                 temperature: float = 0.0, dtype: str = "bfloat16",
                 batch_size: int = 1, **kwargs):
        super().__init__()
        self.rehearse_R = int(rehearse_R)
        self.gen_length = int(gen_length)
        self.block_length = int(block_length)
        self.steps = int(steps)
        self.rehearse_frac = float(rehearse_frac)
        self.temperature = float(temperature)
        self._batch_size = int(batch_size)

        from transformers import AutoTokenizer
        from transformers.models.auto.configuration_auto import AutoConfig
        from transformers.dynamic_module_utils import get_class_from_dynamic_module
        self.tok = AutoTokenizer.from_pretrained(pretrained, trust_remote_code=True)
        cfg = AutoConfig.from_pretrained(pretrained, trust_remote_code=True)
        cls = get_class_from_dynamic_module(cfg.auto_map["AutoModel"], pretrained)
        _patch_llada_class(cls)
        td = torch.bfloat16 if "bf" in dtype else torch.float16
        self.model = cls.from_pretrained(pretrained, trust_remote_code=True,
                                         dtype=td).to("cuda:0").eval()
        if not hasattr(self.model.config, "use_cache"):
            self.model.config.use_cache = False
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
        return self.tok.apply_chat_template(list(chat_history), tokenize=False,
                                            add_generation_prompt=add_generation_prompt)

    @property
    def tokenizer_name(self) -> str:
        return self.tok.name_or_path.replace("/", "__")

    # ---- rehearsal (canvas warm-start) ----
    @torch.no_grad()
    def _rehearse_canvas(self, x):
        """ITERATIVE warm-start: R decode-free passes, each pre-filling a slice of the
        most-confident still-masked gen slots, so pass r+1 conditions on pass r's fills."""
        if self.rehearse_R <= 0:
            return x
        n_gen = int((x == MASK_ID).sum().item())
        per_pass = max(1, int(self.rehearse_frac * n_gen / self.rehearse_R))
        for _ in range(self.rehearse_R):
            cur = (x == MASK_ID)
            if cur.sum() == 0:
                break
            logits = self.model(x).logits
            conf, pred = logits.softmax(-1).max(-1)
            conf_m = torch.where(cur, conf, torch.full_like(conf, -1.0))
            k = min(per_pass, int(cur.sum().item()))
            idx = conf_m.view(-1).topk(k).indices
            flat = x.view(-1).clone(); pflat = pred.view(-1)
            flat[idx] = pflat[idx]
            x = flat.view_as(x)
        return x

    # ---- official block decoding (base) ----
    @torch.no_grad()
    def _generate_one(self, context: str) -> str:
        enc = self.tok(context, return_tensors="pt")
        pid = enc["input_ids"].to(self.device)
        plen = pid.shape[1]
        x = torch.full((1, plen + self.gen_length), MASK_ID, dtype=torch.long,
                       device=self.device)
        x[:, :plen] = pid
        x = self._rehearse_canvas(x)  # REHEARSAL warm-start (no-op if R=0)

        n_blocks = max(1, self.gen_length // self.block_length)
        steps_per_block = max(1, self.steps // n_blocks)
        for b in range(n_blocks):
            b0 = plen + b * self.block_length
            b1 = plen + (b + 1) * self.block_length
            sched = _sched(int((x[:, b0:b1] == MASK_ID).sum().item()), steps_per_block)
            for s in range(steps_per_block):
                cur = (x == MASK_ID)
                if not cur.any():
                    break
                logits = self.model(x).logits
                x0 = _add_gumbel_noise(logits, self.temperature).argmax(-1)
                p = logits.softmax(-1)
                x0_conf = torch.gather(p, -1, x0.unsqueeze(-1)).squeeze(-1).float()
                in_block = torch.zeros_like(cur); in_block[:, b0:b1] = True
                sel = cur & in_block
                conf = torch.where(sel, x0_conf, torch.full_like(x0_conf, -1.0))
                k = sched[s] if s < len(sched) else 0
                k = min(k, int(sel.sum().item()))
                if k <= 0:
                    continue
                idx = conf.view(-1).topk(k).indices
                flat = x.view(-1).clone(); x0f = x0.view(-1)
                flat[idx] = x0f[idx]
                x = flat.view_as(x)
        gen = x[0, plen:].tolist()
        return self.tok.decode(gen, skip_special_tokens=True)

    def generate_until(self, requests: List[Instance], disable_tqdm: bool = False):
        res = []
        for req in tqdm(requests, disable=disable_tqdm, desc=f"llada R={self.rehearse_R}"):
            context, gen_args = req.arguments
            text = self._generate_one(context)
            for s in gen_args.get("until", []):
                if s:
                    text = text.split(s)[0]
            res.append(text)
        return res

    def loglikelihood(self, requests, disable_tqdm: bool = False):
        raise NotImplementedError("llada: generative tasks only")

    def loglikelihood_rolling(self, requests, disable_tqdm: bool = False):
        raise NotImplementedError
