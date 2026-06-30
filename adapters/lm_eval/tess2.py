"""lm-eval adapter for TESS-2 (Mistral-7B simplex diffusion) with latent REHEARSAL.

Registered as "tess2". TESS-2 HAS a self-conditioning channel (config.self_condition=
'logits_mean'): the sampling loop keeps previous_pred (prev-step logits) which forward()
mixes into the input embedding. So our rehearsal transfers directly (recycle logits into
previous_pred for R decode-free passes, then warm-start) — the controlled contrast to LLaDA
(no self-cond → hard canvas commit → negative). Mirrors diffgemma.py / llada.py; the
generation logic is the verified scripts/tess2_gen.py.

model_args example:
  pretrained=/work/models/tess2-v0.1,rehearse_R=4,steps=100,gen_length=200,dtype=float32
"""
from __future__ import annotations
import sys
from typing import List, Type, TypeVar

import torch
import torch.nn.functional as F
from tqdm import tqdm

# transformers 5.12 compat for diffusers 0.32.2 (removed FLAX/TF weight-name consts)
import transformers.utils as _tu
for _n in ["FLAX_WEIGHTS_NAME", "TF_WEIGHTS_NAME", "TF2_WEIGHTS_NAME"]:
    if not hasattr(_tu, _n):
        setattr(_tu, _n, "model.placeholder")

sys.path.insert(0, "/work/external/tess-2")

from lm_eval.api.instance import Instance
from lm_eval.api.model import LM
from lm_eval.api.registry import register_model
from lm_eval import utils

T = TypeVar("T", bound="TESS2")


# ---- helpers copied from sdlm (avoid metrics/mauve import chain) ----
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
            keep[..., 1:] = keep[..., :-1].clone(); keep[..., 0] = 1
            keep = keep.scatter(dim=2, index=si, src=keep)
            filt = logits.masked_fill(keep == 0, -float("Inf"))
            return torch.distributions.categorical.Categorical(logits=filt).sample()
        return torch.distributions.categorical.Categorical(logits=logits).sample()
    return torch.argmax(logits, dim=-1)


def logits_projection(logits, sampling_type, top_p, simplex_value, temperature):
    tid = sample_logits(sampling_type, logits, top_p, temperature)
    return convert_to_simplex(tid, simplex_value, vocab_size=logits.shape[2])


def self_condition_preds(sc, logits, proj=None):
    if sc in ["logits", "logits_addition", "logits_mean", "logits_max", "logits_multiply"]:
        return logits.detach()
    if sc in ["logits_with_projection", "logits_with_projection_addition"]:
        return proj(logits.detach())
    raise NotImplementedError(sc)


def _scale(x, s):
    return x / s


@register_model("tess2")
class TESS2(LM):
    def __init__(self, pretrained: str, rehearse_R: int = 0, steps: int = 100,
                 gen_length: int = 200, simplex_value: float = 5.0, top_p: float = 0.99,
                 temperature: float = 1.0, sampling_type: str = "top_p",
                 dtype: str = "float32", batch_size: int = 1, **kwargs):
        super().__init__()
        self.R = int(rehearse_R)
        self.steps = int(steps)
        self.gen_length = int(gen_length)
        self.simplex_value = float(simplex_value)
        self.top_p = float(top_p)
        self.temperature = float(temperature)
        self.sampling_type = sampling_type
        self._batch_size = int(batch_size)

        from sdlm.models.mistral.modeling_mistral import MistralForDiffusionLM
        from sdlm.models.mistral.configuration_mistral import MistralDiffusionConfig
        from sdlm.schedulers.scheduling_simplex_ddpm import TokenWiseSimplexDDPMScheduler
        from transformers import AutoTokenizer

        td = torch.float32 if "32" in dtype else torch.bfloat16
        cfg = MistralDiffusionConfig.from_pretrained(pretrained)
        self.tok = AutoTokenizer.from_pretrained(pretrained)
        if self.tok.pad_token_id is None:
            self.tok.pad_token_id = cfg.pad_token_id
        ngpu = torch.cuda.device_count()
        if td == torch.float32 and ngpu > 1:
            nl = cfg.num_hidden_layers
            dm = {k: 0 for k in ("model.embed_tokens", "model.norm", "model.rotary_emb",
                                 "lm_head", "timestep_embed")}
            for i in range(nl):
                dm[f"model.layers.{i}"] = i * ngpu // nl
            self.model = MistralForDiffusionLM.from_pretrained(
                pretrained, config=cfg, dtype=td, device_map=dm).eval()
        else:
            self.model = MistralForDiffusionLM.from_pretrained(
                pretrained, config=cfg, dtype=td).to("cuda:0").eval()
        self.scheduler = TokenWiseSimplexDDPMScheduler(
            num_train_timesteps=self.steps, beta_schedule="squaredcos_improved_ddpm",
            simplex_value=self.simplex_value, clip_sample=False,
            device=torch.device("cuda:0"))
        self._device = torch.device("cuda:0")
        self._dt = td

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
        # TESS-2 is Tulu-style; use its tokenizer chat template if present, else plain.
        try:
            return self.tok.apply_chat_template(list(chat_history), tokenize=False,
                                                add_generation_prompt=add_generation_prompt)
        except Exception:
            txt = "".join(m["content"] for m in chat_history)
            return txt + "\nAnswer:"

    @property
    def tokenizer_name(self) -> str:
        return self.tok.name_or_path.replace("/", "__")

    @torch.no_grad()
    def _generate_one(self, context: str) -> str:
        m, dev, dt = self.model, self._device, self._dt
        pid = self.tok(context, return_tensors="pt").input_ids.to(dev)
        plen = pid.shape[1]
        seq_len = plen + self.gen_length
        input_ids = torch.full((1, seq_len), self.tok.pad_token_id, dtype=torch.long, device=dev)
        input_ids[:, :plen] = pid
        span_mask = torch.zeros((1, seq_len), dtype=torch.bool, device=dev)
        span_mask[:, plen:] = True

        vocab = m.config.vocab_size
        shape = (1, seq_len, vocab)
        proj = lambda x: logits_projection(x, self.sampling_type, self.top_p,
                                           self.simplex_value, self.temperature)
        simplex = self.simplex_value * torch.randn(shape, device=dev, dtype=dt)
        prev = torch.zeros(shape, device=dev, dtype=dt) if m.config.self_condition else None
        ts = self.scheduler.timesteps

        # REHEARSAL warm-start (self-conditioning channel)
        if self.R > 0 and m.config.self_condition is not None:
            t0s = _scale(torch.tensor([ts[0]], device=dev).expand(1, seq_len), len(self.scheduler))
            for _ in range(self.R):
                out = m(input_ids=input_ids, span_mask=span_mask, simplex=simplex,
                        timesteps=t0s, previous_pred=prev, reduce_loss="none")
                prev = self_condition_preds(m.config.self_condition, out.logits, proj)

        for t in ts:
            te = torch.tensor([t], device=dev).expand(1, seq_len)
            out = m(input_ids=input_ids, span_mask=span_mask, simplex=simplex,
                    timesteps=_scale(te, len(self.scheduler)),
                    previous_pred=prev if m.config.self_condition else None, reduce_loss="none")
            logits = out.logits
            if m.config.self_condition is not None:
                prev = self_condition_preds(m.config.self_condition, logits, proj)
            noise = self.simplex_value * torch.randn(shape, device=dev, dtype=dt)
            simplex = self.scheduler.step(proj(logits), te, te - 1, noise).prev_sample

        tokens = out.logits.argmax(-1)[0]
        return self.tok.decode(tokens[plen:].tolist(), skip_special_tokens=True)

    def generate_until(self, requests: List[Instance], disable_tqdm: bool = False):
        res = []
        for req in tqdm(requests, disable=disable_tqdm, desc=f"tess2 R={self.R}"):
            context, gen_args = req.arguments
            text = self._generate_one(context)
            for s in gen_args.get("until", []):
                if s:
                    text = text.split(s)[0]
            res.append(text)
        return res

    def loglikelihood(self, requests, disable_tqdm: bool = False):
        raise NotImplementedError("tess2: generative tasks only")

    def loglikelihood_rolling(self, requests, disable_tqdm: bool = False):
        raise NotImplementedError
