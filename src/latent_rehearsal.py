"""Latent Rehearsal Planner (LRP) — trainable module over a FROZEN DiffusionGemma.

Design doc: docs/dlm/LATENT_REHEARSAL_DESIGN.md
Memory: latent-rehearsal-direction

Idea: before / interleaved with the normal token-decode denoising loop, run R
decode-free "rehearsal" forwards that recycle the decoder hidden state through a
small recurrent planner. The planner produces a conditioning signal injected via
the model's existing `self_conditioning_logits` channel, warm-starting the decode
loop so it converges in FEWER expensive token-decode steps.

ONLY this module is trained; the backbone stays frozen (method philosophy:
never perturb the base MoE router). Output projection is zero-initialised so that
at init the augmented model == the frozen base (a "zero-bridge", like MetaState).

This file is backbone-agnostic about exact tensor wiring until G0 confirms the
forward/self_conditioning plumbing; the planner math here is stable regardless.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class LatentRehearsalPlanner(nn.Module):
    """Small recurrent planner: reads pooled decoder hidden, maintains M plan slots,
    writes a conditioning signal back into the self_conditioning_logits channel.

    Args:
        hidden_size: decoder hidden dim (d).
        vocab_size:  size of the self_conditioning_logits channel.
        n_slots:     M plan slots (try 4/8/16).
        slot_dim:    per-slot dim (defaults to hidden_size).
        n_heads:     attention heads for the read cross-attention.
    """

    def __init__(self, hidden_size: int, vocab_size: int, n_slots: int = 8,
                 slot_dim: int | None = None, n_heads: int = 8):
        super().__init__()
        d = slot_dim or hidden_size
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size
        self.n_slots = n_slots
        self.slot_dim = d

        # learnable initial plan slots [M, d]
        self.slot_init = nn.Parameter(torch.zeros(n_slots, d))
        nn.init.normal_(self.slot_init, std=0.02)

        # READ: cross-attention, query=slots, key/value=decoder hidden
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(hidden_size, d, bias=False)
        self.v_proj = nn.Linear(hidden_size, d, bias=False)
        self.n_heads = n_heads
        self.read_norm = nn.LayerNorm(d)

        # UPDATE: GRU cell over slots (start simple; ablate vs MLP/residual later)
        self.gru = nn.GRUCell(d, d)

        # WRITE: slots -> a HIDDEN-space conditioning delta (dim = hidden_size).
        # We do NOT project to the 262k vocab inside the planner (that linear alone
        # was ~739M params and blew up memory). Instead the planner outputs a small
        # hidden-space vector; the caller projects it to the self_conditioning vocab
        # channel by REUSING the frozen lm_head (write_to_vocab below). Zero-init the
        # last layer so the planner is a no-op at training start (zero-bridge).
        self.write_mlp = nn.Sequential(
            nn.Linear(d, d), nn.GELU(), nn.Linear(d, hidden_size)
        )
        nn.init.zeros_(self.write_mlp[-1].weight)
        nn.init.zeros_(self.write_mlp[-1].bias)

        # HALT head: from the plan state, predict P(stop after this rehearsal step).
        # Enables ADAPTIVE depth — easy items halt early (≈ no intervention → few
        # breaks), hard items keep rehearsing. Bias init negative so early training
        # prefers to keep going (don't halt at step 0 before the planner is useful).
        self.halt_head = nn.Linear(d, 1)
        nn.init.zeros_(self.halt_head.weight)
        nn.init.constant_(self.halt_head.bias, -2.0)   # sigmoid(-2)≈0.12 stop prob

        self._state: torch.Tensor | None = None

    def reset(self, batch_size: int, device, dtype):
        """Initialise plan state for a new generation: [B, M, d]."""
        s = self.slot_init.unsqueeze(0).expand(batch_size, -1, -1).to(device=device, dtype=dtype)
        self._state = s.contiguous()
        return self._state

    def _read(self, hidden: torch.Tensor) -> torch.Tensor:
        """Cross-attend slots(query) to decoder hidden(key/value).
        hidden: [B, L, hidden_size] -> context per slot [B, M, d]."""
        B, M, d = self._state.shape
        q = self.q_proj(self._state)               # [B, M, d]
        k = self.k_proj(hidden)                    # [B, L, d]
        v = self.v_proj(hidden)                    # [B, L, d]
        h = self.n_heads
        dh = d // h
        def split(x):
            b, n, _ = x.shape
            return x.view(b, n, h, dh).transpose(1, 2)  # [B, h, n, dh]
        qh, kh, vh = split(q), split(k), split(v)
        ctx = F.scaled_dot_product_attention(qh, kh, vh)   # [B, h, M, dh]
        ctx = ctx.transpose(1, 2).reshape(B, M, d)
        return self.read_norm(ctx)

    def step(self, hidden: torch.Tensor, return_halt: bool = False):
        """One rehearsal update. hidden: [B, L, hidden_size].
        Returns a HIDDEN-space conditioning delta [B, 1, hidden_size] (broadcasts
        over positions). If return_halt, also returns P(stop) [B] from the halt head
        (for adaptive-depth rehearsal). Caller projects delta to the vocab
        self_conditioning channel via write_to_vocab() using the frozen lm_head."""
        assert self._state is not None, "call reset() first"
        B, M, d = self._state.shape
        ctx = self._read(hidden)                          # [B, M, d]
        # GRU update per slot (flatten slots into batch)
        s_flat = self._state.reshape(B * M, d)
        c_flat = ctx.reshape(B * M, d)
        s_new = self.gru(c_flat, s_flat).reshape(B, M, d)
        self._state = s_new
        # WRITE: pool slots -> hidden-space delta, broadcast over positions
        plan_vec = s_new.mean(dim=1)                      # [B, d]
        delta_h = self.write_mlp(plan_vec)                # [B, hidden_size]
        delta = delta_h.unsqueeze(1)                      # [B, 1, hidden]
        if return_halt:
            p_stop = torch.sigmoid(self.halt_head(plan_vec)).squeeze(-1)  # [B]
            return delta, p_stop
        return delta

    @staticmethod
    def write_to_vocab(delta_h, lm_head):
        """Project the planner's hidden-space delta to the vocab self_conditioning
        channel by reusing the FROZEN lm_head. delta_h: [B,1,hidden] -> [B,1,vocab].
        This keeps the huge vocab projection OUT of the trainable planner."""
        return lm_head(delta_h)

    @property
    def state(self):
        return self._state


def pool_hidden(hidden: torch.Tensor, mode: str = "full") -> torch.Tensor:
    """Optional cheap pooling of decoder hidden before the planner read.
    'full' keeps positions (best fidelity), 'mean' collapses to 1 token (cheapest)."""
    if mode == "mean":
        return hidden.mean(dim=1, keepdim=True)
    return hidden
