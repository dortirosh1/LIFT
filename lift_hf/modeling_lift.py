# Copyright 2026 The LIFT authors. Licensed under the Apache License, Version 2.0.
"""LIFT (Latent Information Feedback Transformer) for Hugging Face transformers.

A LIFT model is an OLMo 2 decoder that receives, at every position t, a *state*: the model's own
next-token distribution from position t-1, cut to its top k tokens and softened with temperature T,
embedded as the probability-weighted sum of input embedding rows. A SwiGLU fusion layer adds the
state to the token embedding before the first decoder layer:

    s_t   = sum_i softmax(topk(logits_{t-1}) / T)_i * E[i]      (s_0 = init_state, a learned vector)
    x_t   = e_t + W_down( silu(g) * u ),   [g, u] = W_gu [ RMSNorm(e_t) ; RMSNorm(W_s s_t) ]

Everything after the fusion is the unchanged OLMo 2 stack (`Olmo2Model`, `lm_head`), so this class
subclasses `Olmo2ForCausalLM` and only replaces the input path.

Modes (`lift_mode=` on forward / generate; default `config.lift_mode`):

* ``"self"``   - LIFT inference: the model feeds itself its own states, one position at a time with a
                 KV cache. This is the mode every LIFT number in the paper is measured in.
* ``"none"``   - "LIFT w/o states": one parallel pass with the learned ``dummy_state`` at every
                 position (``init_state`` at position 0).
* ``"refine"`` - ``lift_passes`` parallel passes: pass 1 as ``"none"``, each later pass fed the
                 shifted states of the previous pass's logits. Earlier passes run without gradient,
                 so this is a cheap, parallel way to fine-tune with the state channel active.
* ``lift_states=`` (B, L, d) - feed given states (e.g. a teacher's, built with
                 ``lift_states_from_logits(teacher_logits)``) in one parallel pass.
"""

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.models.olmo2.modeling_olmo2 import Olmo2ForCausalLM

from .configuration_lift import LiftConfig

# Rows of the (n, vocab) dense probability matrix built per chunk when embedding many states at once.
_EMBED_CHUNK = 2048


def _rms_norm(x: torch.Tensor, eps: float) -> torch.Tensor:
    """RMSNorm without a learned scale, computed in float32 (as in the OLMo training code)."""
    x32 = x.float()
    return (x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)


class LiftStateFusion(nn.Module):
    """x = e + W_down(silu(g) * u), with [g, u] = W_gu [RMSNorm(e) ; RMSNorm(W_s s)]."""

    def __init__(self, config: LiftConfig):
        super().__init__()
        d = config.hidden_size
        self.eps = config.rms_norm_eps
        self.sv_proj = nn.Linear(d, d, bias=False)
        self.gate_up_proj = nn.Linear(2 * d, 4 * d, bias=False)
        self.down_proj = nn.Linear(2 * d, d, bias=False)

    def forward(self, embeddings: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        state = state.to(embeddings.dtype)
        x = torch.cat([_rms_norm(embeddings, self.eps), _rms_norm(self.sv_proj(state), self.eps)], dim=-1)
        gate, up = self.gate_up_proj(x).chunk(2, dim=-1)
        return embeddings + self.down_proj(F.silu(gate) * up)


@dataclass
class LiftCausalLMOutput(CausalLMOutputWithPast):
    """`CausalLMOutputWithPast` plus `lift_state`: the state to feed the NEXT token, (B, 1, d)."""

    lift_state: Optional[torch.FloatTensor] = None


class LiftForCausalLM(Olmo2ForCausalLM):
    config_class = LiftConfig

    def __init__(self, config: LiftConfig):
        super().__init__(config)
        d = config.hidden_size
        self.init_state = nn.Parameter(torch.zeros(d))
        self.dummy_state = nn.Parameter(torch.zeros(d))
        self.state_fusion = LiftStateFusion(config)
        self.post_init()

    # ------------------------------------------------------------------ the state transform
    def lift_state_from_logits(self, logits: torch.Tensor) -> torch.Tensor:
        """(..., V) logits -> (..., d) states: top-k, temperature softmax, weighted sum of embedding rows."""
        weight = self.get_input_embeddings().weight
        k, temp = self.config.lift_top_k, self.config.lift_temperature
        vals, idx = torch.topk(logits, k, dim=-1)
        probs = torch.softmax(vals.float() / temp, dim=-1).to(weight.dtype)
        lead = probs.shape[:-1]
        probs, idx = probs.reshape(-1, k), idx.reshape(-1, k)
        out = []
        for i in range(0, probs.shape[0], _EMBED_CHUNK):  # scatter into a dense row, one matmul
            p, j = probs[i : i + _EMBED_CHUNK], idx[i : i + _EMBED_CHUNK]
            dense = torch.zeros(p.shape[0], weight.shape[0], device=weight.device, dtype=weight.dtype)
            dense.scatter_(1, j, p)
            out.append(dense @ weight)
        return torch.cat(out).view(*lead, weight.shape[1])

    def lift_states_from_logits(self, logits: torch.Tensor) -> torch.Tensor:
        """Input states for a whole sequence from (B, L, V) logits: position t gets the state of t-1,
        position 0 gets `init_state`. Use with a teacher's logits for teacher-fed (oracle) runs."""
        states = self.lift_state_from_logits(logits)
        init = self.init_state.to(states.dtype).view(1, 1, -1).expand(states.shape[0], 1, -1)
        return torch.cat([init, states[:, :-1]], dim=1)

    # ------------------------------------------------------------------------------ forward
    def _decode(self, inputs_embeds, attention_mask, position_ids, past_key_values, use_cache, logits_to_keep):
        out = self.model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
        )
        hidden = out.last_hidden_state
        if logits_to_keep:
            hidden = hidden[:, -logits_to_keep:]
        return self.lm_head(hidden), out.past_key_values

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values=None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        logits_to_keep: int = 0,
        lift_state: Optional[torch.Tensor] = None,
        lift_states: Optional[torch.Tensor] = None,
        lift_mode: Optional[str] = None,
        lift_passes: int = 2,
        **kwargs,
    ) -> LiftCausalLMOutput:
        if input_ids is None:
            raise ValueError(
                "LIFT needs input_ids (the state is built from token logits); inputs_embeds is not supported"
            )
        if inputs_embeds is not None:
            raise ValueError("pass input_ids, not inputs_embeds")
        mode = lift_mode or self.config.lift_mode
        bsz, seq_len = input_ids.shape
        past_len = past_key_values.get_seq_length() if past_key_values is not None else 0
        if position_ids is None:
            if attention_mask is not None:  # left padding: real tokens count from 0
                position_ids = (attention_mask.long().cumsum(-1) - 1).clamp(min=0)[:, -seq_len:]
            else:
                position_ids = torch.arange(past_len, past_len + seq_len, device=input_ids.device).expand(bsz, -1)
        embeds = self.get_input_embeddings()(input_ids)
        init = self.init_state.to(embeds.dtype).view(1, 1, -1).expand(bsz, 1, -1)
        if lift_state is None:
            if past_len > 0 and mode == "self" and lift_states is None:
                raise ValueError(
                    "continuing from a KV cache in 'self' mode needs lift_state from the previous call"
                )
            lift_state = init
        lift_state = lift_state.view(bsz, 1, -1).to(embeds.dtype)

        if lift_states is not None or mode in ("none", "refine"):
            if lift_states is None:  # the dummy at every position, init_state where a sequence starts
                dummy = self.dummy_state.to(embeds.dtype).view(1, 1, -1).expand(bsz, seq_len, -1)
                states = torch.where((position_ids == 0).unsqueeze(-1), init.expand(-1, seq_len, -1), dummy)
                if past_len > 0 and mode == "refine":  # continuing a cache: the first token's true state
                    states = torch.cat([lift_state, states[:, 1:]], dim=1)
            else:
                states = lift_states.to(embeds.dtype)
            passes = lift_passes if (mode == "refine" and lift_states is None) else 1
            for p in range(passes - 1):  # no-gradient refinement passes, no cache
                with torch.no_grad():
                    lg, _ = self._decode(
                        self.state_fusion(embeds, states), attention_mask, position_ids, None, False, 0
                    )
                    new = self.lift_state_from_logits(lg)
                    first = init if past_len == 0 else lift_state
                    states = torch.cat([first, new[:, :-1]], dim=1)
                    states = torch.where((position_ids == 0).unsqueeze(-1), init.expand(-1, seq_len, -1), states)
            logits, cache = self._decode(
                self.state_fusion(embeds, states), attention_mask, position_ids, past_key_values, use_cache, 0
            )
            next_state = self.lift_state_from_logits(logits[:, -1:].detach())
        elif mode == "self":
            cache = past_key_values if past_key_values is not None else DynamicCache()
            state, chunks = lift_state, []
            for t in range(seq_len):
                mask_t = attention_mask[:, : past_len + t + 1] if attention_mask is not None else None
                lg, cache = self._decode(
                    self.state_fusion(embeds[:, t : t + 1], state),
                    mask_t,
                    position_ids[:, t : t + 1],
                    cache,
                    True,
                    0,
                )
                chunks.append(lg)
                state = self.lift_state_from_logits(lg)
                if attention_mask is not None:  # after a left pad, the next real token starts a sequence
                    is_pad = attention_mask[:, past_len + t] == 0
                    state = torch.where(is_pad.view(-1, 1, 1), init, state)
            logits, next_state = torch.cat(chunks, dim=1), state
            if not use_cache:
                cache = None
        else:
            raise ValueError(f"unknown lift_mode {mode!r}; use 'self', 'none' or 'refine'")

        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits[:, :-1].float().reshape(-1, logits.shape[-1]), labels[:, 1:].reshape(-1), ignore_index=-100
            )
        if logits_to_keep:
            logits = logits[:, -logits_to_keep:]
        return LiftCausalLMOutput(loss=loss, logits=logits, past_key_values=cache, lift_state=next_state)

    # ---------------------------------------------------------------------------- generate
    def prepare_inputs_for_generation(self, input_ids, past_key_values=None, attention_mask=None, **kwargs):
        lift_state = kwargs.pop("lift_state", None)
        lift_mode = kwargs.pop("lift_mode", None)
        inputs = super().prepare_inputs_for_generation(
            input_ids, past_key_values=past_key_values, attention_mask=attention_mask, **kwargs
        )
        inputs["lift_state"] = lift_state
        inputs["lift_mode"] = lift_mode
        inputs.pop("inputs_embeds", None)
        return inputs

    def _update_model_kwargs_for_generation(self, outputs, model_kwargs, *args, **kwargs):
        model_kwargs = super()._update_model_kwargs_for_generation(outputs, model_kwargs, *args, **kwargs)
        model_kwargs["lift_state"] = outputs.lift_state
        return model_kwargs

    def generate(self, *args, **kwargs):
        gen_cfg = kwargs.get("generation_config") or self.generation_config
        if max(kwargs.get("num_beams", 1) or 1, getattr(gen_cfg, "num_beams", 1) or 1) > 1:
            raise ValueError(
                "LIFT generation supports greedy decoding and sampling; beam search does not carry the state"
            )
        return super().generate(*args, **kwargs)


__all__ = ["LiftForCausalLM", "LiftStateFusion", "LiftCausalLMOutput"]
