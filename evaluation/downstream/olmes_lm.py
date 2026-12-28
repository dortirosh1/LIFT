"""OLMES (oe_eval) model adapter for native LIFT and plain checkpoints, in the paper's inference modes.

One class, `OlmoOlmesLM`, an `HFLM_Verbose` (OLMES's lm-eval 0.4.3 HFLM) over a native model, so that
every OLMES task -- multiple choice (loglikelihood), generation and BPB -- runs on:

  `own`     LIFT              own states: the state entering position i is the model's OWN output
                              distribution at i-1 (a sequential cascade, batched across requests).
                              Loglikelihood and generation are both serial in the sequence axis, so
                              both use a SHARED-PREFIX CACHE (below).
  `none`    LIFT w/o states   the learned dummy state at every position but 0, one parallel pass.
  `plain`   Transformer       an ordinary OLMo checkpoint.
  `teacher` teacher states    loglikelihood only: the frozen teacher's top-k fed at every position.
  `ppR`     parallel prefill  the prompt in R+1 parallel passes (pass 0 = `none`, each later pass fed
                              the previous pass's own shifted states), the answer self-fed as in `own`.

SHARED-PREFIX CACHE. OLMES's few-shot contexts share a long identical prefix across the requests of a
task, and lm-eval hands us right-padded, length-sorted batches. Each batch's common token prefix is run
ONCE at batch 1 -- sequentially in `own`, in parallel otherwise -- and its logits, KV cache and (for
`own`) end state are kept; only the per-row remainder is run at batch B. The cache is keyed on the exact
token tuple, so it is exact by construction (causal model, identical tokens).

GENERATION is a LOCKSTEP loop, not HF generate: rows keep their ragged prompts (no left padding, so
RoPE positions are the true ones), all rows advance one token per step from the shared prefix, a row
starts sampling the step after its last prompt token, and finished rows are carried as dead weight
until the batch ends. Returns what OLMES's `generate_until_verbose` reads: `sequences` (B, Tc + G) and
`scores` (G x (B, V), bf16).

DUMMY MODE DETAIL. `_apply_dummy_mask` forces tensor index 0 to `init_state` on every call, which is
right for a full pass and wrong for a one-token incremental step. So the incremental steps pass
`input_states=dummy_state` directly (the identical tensor the masked path substitutes); the prefix pass
uses the mask, so its position 0 is init_state, as in training.
"""

from __future__ import annotations

import logging
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

log = logging.getLogger("olmes_lm")

MODES = ("own", "none", "plain", "teacher", "pp0", "pp1", "pp3", "pp5")
PP_MODES = {"pp0": 0, "pp1": 1, "pp3": 3, "pp5": 5}


class OlmoShim:
    """The attributes lm-eval's HFLM reads off a preloaded model, over a native OLMo module.

    HFLM's preloaded-model branch touches `.device`, `.config`, `.eval()` and `.tie_weights()`, then
    calls the model through `_model_call`, which `OlmoOlmesLM` overrides. `.config` is a real HF
    `PretrainedConfig` because `configure_pad_token` and the `model_type` lookup expect HF names; only
    `vocab_size` / `pad_token_id` / `model_type` are read from it.
    """

    def __init__(self, model, hf_config):
        self.model = model
        self.config = hf_config

    @property
    def device(self):
        return next(self.model.parameters()).device

    def eval(self):
        self.model.eval()
        return self

    def tie_weights(self):
        return None

    def to(self, *args, **kwargs):
        self.model.to(*args, **kwargs)
        return self

    def __call__(self, *args, **kwargs):
        return self.model(*args, **kwargs)


def hf_config_for(model):
    """The OLMo 2 HF config fields HFLM reads, for a dolma2-vocabulary native model."""
    from transformers import Olmo2Config

    c = model.config
    return Olmo2Config(
        vocab_size=c.embedding_size or c.vocab_size,
        hidden_size=c.d_model,
        num_hidden_layers=c.n_layers,
        num_attention_heads=c.n_heads,
        max_position_embeddings=c.max_sequence_length,
        pad_token_id=c.pad_token_id,
        eos_token_id=c.eos_token_id,
        tie_word_embeddings=bool(c.weight_tying),
    )


def _common_prefix_len(rows: torch.Tensor) -> int:
    """Length of the token prefix shared by every row of a (B, T) tensor (0 if rows differ at 0)."""
    if rows.shape[0] == 1:
        return int(rows.shape[1])
    diff = (rows != rows[0:1]).any(dim=0)  # (T,)
    nz = torch.nonzero(diff, as_tuple=False)
    return int(nz[0].item()) if nz.numel() else int(rows.shape[1])


def _common_prefix_len_lists(prompts: Sequence[Sequence[int]]) -> int:
    n = min(len(p) for p in prompts)
    first = prompts[0]
    for i in range(n):
        t = first[i]
        for p in prompts[1:]:
            if p[i] != t:
                return i
    return n


class PrefixCache:
    """One cached prefix: its tokens, logits (1, L, V), KV cache and end state (ar only)."""

    def __init__(self):
        self.tokens: Optional[torch.Tensor] = None  # (L,)
        self.logits: Optional[torch.Tensor] = None  # (1, L, V)
        self.kv: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None
        self.state: Optional[torch.Tensor] = None  # (1, 1, d)
        self.hits = 0
        self.misses = 0

    @property
    def L(self) -> int:
        return 0 if self.tokens is None else int(self.tokens.shape[0])

    def usable_for(self, tokens: torch.Tensor) -> bool:
        """True when this cache's tokens are a (non-empty) prefix of `tokens` (1-D)."""
        L = self.L
        return L > 0 and tokens.shape[0] >= L and bool(torch.equal(tokens[:L], self.tokens))


def expand_kv(kv, B: int):
    return [(k.expand(B, *k.shape[1:]).contiguous(), v.expand(B, *v.shape[1:]).contiguous()) for k, v in kv]


def build_lm(
    spec: str,
    mode: str,
    *,
    batch_size: int,
    max_length=None,
    device: str = "cuda",
    teacher: Optional[str] = None,
    codebook: Optional[str] = None,
    tokenizer: Optional[str] = None,
):
    """Load `spec` (see evaluation/load.py) as an OLMES LM in `mode`.

    `max_length=None` -> the checkpoint's TRAINED context (4096 for 1B, 2048 for 350M, 1024 for 135M).
    lm-eval left-truncates contexts to it, so a few-shot prompt never runs past the trained RoPE range.
    The weights stay float32 unless the config uses flash attention (then bfloat16)."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    from evaluation.load import load_model, load_teacher

    m = load_model(spec, device, None, teacher=teacher, codebook=codebook)
    if (mode in ("own", "none", "teacher") or mode in PP_MODES) and m.kind != "lift":
        raise SystemExit(f"mode={mode!r} needs a LIFT model; {spec!r} is {m.kind} (use mode=plain)")
    if mode == "plain" and m.kind == "lift":
        raise SystemExit(f"{spec!r} is a LIFT model; its mode without states is 'none', not 'plain'")
    teacher_mgr = load_teacher(m, device) if mode == "teacher" else None
    # The fast (tokenizer.json) tokenizer, named explicitly: AutoTokenizer on a LIFT folder does not know
    # the `lift` model type and falls back to tokenizer_config's GPT2Tokenizer, whose pre-tokenization
    # differs (e.g. "?\n" becomes two tokens).
    from transformers import PreTrainedTokenizerFast

    tok = PreTrainedTokenizerFast.from_pretrained(tokenizer or m.hf_tokenizer)
    if max_length is None:
        max_length = int(m.train_ctx)
        log.info("max_length defaulted to the trained context %d", max_length)
    lm = OlmoOlmesLM(
        OlmoShim(m.model, hf_config_for(m.model)),
        tok,
        mode=mode,
        teacher_mgr=teacher_mgr,
        batch_size=batch_size,
        max_length=max_length,
        backend="causal",
        device=device,
    )
    lm.model_key = spec
    return lm


def _hflm_verbose_base():
    from oe_eval.models.eleuther_huggingface import HFLM_Verbose

    return HFLM_Verbose


class OlmoOlmesLM(_hflm_verbose_base()):
    """See the module docstring."""

    def __init__(self, shim, tokenizer, *, mode: str, teacher_mgr=None, **kwargs):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        self.mode = mode
        self.refine = PP_MODES.get(mode)  # None unless a parallel-prefill mode
        self._ctxlen_of: Dict[Tuple[int, ...], int] = {}
        self.teacher_mgr = teacher_mgr
        self.prefix_cache = PrefixCache()
        self.gen_stats = {"batches": 0, "steps": 0, "rows": 0}
        # HFLM_Verbose sets parallelize=True when it sees >1 GPU, which the preloaded-model branch
        # of HFLM asserts against. Workers pin one GPU via CUDA_VISIBLE_DEVICES; refuse otherwise.
        if torch.cuda.device_count() > 1:
            raise SystemExit("OlmoOlmesLM wants exactly one visible GPU (set CUDA_VISIBLE_DEVICES)")
        super().__init__(pretrained=shim, tokenizer=tokenizer, **kwargs)

    def start_run(self, batch_size: int) -> None:
        """Reset the per-run state (prefix cache, sampling-stream counter) for the next task group.

        The sampling generator is seeded from the batch counter, so carrying the counter across groups
        would change every sampled generation of later groups."""
        self.batch_size_per_gpu = int(batch_size)
        self.prefix_cache = PrefixCache()
        self.gen_stats = {"batches": 0, "steps": 0, "rows": 0}
        self.truncated_continuations = 0

    # ------------------------------------------------------------------ model access
    @property
    def sv(self):
        return self.model.model  # unwrap OlmoShim

    @property
    def _d_model(self) -> int:
        return int(self.sv.config.d_model)

    def _init_state(self, B: int, T: int) -> torch.Tensor:
        return self.sv.init_state.detach().view(1, 1, -1).expand(B, T, -1)

    def _dummy_state(self, B: int, T: int, dtype) -> torch.Tensor:
        ds = getattr(self.sv, "dummy_state", None)
        if ds is None:
            raise SystemExit("mode 'none' needs a model with a learned dummy state")
        return ds.detach().to(dtype).view(1, 1, -1).expand(B, T, -1)

    # ------------------------------------------------------------------ prefix pass (batch 1)
    @torch.no_grad()
    def _run_prefix(self, tokens: torch.Tensor) -> PrefixCache:
        """Run a (L,) prefix at batch 1 and return a fresh cache for it."""
        pc = PrefixCache()
        ids = tokens.view(1, -1)
        t0 = time.perf_counter()
        logits, state, kv = self._prefix_forward(ids)
        pc.state = state
        pc.tokens = tokens.clone()
        pc.logits = logits
        pc.kv = kv
        torch.cuda.synchronize()
        log.info("prefix pass mode=%s L=%d %.2fs", self.mode, pc.L, time.perf_counter() - t0)
        return pc

    # ------------------------------------------------------------------ per-model primitives
    # Everything above and below is model-agnostic (the prefix cache, the loglikelihood batching,
    # the lockstep generation loop). These are the only methods that touch the model.
    def _prefix_forward(self, ids: torch.Tensor):
        """A (1, L) prefix at batch 1 -> (logits (1, L, V), end state or None, KV cache)."""
        if self.mode == "own":
            logits, state, kv = self.sv.forward_autoregressive(ids)
            return logits, state, kv
        if self.mode == "none":
            L = ids.shape[1]
            init = self._init_state(1, L)
            mask = torch.ones(1, L, dtype=torch.bool, device=ids.device)
            out = self.sv(input_ids=ids, input_states=init, vsv_dummy_mask=mask, use_cache=True)
            return out.logits, None, out.attn_key_values
        if self.mode == "plain":
            out = self.model(ids, use_cache=True)
            return out.logits, None, out.attn_key_values
        raise SystemExit("teacher mode has no incremental path (loglikelihood only)")

    def _expand_kv(self, kv, B: int):
        return expand_kv(kv, B)

    def _expand_state(self, state: torch.Tensor, B: int) -> torch.Tensor:
        return state.expand(B, 1, -1).contiguous()

    def _initial_state(self, B: int):
        """The state entering position 0 of a sequence with no cached prefix (`own` only)."""
        return self._init_state(B, 1).contiguous()

    def _ar_full(self, inps: torch.Tensor) -> torch.Tensor:
        """Self-feeding logits for a whole (B, T) batch, no cache."""
        logits, _, _ = self.sv.forward_autoregressive(inps)
        return logits

    def _ar_remainder(self, rest: torch.Tensor, state: torch.Tensor, kv) -> torch.Tensor:
        """Self-feeding logits for the (B, T-S) remainder after a cached prefix (state, kv at batch B)."""
        logits, _, _ = self.sv.forward_autoregressive(rest, initial_state=state, past_key_values=kv)
        return logits

    def _dummy_full(self, inps: torch.Tensor) -> torch.Tensor:
        B, T = inps.shape
        init = self._init_state(B, T)
        mask = torch.ones(B, T, dtype=torch.bool, device=inps.device)
        return self.sv(input_ids=inps, input_states=init, vsv_dummy_mask=mask).logits

    def _plain_full(self, inps: torch.Tensor) -> torch.Tensor:
        return self.model(inps).logits

    def _teacher_full(self, inps: torch.Tensor) -> torch.Tensor:
        # oracle: the frozen teacher's top-k at every position, one parallel forward
        out = self.teacher_mgr.extract_topk_logits(
            inps, self.sv.state_config.vsv_top_k, microbatch_size=inps.shape[0]
        )
        vals, idx = out[0], out[1]
        return self.sv(inps, vsv_logits=vals, vsv_indices=idx).logits

    def _get_prefix(self, tokens: torch.Tensor) -> PrefixCache:
        """The cache for `tokens` (1-D): reused when the cached tokens are a prefix of it, else rebuilt."""
        pc = self.prefix_cache
        if pc.usable_for(tokens):
            pc.hits += 1
            return pc
        pc.misses += 1
        new = self._run_prefix(tokens)
        new.hits, new.misses = pc.hits, pc.misses
        self.prefix_cache = new
        # the old cache's tensors are dropped here; keep the allocator from hoarding them
        del pc
        return new

    # ------------------------------------------------------------------ loglikelihood
    def _model_call(self, inps, attn_mask=None, labels=None):
        assert attn_mask is None and labels is None, "seq2seq path is not used"
        with torch.no_grad():
            if self.mode == "own":
                return self._forward_ar_cached(inps)
            if self.refine is not None:
                return self._pp_loglikelihood_split(inps)
            if self.mode == "none":
                return self._dummy_full(inps)
            if self.mode == "plain":
                return self._plain_full(inps)
            return self._teacher_full(inps)

    def _forward_ar_cached(self, inps: torch.Tensor) -> torch.Tensor:
        """Self-feeding logits for a right-padded (B, T) batch through the shared-prefix cache."""
        B, T = inps.shape
        L = min(_common_prefix_len(inps), T - 1)  # keep >= 1 position on the batched path
        if L <= 0:
            return self._ar_full(inps)
        pc = self._get_prefix(inps[0, :L])
        S = pc.L  # the cached prefix may be shorter than this batch's common prefix; that is fine
        t0 = time.perf_counter()
        rest = self._ar_remainder(inps[:, S:], self._expand_state(pc.state, B), self._expand_kv(pc.kv, B))
        out = torch.cat([pc.logits.expand(B, S, -1), rest], dim=1)
        self._ll_calls = getattr(self, "_ll_calls", 0) + 1
        if self._ll_calls <= 3 or self._ll_calls % 25 == 0:
            torch.cuda.synchronize()
            log.info("ll batch B=%d T=%d L=%d S=%d rest=%d %.2fs", B, T, L, S, T - S, time.perf_counter() - t0)
        return out

    # ------------------------------------------------------------------ generation
    def _model_generate(self, context, max_length, stop, attention_mask=None, **gen_kwargs):
        """Lockstep ragged generation. See the module docstring."""
        B, Tc = context.shape
        max_new = int(max_length) - Tc
        if max_new <= 0:
            raise ValueError(f"max_length {max_length} leaves no room to generate after a {Tc}-token context")
        if attention_mask is None:
            attention_mask = torch.ones_like(context)
        prompts = [context[i][attention_mask[i].bool()].tolist() for i in range(B)]
        if any(len(p) == 0 for p in prompts):
            raise ValueError("empty prompt in generation batch")

        # sampling config, OLMES/lm-eval conventions: temperature 0 or do_sample False => greedy
        gk = dict(gen_kwargs)
        for k in ("output_scores", "return_dict_in_generate", "repeats", "num_return_sequences", "max_gen_toks"):
            gk.pop(k, None)
        temperature = float(gk.pop("temperature", 0.0) or 0.0)
        do_sample = bool(gk.pop("do_sample", False)) and temperature > 0.0
        top_p = float(gk.pop("top_p", 1.0) or 1.0)
        top_k = int(gk.pop("top_k", 0) or 0)
        seed = int(gk.pop("seed", 1234) or 1234)
        if gk:
            log.warning("ignoring generation kwargs %s", sorted(gk))

        t0 = time.perf_counter()
        gen_fn = self._generate_lockstep_pp if self.refine is not None else self._generate_lockstep
        gen_tokens, gen_scores, steps = gen_fn(
            prompts,
            max_new,
            stop or [],
            do_sample=do_sample,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            seed=seed,
        )
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        log.info(
            "gen batch B=%d Tc=%d max_new=%d steps=%d gen_max=%d %.1fs (%.1f ms/step) mem %.1f GiB",
            B,
            Tc,
            max_new,
            steps,
            max(len(g) for g in gen_tokens),
            dt,
            dt / max(steps, 1) * 1000,
            torch.cuda.max_memory_allocated() / 2**30,
        )
        self.gen_stats["batches"] += 1
        self.gen_stats["steps"] += steps
        self.gen_stats["rows"] += B

        pad = self.tokenizer.pad_token_id
        if pad is None:
            pad = self.eot_token_id
        G = max(len(g) for g in gen_tokens)
        seq = torch.full((B, Tc + G), pad, dtype=torch.long, device=context.device)
        seq[:, :Tc] = context
        V = gen_scores[0][0].shape[-1] if gen_scores and gen_scores[0] else self.vocab_size
        scores = torch.zeros((G, B, V), dtype=torch.bfloat16, device=context.device)
        for i, (g, s) in enumerate(zip(gen_tokens, gen_scores)):
            if g:
                seq[i, Tc : Tc + len(g)] = torch.tensor(g, dtype=torch.long, device=context.device)
                scores[: len(g), i] = torch.stack(s, dim=0).to(torch.bfloat16)
        return {"sequences": seq, "scores": tuple(scores[j] for j in range(G))}

    @torch.no_grad()
    def _step(self, tok: torch.Tensor, state: Optional[torch.Tensor], kv):
        """One incremental token for every row. Returns (logits (B, V), new_state, kv)."""
        B = tok.shape[0]
        if self.mode == "own":
            out = self.sv(
                input_ids=tok, input_states=state, past_key_values=kv, use_cache=True, last_logits_only=True
            )
            logits = out.logits[:, -1, :]
            new_state = self.sv.vsv_state_from_logits(logits.unsqueeze(1))
            return logits, new_state, out.attn_key_values
        if self.mode == "none":
            ds = self._dummy_state(B, 1, self.sv.transformer.wte.weight.dtype)
            out = self.sv(
                input_ids=tok, input_states=ds, past_key_values=kv, use_cache=True, last_logits_only=True
            )
            return out.logits[:, -1, :], None, out.attn_key_values
        out = self.model(tok, past_key_values=kv, use_cache=True, last_logits_only=True)
        return out.logits[:, -1, :], None, out.attn_key_values

    def _sample(
        self, logits: torch.Tensor, *, do_sample: bool, temperature: float, top_p: float, top_k: int, gen
    ) -> torch.Tensor:
        if not do_sample:
            return logits.argmax(dim=-1)
        scaled = logits.float() / temperature
        if top_k > 0:
            kth = torch.topk(scaled, top_k, dim=-1).values[:, -1:]
            scaled = scaled.masked_fill(scaled < kth, float("-inf"))
        if top_p < 1.0:
            sorted_scaled, idx = torch.sort(scaled, descending=True, dim=-1)
            probs = torch.softmax(sorted_scaled, dim=-1)
            cum = probs.cumsum(dim=-1)
            remove = cum - probs > top_p  # keep the first token whose cumulative mass crosses top_p
            sorted_scaled = sorted_scaled.masked_fill(remove, float("-inf"))
            scaled = torch.full_like(scaled, float("-inf")).scatter(1, idx, sorted_scaled)
        probs = torch.softmax(scaled, dim=-1)
        return torch.multinomial(probs, 1, generator=gen).squeeze(-1)

    def _hit_stop(self, toks: List[int], stop: Sequence[str]) -> bool:
        if not stop:
            return False
        tail = self.tok_decode(toks[-48:])
        return any(s in tail for s in stop if s)

    @torch.no_grad()
    def _generate_lockstep(self, prompts, max_new, stop, *, do_sample, temperature, top_p, top_k, seed):
        dev = self.device
        B = len(prompts)
        eos = self.eot_token_id
        stop = [s for s in stop if s and s != self.tok_decode(eos, skip_special_tokens=False)] + []
        gen = torch.Generator(device=dev)
        # ONE stream per batch, not one per call: OLMES realises `repeats` (20 samples per problem) as
        # identical requests that lm-eval batches together, so re-seeding every batch with the same
        # constant would make batch b's draws a copy of batch 0's. The batch counter keeps a re-run
        # reproducible without repeating a draw.
        gen.manual_seed(int(seed) * 1_000_003 + int(self.gen_stats["batches"]))

        P = min(_common_prefix_len_lists(prompts), min(len(p) for p in prompts) - 1)
        if P > 0:
            pc = self._get_prefix(torch.tensor(prompts[0][:P], dtype=torch.long, device=dev))
            S = pc.L
            kv = self._expand_kv(pc.kv, B)
            state = self._expand_state(pc.state, B) if pc.state is not None else None
        else:
            S = 0
            kv = None
            state = self._initial_state(B) if self.mode == "own" else None
            if self.mode == "none":
                # position 0 of a dummy-mode pass is init_state (the mask forces it); feed it by hand
                state = None
        rest = [p[S:] for p in prompts]  # >= 1 token each by construction of P
        n_rest = [len(r) for r in rest]
        out_tokens: List[List[int]] = [[] for _ in range(B)]
        out_scores: List[List[torch.Tensor]] = [[] for _ in range(B)]
        done = [False] * B
        last = torch.zeros(B, dtype=torch.long, device=dev)
        horizon = max(n_rest) + max_new
        steps = 0
        for t in range(horizon):
            # the input token of every row at this step: its prompt token, else its last sample
            feed = last.clone()
            for i in range(B):
                if t < n_rest[i]:
                    feed[i] = rest[i][t]
            tok = feed.view(B, 1)
            if S == 0 and t == 0 and self.mode == "none":
                init = self._init_state(B, 1)
                mask = torch.ones(B, 1, dtype=torch.bool, device=dev)
                out = self.sv(
                    input_ids=tok, input_states=init, vsv_dummy_mask=mask, use_cache=True, last_logits_only=True
                )
                logits, state, kv = out.logits[:, -1, :], None, out.attn_key_values
            else:
                logits, state, kv = self._step(tok, state, kv)
            steps += 1
            nxt = self._sample(
                logits, do_sample=do_sample, temperature=temperature, top_p=top_p, top_k=top_k, gen=gen
            )
            active = False
            for i in range(B):
                if done[i] or t < n_rest[i] - 1:
                    # still consuming its prompt (or finished): its logits are not a sample
                    if not done[i]:
                        active = True
                    continue
                tid = int(nxt[i].item())
                out_tokens[i].append(tid)
                out_scores[i].append(logits[i].detach().to(torch.bfloat16))
                last[i] = tid
                if (
                    tid == eos
                    or len(out_tokens[i]) >= max_new
                    or (len(out_tokens[i]) % 4 == 0 and self._hit_stop(out_tokens[i], stop))
                ):
                    done[i] = True
                else:
                    active = True
            if not active:
                break
        return out_tokens, out_scores, steps

    # ================================================================== parallel-prefill modes (ppR)
    def _loglikelihood_tokens_verbose(self, requests, *args, **kwargs):
        """Record, for every request, how many of its model-input tokens are CONTEXT (the prompt).

        `_model_call` only sees the padded batch, so the prompt/answer split is looked up by the exact
        input token tuple. The input is lm-eval's `(ctx + cont)[-(max_length + 1):][:-1]`, whose first
        `len(inp) - len(cont) + 1` tokens are context (a left truncation only removes context)."""
        if self.refine is not None:
            self._ctxlen_of = {}
            clash = 0
            ml = int(self.max_length)
            for _, ctx, cont in requests:
                # run.py's _patch_long_continuations right-truncates a continuation longer than the window
                # BELOW this override (it patches the base class), so mirror it or those inputs never match
                cont = list(cont)[:ml]
                inp = tuple((list(ctx) + list(cont))[-(self.max_length + 1) :][:-1])
                c = len(inp) - len(cont) + 1
                old = self._ctxlen_of.get(inp)
                if old is not None and old != c:
                    clash += 1
                    c = min(old, c)  # the same input split two ways: the conservative (more sequential) one
                self._ctxlen_of[inp] = c
            if clash:
                log.warning("pp: %d requests share an input with a different prompt/answer split", clash)
        return super()._loglikelihood_tokens_verbose(requests, *args, **kwargs)

    def _row_ctxlen(self, row: List[int]) -> Tuple[int, int]:
        """(context length, true length) of one right-padded (zero-padded) input row."""
        n = len(row)
        last = n
        while last > 0 and row[last - 1] == 0:
            last -= 1
        for L in range(max(last, 1), n + 1):
            c = self._ctxlen_of.get(tuple(row[:L]))
            if c is not None:
                return c, L
        raise RuntimeError(f"pp: no recorded prompt/answer split for a row of length {n}")

    def _states_from_logits_shifted(self, logits: torch.Tensor, chunk: int = 4) -> torch.Tensor:
        """(B, T, V) own logits -> (B, T, d) INPUT states: position t gets f(logits[t-1]), 0 gets init."""
        B, T, _ = logits.shape
        st = torch.empty(B, T, self._d_model, dtype=self.sv.transformer.wte.weight.dtype, device=logits.device)
        st[:, 0] = self.sv.init_state.detach().to(st.dtype)
        if T > 1:
            for b in range(0, B, chunk):
                st[b : b + chunk, 1:] = self.sv.vsv_state_from_logits(logits[b : b + chunk, :-1]).to(st.dtype)
        return st

    def _dummy_input_states(self, B: int, T: int, device) -> torch.Tensor:
        st = self._dummy_state(B, T, self.sv.transformer.wte.weight.dtype).clone()
        st[:, 0] = self.sv.init_state.detach().to(st.dtype)
        return st

    @torch.no_grad()
    def _pp_passes(self, ids: torch.Tensor):
        """R+1 parallel passes over a (B, T) batch -> (final logits, final pass's INPUT states, its KV).

        Causal attention + right-shifted states make every pass exact per position: pass r's output at
        t depends on tokens <= t only, so right padding (and the continuation tokens that lm-eval packs
        after the context) never leak into a prompt position."""
        B, T = ids.shape
        R = self.refine
        states = self._dummy_input_states(B, T, ids.device)  # pass 0 = w/o states (== `none` mode)
        out = self.sv(input_ids=ids, input_states=states, use_cache=(R == 0))
        for r in range(R):
            states = self._states_from_logits_shifted(out.logits)
            del out
            out = self.sv(input_ids=ids, input_states=states, use_cache=(r == R - 1))
        return out.logits, states, out.attn_key_values

    @staticmethod
    def _kv_slice(kv, a: int, b: int):
        return [(k[..., a:b, :], v[..., a:b, :]) for k, v in kv]

    def _pp_loglikelihood_split(self, inps: torch.Tensor) -> torch.Tensor:
        """`_pp_loglikelihood` over sub-batches of at most PP_TOKEN_BUDGET tokens (B x T), halving further
        on CUDA OOM. Rows are independent (each row's prompt passes and answer steps see only its own
        tokens), so any split is exact. The retry runs OUTSIDE the except block -- inside it the
        traceback still holds the failed call's tensors and every half OOMs too."""
        B, T = inps.shape
        budget = int(os.environ.get("PP_TOKEN_BUDGET", "65536"))
        rows = max(1, budget // max(T, 1))
        if rows < B:
            return torch.cat([self._pp_loglikelihood_split(inps[i : i + rows]) for i in range(0, B, rows)], dim=0)
        oom = False
        try:
            return self._pp_loglikelihood(inps)
        except torch.OutOfMemoryError:
            if B == 1:
                raise
            oom = True
        if oom:
            torch.cuda.empty_cache()
            self._oom_splits = getattr(self, "_oom_splits", 0) + 1
            if self._oom_splits <= 5 or self._oom_splits % 50 == 0:
                log.warning("pp ll OOM at B=%d T=%d: splitting (%d splits so far)", B, T, self._oom_splits)
        h = B // 2
        return torch.cat([self._pp_loglikelihood_split(inps[:h]), self._pp_loglikelihood_split(inps[h:])], dim=0)

    @torch.no_grad()
    def _pp_loglikelihood(self, inps: torch.Tensor) -> torch.Tensor:
        """Logits for a right-padded (B, T) loglikelihood batch: parallel(+refined) prompt, self-fed answer.

        Row i's positions < c_i are prompt (the final parallel pass is exact there); positions
        c_i .. T_i-1 are answer and run one token per step with the state from the previous position's
        OWN logits. Positions where no row is inside its answer span copy the final pass's KV instead
        of being recomputed (a row past its true length is padding and is never scored)."""
        B, T = inps.shape
        rows = inps.tolist()
        spans = [self._row_ctxlen(r) for r in rows]
        cl = [s[0] for s in spans]
        need = [False] * T  # some row is inside its answer span at position t
        for ci, ti in spans:
            for t in range(ci, ti):
                need[t] = True
        c = torch.tensor(cl, device=inps.device)
        t0 = time.perf_counter()
        logits, states, kv_full = self._pp_passes(inps)
        m = min(cl)
        if not any(need[m:]):
            return logits
        first = need.index(True)
        kv = self._kv_slice(kv_full, 0, first)
        t = first
        n_steps = 0
        while t < T:
            if not need[t]:
                t2 = t
                while t2 < T and not need[t2]:
                    t2 += 1
                seg = self._kv_slice(kv_full, t, t2)
                kv = [
                    (torch.cat([k, sk], dim=-2), torch.cat([v, sv], dim=-2)) for (k, v), (sk, sv) in zip(kv, seg)
                ]
                t = t2
                continue
            own = self.sv.vsv_state_from_logits(logits[:, t - 1 : t]).to(states.dtype)  # (B, 1, d)
            in_prompt = (t < c).view(B, 1, 1)
            st = torch.where(in_prompt, states[:, t : t + 1], own)
            out = self.sv(
                input_ids=inps[:, t : t + 1],
                input_states=st,
                past_key_values=kv,
                use_cache=True,
                last_logits_only=True,
            )
            logits[:, t] = out.logits[:, -1]
            kv = out.attn_key_values
            n_steps += 1
            t += 1
        self._ll_calls = getattr(self, "_ll_calls", 0) + 1
        if self._ll_calls <= 3 or self._ll_calls % 25 == 0:
            torch.cuda.synchronize()
            log.info(
                "pp%d ll batch B=%d T=%d min_ctx=%d steps=%d %.2fs",
                self.refine,
                B,
                T,
                m,
                n_steps,
                time.perf_counter() - t0,
            )
        return logits

    @torch.no_grad()
    def _generate_lockstep_pp(self, prompts, max_new, stop, *, do_sample, temperature, top_p, top_k, seed):
        """Lockstep ragged generation after a parallel(+refined) prompt pass. Same sampling, stop and
        bookkeeping as `_generate_lockstep`; only the prompt is parallel instead of self-fed."""
        dev = self.device
        B = len(prompts)
        eos = self.eot_token_id
        stop = [s for s in stop if s and s != self.tok_decode(eos, skip_special_tokens=False)]
        gen = torch.Generator(device=dev)
        gen.manual_seed(int(seed) * 1_000_003 + int(self.gen_stats["batches"]))
        n = [len(p) for p in prompts]
        P = max(n)
        ids = torch.full((B, P), eos, dtype=torch.long, device=dev)
        for i, p in enumerate(prompts):
            ids[i, : len(p)] = torch.tensor(p, dtype=torch.long, device=dev)
        logits_full, states, kv_full = self._pp_passes(ids)
        m = min(n)  # every row's positions < m are prompt; row(s) with n_i == m sample from position m-1
        kv = self._kv_slice(kv_full, 0, m)
        del kv_full
        n_t = torch.tensor(n, device=dev)
        out_tokens: List[List[int]] = [[] for _ in range(B)]
        out_scores: List[List[torch.Tensor]] = [[] for _ in range(B)]
        done = [False] * B
        last = torch.zeros(B, dtype=torch.long, device=dev)
        logits = logits_full[:, m - 1].clone()  # the distribution over position m's token, every row
        # rows whose prompt ends at m sample their first token from it now
        steps = 0
        t = m
        while True:
            # consume the logits at position t-1: rows whose prompt ended at or before t sample
            nxt = self._sample(
                logits, do_sample=do_sample, temperature=temperature, top_p=top_p, top_k=top_k, gen=gen
            )
            active = False
            for i in range(B):
                if done[i]:
                    continue
                if t < n[i]:
                    active = True  # still inside its prompt
                    continue
                tid = int(nxt[i].item())
                out_tokens[i].append(tid)
                out_scores[i].append(logits[i].detach().to(torch.bfloat16))
                last[i] = tid
                if (
                    tid == eos
                    or len(out_tokens[i]) >= max_new
                    or (len(out_tokens[i]) % 4 == 0 and self._hit_stop(out_tokens[i], stop))
                ):
                    done[i] = True
                else:
                    active = True
            if not active:
                break
            # feed position t: its prompt token + refined-prompt state, else the last sample + own state
            in_prompt = n_t > t
            feed = last.clone()
            if bool(in_prompt.any()):
                tp = min(t, P - 1)
                feed = torch.where(in_prompt, ids[:, tp], feed)
                pst = states[:, tp : tp + 1]
            else:
                pst = None
            own = self.sv.vsv_state_from_logits(logits.unsqueeze(1)).to(states.dtype)
            st = own if pst is None else torch.where(in_prompt.view(B, 1, 1), pst, own)
            out = self.sv(
                input_ids=feed.view(B, 1),
                input_states=st,
                past_key_values=kv,
                use_cache=True,
                last_logits_only=True,
            )
            logits = out.logits[:, -1, :]
            kv = out.attn_key_values
            steps += 1
            t += 1
        return out_tokens, out_scores, steps
