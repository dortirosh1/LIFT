"""
State-augmented OLMo model for dual-task learning.

This module extends the base OLMo model to support state vector prediction
alongside standard language modeling. The model learns to predict internal
state vectors from a pretrained teacher model.
"""

from __future__ import annotations

import logging

import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Dict, Optional, List, Tuple, Sequence, NamedTuple

from .model import (
    OLMo,
    OLMoGenerateOutput,
    RMSLayerNorm,
    should_checkpoint_block,
    get_causal_attention_bias,
)
from .beam_search import BeamSearch, Constraint, FinalSequenceScorer, Sampler
from .config import ModelConfig
from .torch_util import ensure_finite_, get_cumulative_document_lengths
from .vsv import (
    VSVEmbedder,
    parse_pass_probs,
    probs_from_topk_logits,
    topk_logits,
)

log = logging.getLogger(__name__)


# The values `vsv_selffeed_schedule` accepts. "prefix" is the default. See the field for what
# each does.
SELFFEED_SCHEDULES = ("prefix", "full_then_remask")


def _validate_self_teacher(state_config) -> None:
    """Reject ``vsv_self_teacher`` unless the teacher is provably inert. See the field's comment.

    Each condition names the one path by which a real teacher's distribution would otherwise
    reach the objective; with all of them met, the zero placeholder the collator emits in the
    teacher's slot is masked out of the input and absent from the loss.
    """

    schedule = getattr(state_config, "vsv_selffeed_schedule", "prefix")
    if schedule != "full_then_remask":
        raise ValueError(
            f"vsv_self_teacher requires vsv_selffeed_schedule='full_then_remask', got {schedule!r}: "
            "under 'prefix' the teacher is fed on the suffix"
        )
    probs = parse_pass_probs(state_config.vsv_dummy_pass_probs)
    if probs[0] > 0:
        raise ValueError(
            f"vsv_self_teacher requires every microbatch to draw >= 2 passes, but "
            f"vsv_dummy_pass_probs={state_config.vsv_dummy_pass_probs!r} gives a single pass "
            f"probability {probs[0]:g}; a single-pass microbatch falls back to the prefix "
            "schedule and feeds the teacher's slot on the suffix"
        )
    if state_config.vsv_kd_lambda > 0:
        raise ValueError(
            f"vsv_self_teacher requires vsv_kd_lambda=0 (got {state_config.vsv_kd_lambda!r}): "
            "that term scores the student against the teacher's distribution"
        )


__all__ = [
    "StateVectorConfig",
    "StateFusionLayer",
    "SwiGLUStateFusion",
    "StateVectorOLMoOutput",
    "StateVectorOLMo",
]


@dataclass
class StateVectorConfig:
    """Configuration for state vector training."""

    # Teacher model settings (HuggingFace)
    teacher_model_name: str = "allenai/OLMo-2-0425-1B-early-training"
    teacher_revision: str = "stage1-step36000-tokens76B"
    compile_teacher: bool = True  # Whether to use torch.compile on teacher model

    # Regular logits knowledge distillation baseline.
    # When True, this is NOT a state-vector run: the model instantiates no state modules
    # (no fusion, no state-prediction head, no init_state) and trains as a plain OLMo LM
    # against the teacher's output logits via Hinton KD. state_source is ignored in this mode.
    distill_logits: bool = False
    kd_temperature: float = 2.0  # softmax temperature T for the soft KL term
    kd_alpha: float = 0.5  # weight on hard-label CE; (1 - kd_alpha) weights the T^2-scaled KL

    # LIFT state input (flag prefix `vsv_`).
    # When state_source == "teacher_probs", the per-step auxiliary input is the TEACHER'S OUTPUT
    # DISTRIBUTION (top-k of the vocab softmax), and there is NO state loss and NO state-prediction
    # head: at inference the model feeds its own output distribution forward (the LM head doubles
    # as the state generator).
    #   - vsv_kd_lambda > 0 adds a Hinton-KD term over the top-k support (kd_temperature).
    state_source: str = "teacher_probs"  # "teacher_probs", the only state source
    vsv_embedding_mode: str = "wte"  # "wte": the soft token is a weighted sum of rows of the input embedding
    vsv_temperature: float = 1.0  # applied to teacher logits before softmax; same temp on own logits at inference
    vsv_top_k: int = 256  # top-k truncation of the distribution (renormalized); <= 0 means full dense vocab

    vsv_kd_lambda: float = 0.0  # optional KD loss weight composed WITH the state input path (default off)
    # The KD objective. "aggtail" (kd_loss_topk_aggtail) is the only form: a proper KL on the
    # partition {each top-k token} u {tail}: full-vocab softmaxes, tail mass aggregated into one
    # bucket. Needs the teacher's full-vocab logsumexp, which the launcher asks the collator for.
    vsv_kd_form: str = "aggtail"
    # The KD support, INDEPENDENT of vsv_top_k (which is the state *input* support). <= 0 means
    # "same as vsv_top_k", matching vsv_top_k's own <= 0 convention. The collator selects once at
    # max(vsv_top_k, vsv_kd_top_k) and the input path slices the front off, so widening the KD
    # support costs one topk, not two teacher forwards.
    vsv_kd_top_k: int = -1

    # --- CONTROL: THE DISTILLATION TERM WITHOUT THE STATE INPUT CHANNEL ------------------------
    # `state_source='teacher_probs'` bundles two independent things: an INPUT channel (the
    # teacher's distribution, embedded and fused into the residual stream) and, optionally, an
    # OUTPUT-side distillation term (`vsv_kd_lambda` over the same top-k support). This flag keeps
    # the distillation term and removes the input channel, which separates the two.
    #
    # It is deliberately NOT `distill_logits`. That mode is a different objective in three ways at
    # once (full-vocabulary support instead of the teacher's renormalized top-k; CE down-weighted
    # to `kd_alpha`; the whole loss scaled by ~0.5). With this flag the loss is identical to the
    # state-input model's -- same `kd_loss_topk_aggtail`, same support, same temperature, same
    # `CE + lambda*KD` algebra -- and the ONLY difference is whether the student is fed the
    # teacher's distribution.
    #
    # WHAT THE MODEL BECOMES. Exactly what `distill_logits` builds: no fusion layer, no state
    # head, no `init_state`, no `dummy_state`, no `VSVEmbedder` -- a plain OLMo transformer,
    # architecturally identical to the vanilla control. The collator is UNCHANGED (it still
    # selects the teacher's top-k and its full-vocab logsumexp), because that is what the KD term
    # consumes.
    #
    # WHAT IT FORBIDS, and each of these is a hard error rather than a silent no-op:
    #   - `vsv_dummy_enable` -- prefill augmentation withholds the state at some positions; with no
    #     state to withhold it is not a weaker version of itself, it is undefined.
    #   - `vsv_kd_lambda <= 0` -- that is not a control, it is the vanilla baseline, and it should
    #     be run as one rather than through the state-input collator.
    vsv_input_disable: bool = False

    # --- PREFILL DUMMY AUGMENTATION -------------------------------------------------------
    # The problem: at inference the state input at position i is the model's OWN distribution over
    # token i, so prefill cannot be run in parallel -- it degenerates to serial autoregression.
    # The fix trained here (prefix state dropout): with probability `vsv_dummy_prob`, replace the
    # state input over a sampled PREFIX with a learnable `dummy_state`, so at serving the prompt is
    # prefilled in one (or a few) parallel passes and autoregression starts only at decode.
    #
    # Position 0 is NEVER masked: `init_state` is the honest input there (no previous token
    # exists), which is also exactly what serving does.
    vsv_dummy_enable: bool = False  # master switch; mounts `dummy_state` and accepts a dummy mask
    vsv_dummy_prob: float = 0.0  # p: per-sequence probability that a dummy prefix is applied
    vsv_dummy_kmax_frac: float = 1.0  # prefix length k ~ U[0, kmax_frac * T]
    # kmax_frac < 1.0 trains no robustness for prefills longer than that fraction of the context:
    # such prefix lengths are never seen in training. Keep at 1.0 unless full-context prefill
    # does not matter.
    vsv_dummy_strategy: str = "prefix"  # "prefix" (only strategy implemented)
    vsv_dummy_mode: str = "vector"  # "vector" (use dummy_state), the only mode
    # Multi-pass ("Jacobi") refinement. Pass 1 runs with dummies; pass j>1 rebuilds the masked
    # positions from the model's OWN top-k logits from pass j-1, via the SAME logits->state
    # transform used at inference.
    # Comma-separated probabilities over n_passes = 1, 2, 3, ...; drawn PER MICROBATCH so the
    # extra forwards are bounded (a per-sequence draw would force every microbatch to the max).
    vsv_dummy_pass_probs: str = "1.0"
    # Only the final pass carries the loss (refinement runs under no_grad -- cheap). False is the
    # only supported value.
    vsv_dummy_loss_all_passes: bool = False
    # WHERE THE SELF-FEEDING HAPPENS, which is a different question from how many passes there are.
    #
    #   "prefix"           -- the default. ONE mask is drawn per microbatch
    #                         and reused by every pass: pass 1 puts the dummy on that prefix,
    #                         passes j>1 rebuild the SAME prefix from the model's own top-k, and
    #                         the suffix carries the TEACHER's distribution throughout. So the
    #                         loss-carrying input is self-fed EARLY and teacher-fed LATE.
    #   "full_then_remask" -- pass 1 masks the ENTIRE sequence (every position but 0, with
    #                         probability 1, ignoring vsv_dummy_prob/kmax); passes 2..R-1 rebuild
    #                         the whole sequence from the previous pass's own top-k; the FINAL
    #                         pass draws a fresh prefix mask M2 from the ordinary knobs and feeds
    #                         the dummy at M2, the SELF-FED state everywhere else.
    #
    # Why both exist. Serving order is: early positions have nothing (the prefill has not
    # produced a distribution for them yet), later positions carry the model's OWN state. The
    # "prefix" schedule trains the reverse of that, and its loss-carrying input always contains
    # teacher signal on the suffix. The remask schedule gives a loss-time input that contains no
    # teacher distribution anywhere, ordered dummy-then-self-fed the way serving is. The KD
    # TARGET is still the teacher's distribution under both: this changes the INPUT only.
    #
    # Trade-off: the remask schedule does not train the teacher-fed input regime at loss time, so
    # the teacher-fed (oracle) metric (eval/.../teacher/Perplexity) degrades.
    # `vsv_dummy_pass_probs` buys the teacher-fed regime back: any microbatch that draws
    # n_passes = 1 falls back to "prefix" -- with a single pass there is no previous pass, so there
    # is no self-fed state to build a final input from -- so a value like "0.5,0.5" trains both
    # regimes.
    #
    # The remask schedule requires n_passes >= 2 to have any effect.
    vsv_selffeed_schedule: str = "prefix"  # "prefix" | "full_then_remask"

    # --- The self-teacher ablation: no teacher model at all -------------------------------------
    # Under `vsv_selffeed_schedule=full_then_remask` with every microbatch drawing >= 2 passes and
    # no output-side KD term, the teacher's distribution reaches neither the input (the bootstrap
    # masks every position but 0, which is init_state) nor the loss. The teacher forward is then
    # pure waste and this flag removes it: the collator emits a zero placeholder in the teacher's
    # slot without ever instantiating TeacherModelManager, and the eval-time `teacher` mode is replaced by
    # `selfteacher` (bootstrap from the dummy, feed the model's own top-k everywhere: the
    # training regime at every unmasked position, in two parallel passes).
    #
    # Rejected at construction unless every condition that makes the teacher inert holds, because
    # a placeholder that DID reach the objective would train against a distribution of zeros under
    # a run name that says "self-teacher". The conditions are the ones
    # tests/test_self_teacher_ablation.py proves sufficient.
    vsv_self_teacher: bool = False

    # --- Teacher top-k throughput options. All default to the exact, slower path. ---------------
    # Opt-in because they are not bit-identical to the default: bf16 selection can change which
    # tokens land in the top-k on exact ties, so switching one inside a running comparison puts a
    # small numerical discontinuity in it.
    #
    # Consumed by TeacherModelManager.extract_topk_logits via the collator.
    vsv_topk_select_bf16: bool = False  # select top-k in bf16, upcast only the surviving slice
    # "all" | "first_chunk" | "off" for train/VSVTopkCoverage; "first_chunk" is an alias of "all"
    vsv_coverage_mode: str = "all"
    teacher_clone_logits: bool = True  # False drops the full-vocab defensive .clone()
    teacher_topk_microbatch_size: int = 2  # sequences per teacher forward in the top-k path

    # CACHED TEACHER SIGNAL: make the live teacher's top-k look exactly like a PRECOMPUTED cache
    # would -- log-ratios snapped to a codebook -- so the training cost of each storage format can
    # be measured. Applied in the collator and at eval before any consumer (see
    # olmo.vsv.apply_cached_teacher_signal). Default OFF; the off path is bit-exact.
    vsv_quant_levels: int = 0  # 0 = off; 16 = "int4", 256 = "8-bit" (levels of the codebook file)
    vsv_quant_codebook: str = ""  # .npy of ascending dequantised log-ratios, level 0 = 0; required if levels > 0

    # Compute the soft token as `scatter into a dense (N, V) row, then one matmul` instead of
    # gathering k embedding rows into a (B, T, k, d_model) intermediate. Mathematically the same
    # weighted sum -- see VSVEmbedder.forward -- but it replaces a large (..., k, d_model)
    # transient with a persistent dense (N, V) matrix, is FLAT IN k, and is faster at k=256.
    #
    # DEFAULT OFF, and NOT safe to flip in the middle of a run: the different reduction order
    # moves eval CE by a small but measurable amount. It also raises peak memory, so re-check the
    # microbatch size before adopting it.
    vsv_embed_scatter_matmul: bool = False

    # Fusion mechanism
    swiglu_fusion: bool = False
    # If False (default): use the existing concat-linear StateFusionLayer.
    # If True:  use SwiGLUStateFusion (separate RMSNorms on e and M(sv),
    #           2d -> 4d gate+up packed, 2d post-activation, 2d -> d down
    #           projection, residual on e).


class StateFusionLayer(nn.Module):
    """
    Fuses embeddings with state vectors via concatenation and linear projection.

    Takes embedding vector (d_model) and projected state vector (d_model),
    concatenates them (2*d_model), and projects back to d_model.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        # Projection from concatenated space back to d_model
        self.fusion_proj = nn.Linear(2 * config.d_model, config.d_model, bias=False, device=config.init_device)

    def forward(self, embeddings: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        """
        Args:
            embeddings: Token embeddings (batch, seq, d_model)
            state: State vectors (batch, seq, d_model)

        Returns:
            Fused representation (batch, seq, d_model)
        """
        # Concatenate along feature dimension
        concat = torch.cat([embeddings, state], dim=-1)  # (batch, seq, 2*d_model)
        # Project back to d_model
        return self.fusion_proj(concat)  # (batch, seq, d_model)


class SwiGLUStateFusion(nn.Module):
    """
    Expressive fusion of embeddings and state vectors via SwiGLU + residual.

    Math:
        e_norm  = RMSNorm(e)                       # d
        sv_norm = RMSNorm(M @ sv)                  # d
        x       = concat([e_norm, sv_norm], -1)    # 2d
        gate,up = split(W_gu @ x, 2)               # each 2d
        h       = silu(gate) * up                  # 2d
        out     = e + W_down @ h                   # d, residual on e

    Intermediate dim (post-activation) is 2d, matching the input concat width.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        d = config.d_model
        intermediate = 2 * d  # post-activation
        hidden_size = 2 * intermediate  # = 4d, gate + up packed pre-activation

        # SV projection (d -> d), no bias.
        self.sv_proj = nn.Linear(d, d, bias=False, device=config.init_device)

        # Pre-fusion norms — separate norms on e and M(sv), no learnable affine.
        self.e_norm = RMSLayerNorm(config, size=d, elementwise_affine=False)
        self.sv_norm = RMSLayerNorm(config, size=d, elementwise_affine=False)

        # SwiGLU projections (gate + up packed, OLMo block FFN layout).
        self.gate_up_proj = nn.Linear(2 * d, hidden_size, bias=False, device=config.init_device)
        self.down_proj = nn.Linear(intermediate, d, bias=False, device=config.init_device)

    def forward(self, embeddings: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        e_normed = self.e_norm(embeddings)
        sv_normed = self.sv_norm(self.sv_proj(state))
        x = torch.cat([e_normed, sv_normed], dim=-1)  # (B, T, 2d)
        gate, up = self.gate_up_proj(x).chunk(2, dim=-1)  # each (B, T, 2d)
        h = F.silu(gate) * up  # (B, T, 2d)
        return embeddings + self.down_proj(h)  # (B, T, d), residual on e


class StateVectorOLMoOutput(NamedTuple):
    """Output of StateVectorOLMo.forward."""

    logits: torch.FloatTensor
    """
    A tensor of shape `(batch_size, seq_len, vocab_size)` representing the log probabilities
    for the next token *before* normalization via (log) softmax.
    """

    attn_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]]
    """
    Attention keys and values from each block.
    """

    hidden_states: Optional[Tuple[torch.Tensor, ...]]
    """
    Hidden states from each block.
    """


class StateVectorOLMo(OLMo):
    """
    OLMo model extended with a per-position state input (the LIFT student).

    Modifications:
    1. Embeds the teacher's (or its own) top-k output distribution as a soft token
    2. Fuses that state with the token embedding before block 0 (concat-linear or SwiGLU fusion)
    3. Supports prefix state dropout (a learnable dummy state) and multi-pass self-feeding
    4. Returns LM logits; at inference its own output distribution becomes the next state
    """

    def __init__(self, config: ModelConfig, state_config: StateVectorConfig, init_params: bool = True):
        super().__init__(config, init_params=False)  # Delay init to add our params first
        self.state_config = state_config

        if state_config.state_source != "teacher_probs" and not state_config.distill_logits:
            raise ValueError(f"state_source must be 'teacher_probs', got {state_config.state_source!r}")
        # distill_logits is the plain-LM KD baseline; every other run is a state-input (LIFT) model.
        self.is_vsv = not state_config.distill_logits
        if self.is_vsv:
            if state_config.vsv_kd_form != "aggtail":
                raise ValueError(f"vsv_kd_form must be 'aggtail', got {state_config.vsv_kd_form!r}")
            if state_config.vsv_embedding_mode != "wte":
                raise ValueError(f"vsv_embedding_mode must be 'wte', got {state_config.vsv_embedding_mode!r}")
            if getattr(state_config, "vsv_input_disable", False):
                # See the field's comment. Every one of these is an error rather than a silent
                # no-op: this mode is a single-variable control of a state-input + KD model, and
                # a config that quietly dropped one of its terms would no longer be that control.
                if state_config.vsv_dummy_enable:
                    raise ValueError(
                        "vsv_input_disable=True has no VSV input to withhold; vsv_dummy_enable must be False"
                    )
                if state_config.vsv_kd_lambda <= 0:
                    raise ValueError(
                        "vsv_input_disable=True with vsv_kd_lambda <= 0 is the vanilla baseline "
                        "with a teacher forward attached; run it as a plain arm instead"
                    )

        self.distill_logits = state_config.distill_logits
        # `vsv_input_disable` reaches the SAME "no state modules" branch as distill_logits, on
        # purpose: the two modes differ only in which distillation loss the
        # TRAINER applies, and the artefact both leave behind is a plain transformer that is
        # architecturally identical to the vanilla control.
        self.vsv_input_disable = self.is_vsv and getattr(state_config, "vsv_input_disable", False)
        if state_config.distill_logits or self.vsv_input_disable:
            # Regular logits-KD baseline: genuinely plain OLMo — no state modules at all.
            self.state_fusion = None
            self.init_state = None
            self.dummy_state = None
            self.vsv_embedder = None
        else:
            # State fusion layer — dispatch by config
            if state_config.swiglu_fusion:
                self.state_fusion = SwiGLUStateFusion(config)
            else:
                self.state_fusion = StateFusionLayer(config)

            # No prediction head (the LM head doubles as the state generator); the
            # distribution -> d_model embedder builds the state input.
            self.vsv_embedder = VSVEmbedder(
                config,
                state_config.vsv_embedding_mode,
                scatter_matmul=getattr(state_config, "vsv_embed_scatter_matmul", False),
            )

            # Learnable initial state vector (for first token position)
            self.init_state = nn.Parameter(torch.empty(config.d_model, device=config.init_device))

            # Learnable dummy state, substituted at masked positions so prefill can run in
            # parallel. Separate from init_state on purpose: the two are semantically the same
            # ("no state information here") but the dummy role covers ~25% of tokens against
            # position 0's ~0.1%, so sharing one parameter would let the dummy gradient swamp
            # the sequence-start role. See _init_state_heads for why it is initialised as a
            # COPY of init_state rather than from scratch.
            if state_config.vsv_dummy_enable:
                if state_config.vsv_dummy_strategy != "prefix":
                    raise ValueError(
                        f"vsv_dummy_strategy={state_config.vsv_dummy_strategy!r} not implemented; want 'prefix'"
                    )
                if state_config.vsv_dummy_mode != "vector":
                    raise ValueError(f"vsv_dummy_mode must be 'vector', got {state_config.vsv_dummy_mode!r}")
                schedule = getattr(state_config, "vsv_selffeed_schedule", "prefix")
                if schedule not in SELFFEED_SCHEDULES:
                    raise ValueError(
                        f"vsv_selffeed_schedule must be one of {sorted(SELFFEED_SCHEDULES)}, got {schedule!r}"
                    )
                if state_config.vsv_dummy_loss_all_passes:
                    raise ValueError(
                        "vsv_dummy_loss_all_passes=True is not supported: only the final pass is scored"
                    )
                if getattr(state_config, "vsv_self_teacher", False):
                    _validate_self_teacher(state_config)
                self.dummy_state = nn.Parameter(torch.empty(config.d_model, device=config.init_device))
            else:
                if getattr(state_config, "vsv_self_teacher", False):
                    raise ValueError(
                        "vsv_self_teacher requires vsv_dummy_enable=True: without the augmentation "
                        "there is no bootstrap pass, and the placeholder in the teacher's slot "
                        "would be fed to the model as if it were a distribution"
                    )
                self.dummy_state = None

        # Initialize all parameters if needed
        if init_params and config.init_device != "meta":
            self.reset_parameters()

    def reset_parameters(self):
        """Reset all parameters including the state modules."""
        # First reset base OLMo parameters
        super().reset_parameters()

        # Then initialize state vector heads
        self._init_state_heads()

    def _init_state_heads(self):
        """Initialize the state fusion layer and learnable states using OLMo's init_normal style."""
        if self.state_config.distill_logits or getattr(self, "vsv_input_disable", False):
            return  # KD-only modes have no state modules to initialize

        std = self.config.init_std
        cutoff_factor = self.config.init_cutoff_factor

        def _init(t: torch.Tensor) -> None:
            if cutoff_factor is not None:
                cv = cutoff_factor * std
                nn.init.trunc_normal_(t, mean=0.0, std=std, a=-cv, b=cv)
            else:
                nn.init.normal_(t, mean=0.0, std=std)

        # State fusion — branch on which fusion class is mounted
        if isinstance(self.state_fusion, SwiGLUStateFusion):
            _init(self.state_fusion.sv_proj.weight)
            _init(self.state_fusion.gate_up_proj.weight)
            _init(self.state_fusion.down_proj.weight)
        else:  # StateFusionLayer
            _init(self.state_fusion.fusion_proj.weight)

        # Learnable initial state
        _init(self.init_state)

        # The dummy state starts as a COPY of init_state rather than a fresh draw. init_state is
        # already the model's "no state information available" vector -- in-distribution in norm and
        # direction -- whereas a fresh draw (or a zero vector) is a direction the fusion layer has
        # never seen. Elementwise, so it is correct on a rank-local FSDP shard as well.
        if self.dummy_state is not None:
            with torch.no_grad():
                self.dummy_state.copy_(self.init_state)

    def get_initial_state(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """
        Create initial state tensor for a batch.

        Returns tensor of shape (batch_size, 1, d_model) with init_state at position 0.
        """
        # Expand init_state to (batch_size, 1, d_model)
        init = self.init_state.unsqueeze(0).unsqueeze(0).expand(batch_size, 1, -1)
        return init.to(device)

    def _prepare_input_states_from_targets(self, target_states: torch.Tensor) -> torch.Tensor:
        """
        Shift target-aligned states right by one to get input-aligned states.

        input_states[i] = target_states[i-1] (state from the previous position)
        input_states[0] = self.init_state (learnable)

        Done inside the model so ``init_state`` is read within the FSDP forward.

        Args:
            target_states: (batch, seq, d_model) target-aligned states

        Returns:
            input_states: (batch, seq, d_model)
        """
        batch_size, seq_len, d_model = target_states.shape
        device = target_states.device
        dtype = target_states.dtype

        # Create input states tensor
        input_states = torch.zeros(batch_size, seq_len, d_model, device=device, dtype=dtype)

        # Position 0: learnable init_state
        input_states[:, 0, :] = self.init_state.unsqueeze(0).expand(batch_size, -1).to(dtype=dtype)

        # Positions 1 to N-1: shifted target states (i.e., target_states[0..N-2])
        if seq_len > 1:
            input_states[:, 1:, :] = target_states[:, :-1, :]

        return input_states

    def _vsv_embed(self, probs: torch.Tensor, indices: Optional[torch.Tensor]) -> torch.Tensor:
        """Embed the distribution as a weighted sum of rows of the input embedding matrix."""
        return self.vsv_embedder(probs, indices, matrix=self.transformer.wte.weight)

    def _slice_to_input_support(self, vsv_logits, vsv_indices):
        """Take the first ``vsv_top_k`` columns of a (possibly wider) teacher selection.

        The collator selects ONCE at ``max(vsv_top_k, vsv_kd_top_k)`` so the KD term can distil
        over a wider support than the state input consumes. ``torch.topk`` returns descending, so the
        input support is simply the front of that selection.

        When the two k's are equal this is a NO-OP and both tensors pass through unchanged.
        """
        k = self.state_config.vsv_top_k
        if k <= 0 or vsv_indices is None or vsv_logits.shape[-1] <= k:
            return vsv_logits, vsv_indices
        # .contiguous() IS REQUIRED. A front slice of a WIDER selection is non-contiguous, and
        # `reshape` does not fix it: VSVEmbedder's scatter form does
        #     dense.scatter_(1, indices.reshape(n, k), probs.reshape(n, k))
        # and because the leading dims are mergeable that reshape returns a VIEW which KEEPS the
        # wide stride. A strided index tensor reaching the CUDA scatter kernel over a `dense` with
        # more than INT32_MAX elements fails the kernel's index-bounds assertion
        # (ScatterGatherKernel.cu: `idx_dim >= 0 && idx_dim < index_size`).
        #
        # The copy is small next to the batch, and the early return above skips it, so models
        # with a single support neither copy nor change.
        return vsv_logits[..., :k].contiguous(), vsv_indices[..., :k].contiguous()

    def vsv_input_temperature(self) -> float:
        """The temperature the state INPUT distribution is built at.

        ONE function for training, eval and self-feeding inference -- the same reason
        `vsv_state_from_logits` is one function.
        """
        return self.state_config.vsv_temperature

    def vsv_state_from_logits(self, logits: torch.Tensor) -> torch.Tensor:
        """The ONE shared logits -> state transform (top-k -> temperature softmax -> embed).

        Used with teacher logits at training/eval time and with the model's OWN logits at
        inference (self-feeding) — sharing this function is what guarantees train/inference
        consistency by construction. (B, T, V) -> (B, T, d_model).
        """
        vals, idx = topk_logits(logits, self.state_config.vsv_top_k)
        temp = self.vsv_input_temperature()
        probs = probs_from_topk_logits(vals, temp)
        soft = self._vsv_embed(probs, idx)
        return soft

    def _apply_dummy_mask(
        self,
        input_states: torch.Tensor,
        dummy_mask: torch.Tensor,
        refine_logits: Optional[torch.Tensor] = None,
        refine_indices: Optional[torch.Tensor] = None,
        refine_base: bool = False,
    ) -> torch.Tensor:
        """Substitute the dummy (or a refined self-fed state) at masked INPUT positions.

        ``dummy_mask`` is (B, T) bool, True where the state input is withheld. Position 0 is
        forced False regardless of what the caller passed: ``init_state`` is the honest input
        there, and that is also what serving does.

        With ``refine_logits`` (multi-pass prefill, pass j >= 2) the masked positions take the
        model's OWN distribution from the previous pass instead of the dummy. Those logits are
        TARGET-aligned -- position i is the distribution over token i+1 -- exactly like
        ``vsv_logits``, so the same right-shift applies.

        ``refine_base`` INVERTS which side of the mask the teacher is on, and it is the whole of
        ``vsv_selffeed_schedule='full_then_remask'``'s final pass. Normally the base is
        ``input_states`` (the teacher) and the refined state is the substitute; with
        ``refine_base`` the refined state is the BASE and the DUMMY is the substitute, so the
        result is ``where(mask, dummy, self_fed)`` and the teacher's distribution does not appear
        at all. ``input_states`` is still consumed -- for its position-0 ``init_state`` and its
        dtype/shape contract -- but no teacher value survives past position 0, which is
        ``init_state`` on both sides by construction.

        Kept inside ``forward`` rather than done by the caller so the ``wte`` read in
        ``_vsv_embed`` happens inside the FSDP forward, where the parameter is gathered.
        """
        dummy_mask = dummy_mask.to(torch.bool)
        if dummy_mask.shape != input_states.shape[:2]:
            raise ValueError(f"dummy mask {tuple(dummy_mask.shape)} != {tuple(input_states.shape[:2])}")
        dummy_mask = dummy_mask.clone()
        dummy_mask[:, 0] = False

        def _dummy() -> torch.Tensor:
            if self.dummy_state is None:
                raise ValueError("vsv_dummy_mask passed but vsv_dummy_enable is False")
            return self.dummy_state.to(input_states.dtype).view(1, 1, -1).expand_as(input_states)

        self_fed: Optional[torch.Tensor] = None
        if refine_logits is not None:
            probs = probs_from_topk_logits(refine_logits, self.vsv_input_temperature())
            soft = self._vsv_embed(probs, refine_indices)
            self_fed = self._prepare_input_states_from_targets(soft)

        if refine_base:
            if self_fed is None:
                raise ValueError("refine_base=True needs refine_logits: there is no self-fed state to base on")
            base, replacement = self_fed, _dummy()
        else:
            base = input_states
            replacement = self_fed if self_fed is not None else _dummy()

        return torch.where(dummy_mask.unsqueeze(-1), replacement.to(base.dtype), base.to(input_states.dtype))

    def _fuse(self, x: torch.Tensor, input_states: torch.Tensor) -> torch.Tensor:
        """Apply the state fusion."""
        return self.state_fusion(x, input_states)

    def forward(
        self,
        input_ids: torch.LongTensor,
        input_embeddings: Optional[torch.FloatTensor] = None,
        input_states: Optional[torch.FloatTensor] = None,  # State vectors (batch, seq, d_model)
        target_states: Optional[
            torch.FloatTensor
        ] = None,  # Target states for training (if provided, input_states will be computed internally)
        vsv_logits: Optional[torch.FloatTensor] = None,  # teacher top-k logit values (B, T, k), target-aligned
        vsv_indices: Optional[torch.LongTensor] = None,  # their vocab indices (B, T, k); None = dense (B, T, V)
        vsv_dummy_mask: Optional[torch.Tensor] = None,  # (B, T) bool: withhold the state here
        vsv_refine_logits: Optional[torch.Tensor] = None,  # own top-k logits from the previous pass
        vsv_refine_indices: Optional[torch.LongTensor] = None,  # their vocab indices
        # Put the self-fed (refined) state on the UNMASKED side and the dummy on the masked one,
        # i.e. `where(mask, dummy, self_fed)` with the teacher nowhere. This is the final pass of
        # `vsv_selffeed_schedule='full_then_remask'`; see _apply_dummy_mask.
        vsv_refine_base: bool = False,
        attention_mask: Optional[torch.Tensor] = None,
        attention_bias: Optional[torch.Tensor] = None,
        past_key_values: Optional[Sequence[Tuple[torch.Tensor, torch.Tensor]]] = None,
        use_cache: bool = False,
        last_logits_only: bool = False,
        output_hidden_states: Optional[bool] = None,
        doc_lens: Optional[torch.Tensor] = None,
        max_doc_lens: Optional[Sequence[int]] = None,
    ) -> StateVectorOLMoOutput:
        """
        Forward pass with the state input fused before block 0.

        Args:
            input_states: Input-aligned state vectors, shape (batch_size, seq_len, d_model).
                         Position i carries the state from position i-1; position 0 gets the
                         learnable init_state.
            target_states: Target-aligned state vectors. If provided, input_states is computed
                          internally by shifting them right, so that init_state is accessed
                          within the FSDP forward.
            vsv_logits / vsv_indices: Teacher top-k logits and their vocab indices, target-aligned;
                          embedded into input_states inside the forward.

        Returns:
            StateVectorOLMoOutput with logits
        """
        # State path: teacher (or own) top-k logits -> temperature softmax -> embed -> shift right (+init).
        # vsv_logits is TARGET-ALIGNED (position i = the distribution over token i+1); the shift to
        # input alignment is _prepare_input_states_from_targets.
        if vsv_logits is not None:
            if not self.is_vsv:
                raise ValueError("vsv_logits passed to a distill_logits (plain LM) model")
            if input_states is not None or target_states is not None:
                raise ValueError("pass either vsv_logits or input_states/target_states, not both")
            # `vsv_input_disable`: `vsv_logits` is still ACCEPTED here, and still reaches the
            # trainer's KD term untouched -- only the INPUT path is skipped. The teacher's top-k
            # selection, its temperature and its support are identical to the state-input model's,
            # and the single difference is whether the student is fed the distribution as well as
            # distilled against it. `input_states`
            # stays None, so the fusion call site below never fires (it is guarded on exactly
            # that) and no state module is touched -- there are none.
            if not self.vsv_input_disable:
                vsv_logits, vsv_indices = self._slice_to_input_support(vsv_logits, vsv_indices)
                probs = probs_from_topk_logits(vsv_logits, self.vsv_input_temperature())
                teacher_soft = self._vsv_embed(probs, vsv_indices)
                input_states = self._prepare_input_states_from_targets(teacher_soft)

        # If target_states provided, compute input_states internally (FSDP compatible)
        if target_states is not None and input_states is None:
            input_states = self._prepare_input_states_from_targets(target_states)

        # Prefill dummy augmentation.
        if vsv_dummy_mask is not None:
            if input_states is None:
                raise ValueError("vsv_dummy_mask requires an input-state path, none was built")
            input_states = self._apply_dummy_mask(
                input_states,
                vsv_dummy_mask,
                vsv_refine_logits,
                vsv_refine_indices,
                refine_base=vsv_refine_base,
            )
        output_hidden_states = output_hidden_states if output_hidden_states is not None else False

        if past_key_values:
            assert len(past_key_values) == self.config.n_layers

        batch_size, seq_len = input_ids.size() if input_embeddings is None else input_embeddings.size()[:2]
        if past_key_values is None:
            past_length = 0
        else:
            past_length = past_key_values[0][0].size(-2)

        max_doc_len: Optional[int] = None
        cu_doc_lens: Optional[torch.Tensor] = None
        if doc_lens is not None and max_doc_lens is not None:
            max_doc_len = max(max_doc_lens)
            cu_doc_lens = get_cumulative_document_lengths(doc_lens)

        # Get embeddings of input.
        # shape: (batch_size, seq_len, d_model)
        x = self.transformer.wte(input_ids) if input_embeddings is None else input_embeddings

        # Apply embedding layer norm.
        if self.config.embedding_layer_norm:
            x = self.transformer.emb_norm(x)

        if not (self.config.alibi or self.config.rope):
            # Get positional embeddings.
            # shape: (1, seq_len)
            pos = torch.arange(past_length, past_length + seq_len, dtype=torch.long, device=x.device).unsqueeze(0)
            # shape: (1, seq_len, d_model)
            pos_emb = self.transformer.wpe(pos)
            x = pos_emb + x

        # Apply dropout.
        # shape: (batch_size, seq_len, d_model)
        x = self.transformer.emb_drop(x)

        # Transform the attention mask into what the blocks expect.
        if attention_mask is not None:
            # shape: (batch_size, 1, 1, seq_len)
            attention_mask = attention_mask.to(dtype=torch.float).view(batch_size, -1)[:, None, None, :]
            attention_mask = (1.0 - attention_mask) * torch.finfo(attention_mask.dtype).min

        # Merge attention mask with attention bias.
        # NOTE: We no longer create attention_bias just for past_key_values.
        # The attention() method in OLMoBlock uses causal_lower_right for efficient
        # causal masking with KV cache, allowing flash attention to be used.
        if attention_bias is not None or attention_mask is not None or self.config.alibi:
            if attention_bias is None and self.config.alibi:
                attention_bias = get_causal_attention_bias(
                    self._OLMo__cache, past_length + seq_len, x.device
                ) + self.get_alibi_attention_bias(past_length + seq_len, x.device)
            elif attention_bias is None:
                attention_bias = get_causal_attention_bias(self._OLMo__cache, past_length + seq_len, x.device)
            elif attention_bias.dtype in (torch.int8, torch.bool):
                attention_bias = attention_bias.to(dtype=torch.float)
                attention_bias.masked_fill_(attention_bias == 0.0, torch.finfo(attention_bias.dtype).min)

            # Transform to the right shape and data type.
            mask_len = seq_len
            if attention_mask is not None:
                mask_len = attention_mask.shape[-1]
            elif past_key_values is not None:
                mask_len = past_key_values[0][0].shape[-2] + seq_len
            attention_bias = attention_bias[:, :, :mask_len, :mask_len].to(dtype=torch.float)

            # Add in the masking bias.
            if attention_mask is not None:
                attention_bias = attention_bias + attention_mask
                ensure_finite_(attention_bias, check_neg_inf=True, check_pos_inf=False)

        attn_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = [] if use_cache else None

        # decoder layers
        all_hidden_states = []

        # Apply blocks one-by-one.
        if self.config.block_group_size == 1:
            for block_idx, block in enumerate(self.transformer.blocks):
                # Fuse the state into the residual stream before block 0.
                if input_states is not None and block_idx == 0:
                    x = self._fuse(x, input_states)

                if output_hidden_states:
                    # add hidden states
                    all_hidden_states.append(x)

                layer_past = None if past_key_values is None else past_key_values[block_idx]
                if should_checkpoint_block(self.activation_checkpointing_strategy, block_idx):
                    # shape: (batch_size, seq_len, d_model)
                    x, cache = self._activation_checkpoint_fn(
                        block,
                        x,
                        attention_bias=attention_bias,
                        layer_past=layer_past,
                        use_cache=use_cache,
                        max_doc_len=max_doc_len,
                        cu_doc_lens=cu_doc_lens,
                    )
                else:
                    # shape: (batch_size, seq_len, d_model)
                    x, cache = block(
                        x,
                        attention_bias=attention_bias,
                        layer_past=layer_past,
                        use_cache=use_cache,
                        max_doc_len=max_doc_len,
                        cu_doc_lens=cu_doc_lens,
                    )

                if attn_key_values is not None:
                    assert cache is not None
                    attn_key_values.append(cache)
        else:
            # Block groups
            for group_idx, block_group in enumerate(self.transformer.block_groups):
                if output_hidden_states:
                    # add hidden states
                    all_hidden_states.append(x)

                layers_past = (
                    None
                    if past_key_values is None
                    else past_key_values[
                        group_idx * self.config.block_group_size : (group_idx + 1) * self.config.block_group_size
                    ]
                )

                group_start = group_idx * self.config.block_group_size

                if group_start == 0:
                    # Expand the group: run blocks individually so fusion fires before block 0.
                    for block_idx_in_group, block in enumerate(block_group):
                        actual_block_idx = group_start + block_idx_in_group
                        layer_past = None if layers_past is None else layers_past[block_idx_in_group]

                        # Fire fusion just before block 0.
                        if input_states is not None and actual_block_idx == 0:
                            x = self._fuse(x, input_states)

                        x, cache = block(
                            x,
                            attention_bias=attention_bias,
                            layer_past=layer_past,
                            use_cache=use_cache,
                            max_doc_len=max_doc_len,
                            cu_doc_lens=cu_doc_lens,
                        )

                        if attn_key_values is not None:
                            assert cache is not None
                            attn_key_values.append(cache)
                else:
                    x, cache = block_group(
                        x,
                        attention_bias=attention_bias,
                        layers_past=layers_past,
                        use_cache=use_cache,
                        max_doc_len=max_doc_len,
                        cu_doc_lens=cu_doc_lens,
                    )
                    if attn_key_values is not None:
                        assert cache is not None
                        attn_key_values.extend(cache)

        if last_logits_only:
            # shape: (batch_size, 1, d_model)
            x = x[:, -1, :].unsqueeze(1)

        # Apply final layer norm.
        # shape: (batch_size, seq_len or 1, d_model)
        x = self.transformer.ln_f(x)
        if output_hidden_states:
            # add final hidden state post-final-layernorm, following HuggingFace's convention
            all_hidden_states.append(x)

        # Get logits.
        # shape: (batch_size, seq_len or 1, vocab_size)
        if self.config.weight_tying:
            logits = F.linear(x, self.transformer.wte.weight, None)
        else:
            logits = self.transformer.ff_out(x)
        if self.config.scale_logits:
            logits.mul_(1 / (self.config.d_model**0.5))

        return StateVectorOLMoOutput(
            logits=logits,
            attn_key_values=attn_key_values,
            hidden_states=tuple(all_hidden_states) if output_hidden_states else None,
        )

    def forward_autoregressive(
        self,
        input_ids: torch.LongTensor,
        initial_state: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, List[Tuple[torch.Tensor, torch.Tensor]]]:
        """
        Process input sequence autoregressively, feeding the model's own states.

        This is the "slow" method that processes tokens one-by-one, using the
        state built from step i's output distribution as input to step i+1. This
        reflects true inference behavior where the teacher is not available.

        Args:
            input_ids: Input token IDs (batch, seq_len)
            initial_state: Optional initial state. If None, uses self.init_state.
                          Shape: (batch, 1, d_model) or (d_model,)
            attention_mask: Optional attention mask (batch, seq_len)
            past_key_values: Optional pre-computed KV cache (e.g., from prefix).
                            If provided, will be extended with new tokens.

        Returns:
            Tuple of:
                - all_logits: Logits for all positions (batch, seq_len, vocab_size)
                - final_state: State built from the last token's output (batch, 1, d_model)
                - kv_cache: Accumulated KV cache for all tokens (including past_key_values)
        """
        batch_size, seq_len = input_ids.shape
        device = input_ids.device

        # Initialize state
        if initial_state is None:
            current_state = self.init_state.unsqueeze(0).unsqueeze(0).expand(batch_size, 1, -1).clone()
        elif initial_state.dim() == 1:
            # (d_model,) -> (batch, 1, d_model)
            current_state = initial_state.unsqueeze(0).unsqueeze(0).expand(batch_size, 1, -1).clone()
        elif initial_state.dim() == 2:
            # (batch, d_model) -> (batch, 1, d_model)
            current_state = initial_state.unsqueeze(1).clone()
        else:
            current_state = initial_state.clone()

        all_logits = []
        kv_cache = past_key_values  # Start with provided KV cache (or None)

        # Initialize attention mask - must account for prefix if past_key_values provided
        if past_key_values is not None:
            prefix_len = past_key_values[0][0].shape[-2]  # Get prefix length from KV cache
            # Create attention mask for prefix + first token
            current_mask = torch.ones(batch_size, prefix_len + 1, device=device)
        else:
            current_mask = attention_mask

        for pos in range(seq_len):
            # Get single token
            token = input_ids[:, pos : pos + 1]  # (batch, 1)

            # Run forward pass for this single token
            output = self(
                token,
                input_states=current_state,
                attention_mask=current_mask,
                past_key_values=kv_cache,
                use_cache=True,
            )

            # Collect logits
            all_logits.append(output.logits)

            # Update state for next position: the model's own output distribution through the
            # same logits->state transform used at training.
            current_state = self.vsv_state_from_logits(output.logits[:, -1:, :])

            # Update KV cache
            kv_cache = output.attn_key_values

            # Update attention mask if present
            if current_mask is not None and pos < seq_len - 1:
                current_mask = torch.cat((current_mask, current_mask.new_ones((batch_size, 1))), dim=-1)

        # Concatenate all logits: (batch, seq_len, vocab_size)
        all_logits = torch.cat(all_logits, dim=1)

        return all_logits, current_state, kv_cache

    def generate(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
        attention_bias: Optional[torch.Tensor] = None,
        max_steps: int = 10,
        beam_size: int = 1,
        per_node_beam_size: Optional[int] = None,
        sampler: Optional[Sampler] = None,
        min_steps: Optional[int] = None,
        final_sequence_scorer: Optional[FinalSequenceScorer] = None,
        constraints: Optional[List[Constraint]] = None,
        initial_state: Optional[torch.Tensor] = None,
        prompt_state_mode: str = "fast",
        prefix_cache: Optional[Tuple[List[Tuple[torch.Tensor, torch.Tensor]], torch.Tensor]] = None,
    ) -> OLMoGenerateOutput:
        """
        Generate token IDs using beam search, feeding the model's own states forward.

        Unlike the base OLMo generate, this method:
        1. Feeds the state built from each step's output distribution as the next input state
        2. For the first token, uses init_state or provided initial_state

        :param input_ids: A tensor of shape `(batch_size, seq_len)`.
        :param attention_mask: Optional attention mask.
        :param attention_bias: Optional attention bias.
        :param initial_state: Optional initial state for the first position.
                             If None, uses self.init_state expanded to batch size.
                             Shape: (batch_size, 1, d_model)
        :param prompt_state_mode: How to handle state vectors for prompt tokens.
                                 - "fast": init_state for position 0, zeros for rest (single forward pass)
                                 - "autoregressive": Process prompt token-by-token, using the self-fed
                                   state from step i as input to step i+1 (slower but more accurate)
        :param prefix_cache: Optional tuple of (kv_cache, final_state) from a pre-computed prefix.
                            If provided, input_ids should only contain the new tokens (after prefix).
                            The KV cache and state will be used as the starting point.

        For an explanation of the other arguments, see :class:`BeamSearch`.
        """
        assert prompt_state_mode in ("fast", "autoregressive"), (
            f"prompt_state_mode must be 'fast' or 'autoregressive', got '{prompt_state_mode}'"
        )
        beam_search = BeamSearch(
            self.config.eos_token_id,
            max_steps=max_steps,
            beam_size=beam_size,
            per_node_beam_size=per_node_beam_size,
            sampler=sampler,
            min_steps=min_steps,
            final_sequence_scorer=final_sequence_scorer,
            constraints=constraints,
        )

        # Validate inputs.
        batch_size, seq_len = input_ids.shape
        if attention_mask is not None:
            assert attention_mask.shape == (batch_size, seq_len)
        if attention_bias is not None:
            assert len(attention_bias.shape) == 4
            assert attention_bias.shape[:2] == (batch_size, 1)
            assert (
                seq_len + beam_search.max_steps
                <= attention_bias.shape[2]
                == attention_bias.shape[3]
                <= self.config.max_sequence_length
            )

        tokens_generated = 0

        def flatten_past_key_values(
            past_key_values: List[Tuple[torch.Tensor, torch.Tensor]],
        ) -> Dict[str, torch.Tensor]:
            out = {}
            for i, (key, value) in enumerate(past_key_values):
                out[f"past_key_{i}"] = key
                out[f"past_value_{i}"] = value
            return out

        def unflatten_past_key_values(
            past_key_values: Dict[str, torch.Tensor],
        ) -> List[Tuple[torch.Tensor, torch.Tensor]]:
            out = []
            for i in range(self.config.n_layers):
                past_key = past_key_values[f"past_key_{i}"]
                past_value = past_key_values[f"past_value_{i}"]
                out.append((past_key, past_value))
            return out

        def process_prompt_autoregressive(
            prompt_ids: torch.Tensor,
            init_state: torch.Tensor,
            attn_mask: Optional[torch.Tensor],
        ) -> Tuple[torch.Tensor, List[Tuple[torch.Tensor, torch.Tensor]], Optional[torch.Tensor], torch.Tensor]:
            """
            Process prompt token-by-token, feeding the model's own states forward.

            Uses self.forward_autoregressive() for the core logic.

            Returns:
                - final_state: self-fed state after the last prompt token (batch, 1, d_model)
                - kv_cache: accumulated KV cache for all prompt tokens
                - updated_attention_mask: attention mask extended for all tokens
                - last_logits: logits from the last prompt token (for next token prediction)
            """
            # Use the forward_autoregressive method
            all_logits, final_state, kv_cache = self.forward_autoregressive(
                input_ids=prompt_ids,
                initial_state=init_state,
                attention_mask=attn_mask,
            )

            # Get last logits for next token prediction
            last_logits = all_logits[:, -1:, :]  # (batch, 1, vocab_size)

            # Update attention mask to match the full prompt length
            batch_sz, prompt_len = prompt_ids.shape
            if attn_mask is not None:
                # Extend attention mask to full prompt length
                updated_mask = torch.ones(batch_sz, prompt_len, device=prompt_ids.device, dtype=attn_mask.dtype)
            else:
                updated_mask = None

            return final_state, kv_cache, updated_mask, last_logits

        def step(
            last_predictions: torch.Tensor, state: Dict[str, torch.Tensor]
        ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
            nonlocal tokens_generated

            attention_mask = state.get("attention_mask")
            attention_bias = state.get("attention_bias")
            # Get the current input state (self-fed from the previous step)
            current_input_state = state.get("current_state")  # (batch, 1, d_model)
            has_prefix_cache = state.get("_has_prefix_cache") is not None

            if tokens_generated > 0:
                # Subsequent tokens: continue generation one token at a time
                past_key_values = unflatten_past_key_values(state)
                input_ids = last_predictions.unsqueeze(1)
                if attention_mask is not None:
                    group_size = input_ids.shape[0]
                    attention_mask = torch.cat((attention_mask, attention_mask.new_ones((group_size, 1))), dim=-1)
                # For subsequent tokens, use last_logits_only=True
                use_last_logits_only = True
            elif has_prefix_cache:
                # First step with prefix cache: process query tokens with cached prefix KV
                past_key_values = unflatten_past_key_values(state)
                input_ids = state["input_ids"]  # Query tokens (not prefix)

                # Process query with prefix KV cache using autoregressive mode
                all_logits, final_state, kv_cache = self.forward_autoregressive(
                    input_ids=input_ids,
                    initial_state=current_input_state,
                    attention_mask=attention_mask,
                    past_key_values=past_key_values,
                )

                tokens_generated += 1

                # Use logits from last query token for next token prediction
                log_probs = F.log_softmax(all_logits[:, -1, :], dim=-1)

                new_state = flatten_past_key_values(kv_cache)
                # Update attention mask for full sequence (prefix + query)
                total_len = kv_cache[0][0].shape[-2]  # Total sequence length from KV cache
                new_state["attention_mask"] = torch.ones(
                    input_ids.shape[0], total_len, device=input_ids.device, dtype=torch.float32
                )
                if attention_bias is not None:
                    new_state["attention_bias"] = attention_bias
                new_state["current_state"] = final_state

                return log_probs, new_state
            else:
                # First step: process prompt
                input_ids = state["input_ids"]
                prompt_len = input_ids.shape[1]

                if prompt_state_mode == "autoregressive":
                    # Process prompt token-by-token with autoregressive states
                    # This returns the state after the last prompt token, KV cache, and logits
                    next_input_state, kv_cache, attention_mask, last_logits = process_prompt_autoregressive(
                        input_ids,
                        current_input_state,
                        attention_mask,
                    )

                    tokens_generated += 1

                    # Use logits from last prompt token for next token prediction
                    log_probs = F.log_softmax(last_logits[:, -1, :], dim=-1)

                    new_state = flatten_past_key_values(kv_cache)
                    if attention_mask is not None:
                        new_state["attention_mask"] = attention_mask
                    if attention_bias is not None:
                        new_state["attention_bias"] = attention_bias
                    new_state["current_state"] = next_input_state

                    return log_probs, new_state

                else:
                    # Fast mode: init_state for position 0, zeros for rest
                    past_key_values = None
                    if current_input_state is not None and current_input_state.shape[1] == 1:
                        batch_sz = input_ids.shape[0]
                        full_input_states = torch.zeros(
                            batch_sz,
                            prompt_len,
                            self.config.d_model,
                            device=input_ids.device,
                            dtype=current_input_state.dtype,
                        )
                        full_input_states[:, 0, :] = current_input_state[:, 0, :]
                        current_input_state = full_input_states
                    use_last_logits_only = True

            tokens_generated += 1

            # Run forward pass with state vectors
            output = self(
                input_ids,
                input_states=current_input_state,
                attention_mask=attention_mask,
                attention_bias=attention_bias,
                past_key_values=past_key_values,
                use_cache=True,
                last_logits_only=use_last_logits_only,
            )
            log_probs = F.log_softmax(output.logits[:, -1, :], dim=-1)

            # Get the state for the next step: the model's own output distribution through the
            # shared logits->state transform.
            next_input_state = self.vsv_state_from_logits(output.logits[:, -1:, :])

            # Create new state with KV cache and the self-fed state
            new_state = flatten_past_key_values(output.attn_key_values)
            if attention_mask is not None:
                new_state["attention_mask"] = attention_mask
            if attention_bias is not None:
                new_state["attention_bias"] = attention_bias
            # Store the self-fed state for the next step
            new_state["current_state"] = next_input_state

            return log_probs, new_state

        # Initialize state
        initial_preds = input_ids.new_zeros((batch_size,))  # Arbitrary, won't use this.
        state: Dict[str, torch.Tensor] = {"input_ids": input_ids}
        if attention_mask is not None:
            state["attention_mask"] = attention_mask
        if attention_bias is not None:
            state["attention_bias"] = attention_bias

        # Handle prefix cache - start from pre-computed prefix
        if prefix_cache is not None:
            prefix_kv, prefix_state = prefix_cache
            # Add prefix KV cache to initial state
            state.update(flatten_past_key_values(prefix_kv))
            # Use the final state from prefix as the initial state for continuation
            state["current_state"] = prefix_state
            # Mark that we're continuing from a prefix (tokens_generated should start > 0)
            state["_has_prefix_cache"] = torch.tensor([1], device=input_ids.device)
            # Create attention mask for prefix + input
            prefix_len = prefix_kv[0][0].shape[-2]  # Get prefix length from KV cache
            if attention_mask is not None:
                # Extend attention mask to include prefix
                prefix_mask = torch.ones(
                    batch_size, prefix_len, device=input_ids.device, dtype=attention_mask.dtype
                )
                state["attention_mask"] = torch.cat([prefix_mask, attention_mask], dim=1)
            else:
                state["attention_mask"] = torch.ones(batch_size, prefix_len + seq_len, device=input_ids.device)
        elif initial_state is not None:
            state["current_state"] = initial_state
        else:
            # Use learnable init_state
            state["current_state"] = self.get_initial_state(batch_size, input_ids.device)

        with torch.no_grad():
            token_ids, scores = beam_search.search(initial_preds, state, step)

        return OLMoGenerateOutput(
            token_ids=token_ids,
            scores=scores,
        )
