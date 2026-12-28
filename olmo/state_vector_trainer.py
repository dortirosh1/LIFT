"""
Training modifications for state vector model.

This module extends the base Trainer to support dual-task learning with
language modeling and state vector prediction.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from itertools import islice
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

from .config import EvaluatorType
from .eval import Evaluator, instances_per_batch, lm_eval_budget
from .torch_util import barrier
from .state_vector_model import StateVectorOLMo, StateVectorConfig
from .teacher_model import TeacherModelManager
from .torch_util import get_global_rank, get_world_size, move_to_device
from .train import Trainer
from .vsv import (
    apply_cached_teacher_signal,
    load_topk_codebook,
    kd_loss_topk_aggtail,
    parse_pass_probs,
    placeholder_vsv_topk,
    topk_logits,
)


def _zero_loss_like(t: torch.Tensor) -> torch.Tensor:
    """A scalar zero on t's device/dtype -- the inactive multi-pass-loss slot."""
    return torch.zeros((), device=t.device, dtype=t.dtype)


def own_topk_of(state_config, lg: torch.Tensor):
    """(vals, idx) of the model's OWN logits, detached, to seed a self-fed refinement pass."""
    return topk_logits(lg.detach(), state_config.vsv_top_k)


def kd_loss_from_logits(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: torch.Tensor,
    temperature: float,
    reduction: str = "sum",
) -> torch.Tensor:
    """Temperature-scaled Hinton KD term: T^2 * KL(teacher || student) over next-token positions.

    Distills the distribution at the same positions CE supervises (logits[:, :-1]); positions whose
    label is the ignore index (-100) are masked out. KL is computed in float32 for numerical stability.

    Args:
        student_logits, teacher_logits: (B, T, V). Teacher should be detached / no-grad.
        labels: (B, T-1) shifted labels aligned to logits[:, :-1]; -100 marks ignored positions.
        temperature: softmax temperature T.
        reduction: "sum" -> T^2 * sum over valid positions (caller normalizes by tokens, matching CE);
                   "mean" -> T^2 * mean over valid positions.

    Returns:
        Scalar KD loss.
    """
    s = student_logits[..., :-1, :].float()
    t = teacher_logits[..., :-1, :].float()
    student_logp = F.log_softmax(s / temperature, dim=-1)
    teacher_p = F.softmax(t / temperature, dim=-1)
    # F.kl_div(input=log q, target=p) = sum p*(log p - log q) = KL(p || q) = KL(teacher || student)
    kl_per_pos = F.kl_div(student_logp, teacher_p, reduction="none").sum(dim=-1)  # (B, T-1)
    mask = (labels != -100).to(kl_per_pos.dtype)
    kl = (kl_per_pos * mask).sum()
    scaled = (temperature * temperature) * kl
    if reduction == "sum":
        return scaled
    return scaled / mask.sum().clamp(min=1.0)


__all__ = ["StateVectorTrainer"]

log = logging.getLogger(__name__)


@dataclass
class StateVectorTrainer(Trainer):
    """
    Extended trainer for state vector dual-task learning.

    This trainer modifies the forward pass to:
    1. Prepare input states from target states (shifted by one position)
    2. Compute both language modeling loss and state prediction loss
    3. Log individual losses for monitoring
    """

    state_config: StateVectorConfig = field(default_factory=StateVectorConfig)
    # Prefill-dummy diagnostics from the most recent microbatch (see _sample_dummy_mask)
    # "kmax_frac" carries the CONFIGURED default rather than 0.0: it is a schedule readout, not an
    # observation, and 0.0 would read as "prefixes were capped at one token" before the first
    # microbatch of a run rather than as "not measured yet".
    _last_dummy_stats: Dict[str, float] = field(
        default_factory=lambda: {"prob": 0.0, "frac": 0.0, "passes": 1.0, "kmax_frac": 1.0}
    )

    # Running min of the top-k KD objective's `d_s` across the step's micro-batches, kept as a
    # tensor and reduced to a float once per step (train/KDMinTailGap). None when the KD term is off.
    _kd_min_tail_gap: Optional[torch.Tensor] = None

    # Running masked sum/count of the teacher's coverage AT THE KD SUPPORT (train/KDTeacherCoverage).
    # The two metrics reduce differently on purpose: `_kd_min_tail_gap` is an extreme, so it reduces
    # by MINIMUM across the step's micro-batches (the worst position anywhere). Coverage is a level,
    # so it reduces by MEAN. Carried as sum+count so the batch figure is an exact position-level
    # mean rather than a mean of micro-batch means.
    _kd_coverage_sum: Optional[torch.Tensor] = None
    _kd_coverage_n: Optional[torch.Tensor] = None

    # Running masked count/total for train/KDTailSaturatedFrac. A level, so it reduces by SUM like
    # coverage. It complements `_kd_min_tail_gap`: a minimum over hundreds of thousands of positions
    # floors on a single one and then reads 0.0, while the fraction keeps discriminating across 0..1.
    _kd_tail_sat_sum: Optional[torch.Tensor] = None
    _kd_tail_sat_n: Optional[torch.Tensor] = None

    def __post_init__(self):
        super().__post_init__()
        # Verify model is StateVectorOLMo
        if not isinstance(self.model, StateVectorOLMo):
            raise TypeError(
                f"StateVectorTrainer requires a StateVectorOLMo model, got {type(self.model)}"
            )

    @property
    def _is_vsv(self) -> bool:
        """True for every run but the distill_logits baseline (state_source='teacher_probs')."""
        return not self.state_config.distill_logits

    @property
    def _vsv_input_off(self) -> bool:
        """True for the KD-only control: the top-k KD term with NO teacher-state input channel.

        The model is a plain transformer (no fusion, no embedder, no init/dummy state), so every
        eval method that feeds an input state -- 'autoregressive', 'zeros', 'teacher', 'dummy' --
        is undefined here and the only meaningful readout is the plain LM forward, exactly as for
        `distill_logits`. Training is unaffected: `_vsv_model_forward` still runs, because it
        computes the KD loss.
        """
        return self._is_vsv and getattr(self.state_config, "vsv_input_disable", False)

    @property
    def _self_teacher(self) -> bool:
        """True for the self-teacher ablation: no teacher model exists in this process.

        The collator emits a zero placeholder in the teacher's slot, so every training path is
        unchanged; what moves is EVAL. `eval_batch_with_teacher` has no teacher to consult, so the
        LM `teacher` method is replaced by `selfteacher` (two parallel passes: bootstrap from the
        dummy, then the model's own top-k at every position -- the training regime everywhere
        outside the dummied prefix), and downstream tasks use the same method. `dummy` and `autoregressive` need no
        teacher and keep their meaning.
        """
        return self._is_vsv and bool(getattr(self.state_config, "vsv_self_teacher", False))

    def _placeholder_or_teacher_topk(self, teacher_manager, input_ids):
        """The eval-side twin of the collator's branch: zeros under the self-teacher, else the teacher."""
        if self._self_teacher:
            vals, idx = placeholder_vsv_topk(input_ids, self._kd_select_k())
            return vals, idx
        return self._teacher_topk_for_eval(teacher_manager, input_ids)

    def _lm_eval_methods(self) -> Dict[str, Any]:
        """The LM eval methods this run supports, keyed by the name they are logged under."""
        if self.state_config.distill_logits or self._vsv_input_off:
            # Plain LM -- no input-state methods apply.
            return {"plain": self.eval_batch_plain}
        methods: Dict[str, Any] = {
            "autoregressive": self.eval_batch_autoregressive,
            "zeros": self.eval_batch_with_zeros,
        }
        if self._self_teacher:
            methods["selfteacher"] = self.eval_batch_self_teacher
        else:
            methods["teacher"] = self.eval_batch_with_teacher
        if self.state_config.vsv_dummy_enable:
            # The strictest prefill case: EVERY position dummied, one parallel pass. It measures
            # how much the model loses when it prefills without the teacher state, at the cost
            # of one extra parallel forward per eval.
            methods["dummy"] = self.eval_batch_with_dummy
        return methods

    def state_vector_model_forward(
        self,
        batch: Dict[str, Any],
        loss_reduction: str = "mean",
        compute_z_loss: bool = False,
        micro_batch_idx: int = 0,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor]:
        """
        Forward pass for state vector model with dual loss computation.

        Args:
            batch: Dictionary with input_ids, target_states, and optional masks
            loss_reduction: How to reduce the loss ("mean" or "sum")
            compute_z_loss: Whether to compute auxiliary z-loss
            micro_batch_idx: position of this micro-batch inside the accumulation step. Only the
                prefill-dummy sampler reads it (see _sample_dummy_mask); everything else ignores it.

        Returns:
            Tuple of (ce_loss, z_loss, state_loss, logits)
        """
        if self.state_config.distill_logits:
            return self._distill_model_forward(batch, loss_reduction, compute_z_loss)
        return self._vsv_model_forward(batch, loss_reduction, compute_z_loss, micro_batch_idx)

    def _distill_model_forward(
        self,
        batch: Dict[str, Any],
        loss_reduction: str = "mean",
        compute_z_loss: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor]:
        """Forward + losses for the regular logits-KD baseline (plain LM student).

        Returns (ce_loss, z_loss, kd_loss, logits). The KD loss travels in the state-loss slot;
        train_micro_batch / train_step combine and log it as KD when distill_logits is set.
        """
        assert loss_reduction != "none", "distill_logits mode does not support loss_reduction='none'"
        # Plain LM forward (no states, no fusion, no state head).
        output = self.dist_model(
            input_ids=batch["input_ids"],
            attention_mask=batch.get("attention_mask"),
            attention_bias=batch.get("attention_bias"),
            doc_lens=batch.get("doc_lens"),
            max_doc_lens=batch.get("max_doc_lens"),
        )
        logits = output.logits

        # Hard-label CE (identical to the SV path).
        logits_for_loss = logits[..., :-1, :].contiguous()
        logits_for_loss = logits_for_loss.view(-1, logits_for_loss.size(-1))
        labels = self.get_labels(batch)
        ce_loss, z_loss = self.loss_fn(
            logits_for_loss,
            labels.view(-1),
            ignore_index=-100,
            reduction=loss_reduction,
            compute_z_loss=compute_z_loss,
            z_loss_multiplier=self.z_loss_multiplier,
        )
        if loss_reduction == "none":
            ce_loss = ce_loss.view(batch["input_ids"].shape[0], -1)
            if z_loss is not None:
                z_loss = z_loss.view(batch["input_ids"].shape[0], -1)

        # Teacher logits (frozen, no grad) and the KD term.
        teacher_manager = TeacherModelManager.get_instance(
            model_name=self.state_config.teacher_model_name,
            revision=self.state_config.teacher_revision,
            device=str(self.device),
            compile_model=self.state_config.compile_teacher,
        )
        with torch.no_grad():
            teacher_logits = teacher_manager.extract_logits(batch["input_ids"])

        kd_loss = kd_loss_from_logits(
            logits,
            teacher_logits,
            labels,
            temperature=self.state_config.kd_temperature,
            reduction=loss_reduction if loss_reduction != "none" else "sum",
        )

        return ce_loss, z_loss, kd_loss, logits

    def _kd_select_k(self) -> int:
        """The k the TEACHER SELECTION uses: the wider of the input and KD supports.

        Must match the collator's `k_select` exactly. Eval extracts use it for the same reason
        training does -- if eval selected at `vsv_top_k` directly while training selected wider and
        sliced, the two would disagree on which TIED rows they kept (bf16 quantizes the top-256
        hard enough that only ~148 of 256 values are distinct), and a run with a wider KD support
        would be evaluated on an input support it never trained on.
        """
        return max(getattr(self.state_config, "vsv_top_k", 256), getattr(self.state_config, "vsv_kd_top_k", -1))

    def _teacher_topk_for_eval(self, teacher_manager, input_ids):
        """(vals, idx) -- the eval-side twin of the collator's teacher call."""
        cs_levels = getattr(self.state_config, "vsv_quant_levels", 0)
        cached_signal = cs_levels > 0
        out = teacher_manager.extract_topk_logits(
            input_ids,
            # max(input, KD) and let the model slice, matching training exactly -- see
            # _kd_select_k for why selecting at the input k here would be a real bug.
            self._kd_select_k(),
            microbatch_size=getattr(self.state_config, "teacher_topk_microbatch_size", 2),
            select_in_bf16=getattr(self.state_config, "vsv_topk_select_bf16", False),
            # Eval discards coverage, but the mode still follows the config so the eval path never
            # differs from training in how the top-k support is chosen.
            coverage_mode=getattr(self.state_config, "vsv_coverage_mode", "all"),
            clone_logits=getattr(self.state_config, "teacher_clone_logits", True),
            # The codebook's head-mass rescale reads the T=1 logsumexp (element 3).
            return_lse=cached_signal,
        )
        vals = out[0]
        if cached_signal:
            # The eval twin of the collator's transform: the student is evaluated on the same cached
            # object it was trained on. Codebook loaded once and kept on the instance.
            if cs_levels > 0 and getattr(self, "_cs_codebook", None) is None:
                self._cs_codebook = load_topk_codebook(self.state_config.vsv_quant_codebook, cs_levels)
            vals = apply_cached_teacher_signal(vals, out[3], codebook=getattr(self, "_cs_codebook", None))
        return vals, out[1]

    def _sample_dummy_mask(
        self, batch: Dict[str, Any], micro_batch_idx: int = 0
    ) -> Tuple[Optional[torch.Tensor], int]:
        """Sample the (B, T) prefix-dummy mask and this microbatch's refinement pass count.

        Returns (mask, n_passes); mask is None when the augmentation is off for this step.

        The augmentation decision and the prefix length k are PER SEQUENCE; the pass count is
        PER MICROBATCH. That split is deliberate: with a per-sequence pass count every microbatch
        would have to run the maximum number of forwards to serve its unluckiest sequence, so the
        cost would be ~max instead of ~mean. The per-sequence marginal is unchanged --
        P(sequence gets n passes) = p * P(n) -- which is the quantity the config specifies.

        RNG is a dedicated generator seeded from (seed, global_step, micro_batch_idx, rank) so a
        rerun of the same step reproduces the same masks, and so neither two ranks nor two
        micro-batches of the same optimizer step draw identical ones. The PASS COUNT is drawn from
        a second generator that deliberately omits the rank -- see below.
        """
        if not self.state_config.vsv_dummy_enable:
            return None, 1
        p = self.state_config.vsv_dummy_prob
        input_ids = batch["input_ids"]
        batch_size, seq_len = input_ids.shape
        device = input_ids.device

        gen = torch.Generator(device="cpu")
        # micro_batch_idx is passed in from the accumulation loop's enumerate() rather than kept
        # as an instance counter, for two reasons:
        #   * a counter would have to be reset at exactly the right place and restored at exactly
        #     the right value on resume; the loop index is re-derived from the micro-batch list
        #     every step, so a checkpoint resume reproduces it for free and nothing extra has to
        #     be serialized;
        #   * every rank splits its local batch into the same number of micro-batches in the same
        #     order, so the index cannot drift between ranks the way a counter mutated by
        #     conditionally-executed code could.
        # Seeding from global_step alone (the OPTIMIZER step) would give all `accum` micro-batches
        # of a step identical draws: correct marginals, but `accum`-fold fewer distinct draws.
        # 4096 leaves room for both the micro-batch count and the rank count without overlap.
        gen.manual_seed(
            ((self.cfg.seed * 1_000_003 + self.global_step) * 4096 + micro_batch_idx) * 4096
            + get_global_rank()
        )

        # The pass count gets its own generator, seeded WITHOUT the rank, because it must come out
        # identical on every rank: each refinement pass is another model forward, and under FSDP a
        # forward is a round of all-gathers. A rank running three forwards while its peer runs two
        # mismatches the peer's collectives and the job hangs until the NCCL watchdog fires. The
        # masks stay rank-distinct (they are local data); only the control flow has to agree.
        pass_gen = torch.Generator(device="cpu")
        pass_gen.manual_seed((self.cfg.seed * 1_000_003 + self.global_step) * 4096 + micro_batch_idx)
        pass_probs = torch.tensor(parse_pass_probs(self.state_config.vsv_dummy_pass_probs), dtype=torch.float)
        n_passes = int(torch.multinomial(pass_probs, 1, generator=pass_gen).item()) + 1

        augment = torch.rand(batch_size, generator=gen) < p
        kmax = max(1, int(round(self.state_config.vsv_dummy_kmax_frac * seq_len)))
        # k ~ U[0, kmax] inclusive, so k = kmax (a fully dummied sequence bar position 0) is
        # reachable. Robustness to a withheld prefix does not extend past the longest prefix seen
        # in training, so the top of the range has to be attainable.
        k = torch.randint(0, kmax + 1, (batch_size,), generator=gen)
        k = torch.where(augment, k, torch.zeros_like(k))

        positions = torch.arange(seq_len).unsqueeze(0)  # (1, T)
        mask = positions < k.unsqueeze(1)  # (B, T)
        mask[:, 0] = False  # position 0 always keeps init_state
        return mask.to(device), n_passes

    def _vsv_model_forward(
        self,
        batch: Dict[str, Any],
        loss_reduction: str = "mean",
        compute_z_loss: bool = False,
        micro_batch_idx: int = 0,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor]:
        """Forward + losses for the VSV model (state_source='teacher_probs').

        The teacher's top-k logits come from the collator (batch['vsv_logits'/'vsv_indices'],
        target-aligned; the model shifts internally). There is NO state loss; the optional top-k
        KD term (vsv_kd_lambda) travels in the state-loss slot, mirroring _distill_model_forward.

        Returns (ce_loss, z_loss, kd_loss, logits). ce_loss is the next-token CE of the
        loss-carrying (final) pass.
        """
        assert loss_reduction != "none", "VSV mode does not support loss_reduction='none'"
        labels = self.get_labels(batch)
        # Short-circuit on the config rather than inside _sample_dummy_mask, so that with the
        # augmentation off the forward is exactly the plain single-pass path.
        if getattr(self.state_config, "vsv_dummy_enable", False):
            dummy_mask, n_passes = self._sample_dummy_mask(batch, micro_batch_idx)
        else:
            dummy_mask, n_passes = None, 1

        def _run(
            refine: Optional[Tuple[torch.Tensor, Optional[torch.Tensor]]],
            mask: Optional[torch.Tensor] = None,
            refine_base: bool = False,
        ):
            # `mask` overrides the microbatch's mask for ONE call -- the full_then_remask
            # bootstrap, which masks everything regardless of what was sampled. None means "use
            # the sampled mask".
            return self.dist_model(
                input_ids=batch["input_ids"],
                vsv_logits=batch["vsv_logits"],
                vsv_indices=batch.get("vsv_indices"),
                vsv_dummy_mask=dummy_mask if mask is None else mask,
                vsv_refine_logits=None if refine is None else refine[0],
                vsv_refine_indices=None if refine is None else refine[1],
                vsv_refine_base=refine_base,
                attention_mask=batch.get("attention_mask"),
                attention_bias=batch.get("attention_bias"),
                doc_lens=batch.get("doc_lens"),
                max_doc_lens=batch.get("max_doc_lens"),
            )

        def _ce(lg: torch.Tensor, lb: torch.Tensor):
            lf = lg[..., :-1, :].contiguous()
            return self.loss_fn(
                lf.view(-1, lf.size(-1)),
                lb.reshape(-1),
                ignore_index=-100,
                reduction=loss_reduction,
                compute_z_loss=compute_z_loss,
                z_loss_multiplier=self.z_loss_multiplier,
            )

        def _own_topk(lg: torch.Tensor):
            """Top-k of the model's OWN logits, to seed the next pass.

            Done here rather than inside the model so the (B, T, V) logits tensor -- 10.7 GB at
            a typical microbatch -- can be freed before the next forward allocates its own. topk_logits touches
            no parameters, so this is FSDP-safe outside the wrapped forward.
            """
            return own_topk_of(self.state_config, lg)

        # BOOTSTRAP, THEN RE-MASK. n_passes keeps its meaning exactly -- the TOTAL forwards
        # this microbatch runs -- so the cost model is unchanged; only WHERE the self-feeding
        # happens moves. Passes 1..n-1 mask the whole sequence, the last pass re-masks a fresh
        # prefix and takes the self-fed state everywhere else. See vsv_selffeed_schedule in
        # state_vector_model.py.
        #
        # n_passes == 1 falls through to the ordinary path below: there is no previous pass, so
        # there is no self-fed state to build a final input from. Falling back (rather than
        # erroring, or silently forcing a minimum of 2) keeps vsv_dummy_pass_probs meaning what it
        # means and keeps the per-microbatch cost bounded by the draw. It also makes a mixture
        # like "0.5,0.5" the way to keep training the teacher-fed regime, which this schedule
        # otherwise never trains.
        schedule = getattr(self.state_config, "vsv_selffeed_schedule", "prefix")
        remask_schedule = dummy_mask is not None and n_passes > 1 and schedule != "prefix"

        if remask_schedule:
            assert dummy_mask is not None
            # Every position but 0, unconditionally, ignoring vsv_dummy_prob and kmax_frac (which
            # govern the sampled prefix only). Position 0 is cleared here as well as in the model so the recorded
            # mask is honest about what was fed. It covers everything, so
            # where(mask, self_fed, teacher) is self_fed throughout and no refine_base is needed.
            full_mask = torch.ones_like(dummy_mask)
            full_mask[:, 0] = False
            # force_eager for the SAME dynamo hazard as the cheap multi-pass branch below, and it
            # is load-bearing for the same reason: these are no_grad forwards, i.e. a second
            # dynamo guard variant of the compiled block, and they only run on micro-batches that
            # drew n_passes >= 2 -- so the compile can land after an earlier micro-batch's
            # backward, where FSDP(SHARD_GRAD_OP) holds a bf16 param view carrying an fp32 .grad
            # and dynamo's fakifier reassigns it without the `.data` hack. See the comment in the
            # branch below for the traceback.
            refine = None
            with torch.no_grad(), torch.compiler.set_stance("force_eager"):
                for _ in range(n_passes - 1):
                    refine = _own_topk(_run(refine, mask=full_mask).logits)
            # The loss-carrying pass: dummy on the sampled prefix, the self-fed state everywhere
            # else, the teacher's distribution nowhere.
            output = _run(refine, refine_base=True)
            logits = output.logits
            ce_loss, z_loss = _ce(logits, labels)
        elif dummy_mask is None or n_passes == 1:
            output = _run(None)
            logits = output.logits
            ce_loss, z_loss = _ce(logits, labels)
        else:
            # Cheap variant: refinement passes are diagnostics for the final pass's input, so
            # they run under no_grad and only the last pass carries the loss.
            refine = None
            # force_eager is load-bearing, not a performance choice. The no_grad forward is a
            # SECOND dynamo guard variant of the compiled block (grad mode is part of dynamo's
            # global-state guard), and it only runs on micro-batches that drew n_passes >= 2 --
            # so its compile can land on micro-batch > 0, after an earlier micro-batch's
            # backward. There, FSDP(SHARD_GRAD_OP, param=bf16, reduce=fp32) legitimately holds a
            # bf16 param view carrying an fp32 .grad, using a `.data` hack to bypass the dtype
            # check (_flat_param.py:2030). Dynamo's fakifier redoes that assignment WITHOUT the
            # hack (meta_utils.py: `r.grad = ...`) and dies:
            #     RuntimeError: attempting to assign a gradient with dtype 'float' to a tensor
            #     with dtype 'c10::BFloat16'
            # Running eager here leaves the loss-carrying
            # pass as the only compiled variant, and THAT one runs in every micro-batch, so its
            # compile is always taken at mb 0 where zero_grad(set_to_none=True) has just run.
            with torch.no_grad(), torch.compiler.set_stance("force_eager"):
                for _ in range(n_passes - 1):
                    refine = _own_topk(_run(refine).logits)
            output = _run(refine)
            logits = output.logits
            ce_loss, z_loss = _ce(logits, labels)

        if dummy_mask is not None:
            self._last_dummy_stats = {
                "prob": self.state_config.vsv_dummy_prob,
                "frac": float(dummy_mask.float().mean().item()),
                "passes": float(n_passes),
                "kmax_frac": self.state_config.vsv_dummy_kmax_frac,
            }

        if self.state_config.vsv_kd_lambda > 0:
            # The top-k KD term needs the teacher's FULL-VOCAB logsumexp at
            # kd_temperature. The collator emits a separate tensor only when that temperature
            # differs from 1; otherwise the T=1 tensor (the one coverage is defined against) is
            # already the right one.
            teacher_lse = batch.get("vsv_kd_logsumexp")
            if teacher_lse is None:
                teacher_lse = batch.get("vsv_logsumexp")
            if teacher_lse is None:
                raise ValueError(
                    "vsv_kd_form='aggtail' needs batch['vsv_logsumexp'], which the collator "
                    "emits only when vsv_return_logsumexp is set. The launcher derives that "
                    "from vsv_kd_lambda, so reaching here means the collator was constructed "
                    "with a different state_config than the trainer holds."
                )
            kd_stats: Dict[str, torch.Tensor] = {}
            kd_loss = kd_loss_topk_aggtail(
                logits,
                batch["vsv_logits"],
                batch.get("vsv_indices"),
                teacher_lse,
                labels,
                temperature=self.state_config.kd_temperature,
                reduction=loss_reduction,
                stats=kd_stats,
            )
            # Running MINIMUM over the step's micro-batches: the warning is the worst position
            # anywhere in the batch, not whatever the last micro-batch happened to hold.
            gap = kd_stats.get("min_d_s")
            if gap is not None:
                self._kd_min_tail_gap = (
                    gap if self._kd_min_tail_gap is None else torch.minimum(self._kd_min_tail_gap, gap)
                )
            cov_sum, cov_n = kd_stats.get("teacher_coverage_sum"), kd_stats.get("teacher_coverage_n")
            if cov_sum is not None and cov_n is not None:
                self._kd_coverage_sum = (
                    cov_sum if self._kd_coverage_sum is None else self._kd_coverage_sum + cov_sum
                )
                self._kd_coverage_n = cov_n if self._kd_coverage_n is None else self._kd_coverage_n + cov_n
            sat_sum, sat_n = kd_stats.get("tail_saturated_sum"), kd_stats.get("tail_saturated_n")
            if sat_sum is not None and sat_n is not None:
                self._kd_tail_sat_sum = (
                    sat_sum if self._kd_tail_sat_sum is None else self._kd_tail_sat_sum + sat_sum
                )
                self._kd_tail_sat_n = sat_n if self._kd_tail_sat_n is None else self._kd_tail_sat_n + sat_n
        else:
            kd_loss = torch.tensor(0.0, device=ce_loss.device)

        return ce_loss, z_loss, kd_loss, logits

    def train_micro_batch(
        self, micro_batch: Dict[str, Any], batch_size_in_tokens: int, micro_batch_idx: int = 0
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        """
        Train on a single micro-batch with dual loss.

        Returns:
            Tuple of (total_loss, ce_loss, z_loss, state_loss)
        """
        ce_loss, z_loss, state_loss, logits = self.state_vector_model_forward(
            micro_batch,
            compute_z_loss=self.cfg.softmax_auxiliary_loss,
            loss_reduction="sum",
            micro_batch_idx=micro_batch_idx,
        )

        # Normalize by batch size in tokens
        ce_loss = ce_loss / batch_size_in_tokens
        state_loss = state_loss / batch_size_in_tokens

        # In case this helps with memory utilization
        del micro_batch

        # Get loss to optimize for
        if self.cfg.softmax_auxiliary_loss:
            assert z_loss is not None
            z_loss = z_loss / batch_size_in_tokens
            loss = ce_loss + z_loss
        else:
            loss = ce_loss

        # Combine. KD mode: alpha*CE + (1-alpha)*KD; VSV: CE + vsv_kd_lambda*KD (KD in the
        # state-loss slot, zero when off).
        if self.state_config.distill_logits:
            alpha = self.state_config.kd_alpha
            loss = alpha * loss + (1.0 - alpha) * state_loss
        else:
            loss = loss + self.state_config.vsv_kd_lambda * state_loss

        del logits

        return loss, ce_loss, z_loss, state_loss

    def train_batch(
        self, batch: Dict[str, Any]
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor]:
        """
        Standard parallel training on a full batch with micro-batching support.

        Returns:
            Tuple of (ce_batch_loss, z_batch_loss, state_batch_loss)
        """
        from contextlib import nullcontext
        from .config import DistributedStrategy, DDPGradSyncMode

        # Split into micro-batches
        micro_batches = self.split_batch(batch)
        batch_size_in_tokens = batch["input_ids"].numel()

        del batch

        ce_batch_loss = torch.tensor(0.0, device=self.device)
        z_batch_loss = None if not self.cfg.softmax_auxiliary_loss else torch.tensor(0.0, device=self.device)
        state_batch_loss = torch.tensor(0.0, device=self.device)
        num_micro_batches = len(micro_batches)

        for micro_batch_idx, micro_batch in enumerate(micro_batches):
            # Setup sync context for DDP
            grad_sync_context = nullcontext
            if (
                self.cfg.distributed_strategy == DistributedStrategy.ddp
                and self.cfg.ddp is not None
                and self.cfg.ddp.grad_sync_mode == DDPGradSyncMode.batch
            ):
                if micro_batch_idx != num_micro_batches - 1:
                    grad_sync_context = self.dist_model.no_sync

            with grad_sync_context():
                autocast_device = "mps" if self.device.type == "mps" else "cuda"
                with torch.autocast(autocast_device, enabled=True, dtype=self.cfg.autocast_precision):
                    # Run forward pass
                    loss, ce_loss, z_loss, state_loss = self.train_micro_batch(
                        micro_batch, batch_size_in_tokens, micro_batch_idx=micro_batch_idx
                    )

                    # Update losses
                    ce_batch_loss += ce_loss.detach()
                    state_batch_loss += state_loss.detach()

                    if z_loss is not None:
                        assert z_batch_loss is not None
                        z_batch_loss += z_loss.detach()

                # Run backward pass
                loss.backward()

        return ce_batch_loss, z_batch_loss, state_batch_loss

    def train_step(self, batch: Dict[str, Any], reduce_global_loss: bool = True) -> Dict[str, float]:
        """
        Execute a single training step with state vector learning.
        """
        metrics: Dict[str, float] = {}

        # Reset before the forward/backward that fills it, so the metric is THIS step's minimum.
        self._kd_min_tail_gap = None
        self._kd_coverage_sum = None
        self._kd_coverage_n = None
        self._kd_tail_sat_sum = None
        self._kd_tail_sat_n = None

        # Write data-indices to file
        if self.indices_file is not None and "index" in batch:
            indices = "\t".join(str(int(i)) for i in batch["index"])
            self.indices_file.write(f"{self.global_step}\t{indices}\n")

        # Record masked instances
        if (instance_mask := batch.get("instance_mask")) is not None:
            metrics["train/masked_instances_local_rank"] = (~instance_mask).sum().item()

        # Zero gradients
        self.optim.zero_grad(set_to_none=True)

        # Move tensors to device
        batch = move_to_device(batch, self.device)

        # Run forward-backward pass
        (
            ce_batch_loss,
            z_batch_loss,
            state_batch_loss,
        ) = self.train_batch(batch)

        # Reduce losses across ranks
        if reduce_global_loss:
            dist.reduce(ce_batch_loss, 0)
            ce_batch_loss.div_(get_world_size())
            dist.reduce(state_batch_loss, 0)
            state_batch_loss.div_(get_world_size())
            if z_batch_loss is not None:
                dist.reduce(z_batch_loss, 0)
                z_batch_loss.div_(get_world_size())

        # Clip gradients and collect metrics
        should_log_optim_metrics_this_step = self.should_log_optim_metrics_this_step()
        optim_metrics = self.optim.clip_grads_and_collect_metrics(
            self.global_step,
            collect_param_metrics=should_log_optim_metrics_this_step,
            process_group=self.dist_model.process_group,
        )

        # Adjust learning rate
        for group in self.optim.param_groups:
            group["lr"] = self.scheduler.get_lr(
                self.cfg.optimizer.learning_rate, self.scheduler_current, self.scheduler_max
            )
            group["max_grad_norm"] = self.scheduler.get_max_grad_norm(
                self.cfg.max_grad_norm, self.scheduler_current, self.scheduler_max
            )
            group["max_grad_norm_ratio"] = self.scheduler.get_max_grad_norm(
                self.cfg.max_grad_norm_ratio, self.scheduler_current, self.scheduler_max
            )

        # Optimizer step
        self.optim.step()

        # Collect metrics
        if torch.isnan(ce_batch_loss):
            raise ValueError("nan CE loss encountered")
        if torch.isnan(state_batch_loss):
            raise ValueError("nan state loss encountered")
        if z_batch_loss is not None and torch.isnan(z_batch_loss):
            raise ValueError("nan Z loss encountered")

        for key, value in optim_metrics.items():
            metrics[f"optim/{key}"] = value.item()

        # Log losses
        self.cur_train_loss = ce_batch_loss.item()
        self.min_train_loss = min(self.min_train_loss, self.cur_train_loss)

        metrics["train/CrossEntropyLoss"] = self.cur_train_loss
        metrics["train/Perplexity"] = math.exp(self.cur_train_loss)
        if self.state_config.distill_logits:
            alpha = self.state_config.kd_alpha
            metrics["train/KDLoss"] = state_batch_loss.item()
            metrics["train/TotalLoss"] = alpha * ce_batch_loss.item() + (1.0 - alpha) * state_batch_loss.item()
        else:
            kd_lambda = self.state_config.vsv_kd_lambda
            metrics["train/KDLoss"] = state_batch_loss.item()
            metrics["train/TotalLoss"] = ce_batch_loss.item() + kd_lambda * state_batch_loss.item()
            if self.state_config.vsv_kd_lambda > 0:
                # Logged so the effective KD weight is visible next to the losses it scales.
                metrics["train/KDLambda"] = kd_lambda
            if self._kd_min_tail_gap is not None:
                # The top-k KD objective's early warning. d_s -> 0 means the student has put
                # essentially all its mass on the teacher's top-k, which is where `d = A - a` loses
                # its digits to cancellation and the forward stops being able to move. A healthy run
                # sits far from zero; watch for it falling by ORDERS OF MAGNITUDE rather than for a
                # threshold crossing. One .item() per step, not per micro-batch.
                metrics["train/KDMinTailGap"] = self._kd_min_tail_gap.item()
            if self._kd_coverage_sum is not None and self._kd_coverage_n is not None:
                # The teacher's coverage at the KD support -- what `vsv_kd_top_k` actually bought.
                # ONE .item() for the whole step, on the already-reduced ratio.
                metrics["train/KDTeacherCoverage"] = (self._kd_coverage_sum / self._kd_coverage_n).item()
            if self._kd_tail_sat_sum is not None and self._kd_tail_sat_n is not None:
                # The share of scored positions whose off-support mass has collapsed below
                # _TAIL_EPS. READ IT ALONGSIDE train/KDMinTailGap, not instead of it: the gap is
                # the extreme ("is anything at the floor") and this is the level ("how much of the
                # batch"). The gap saturates at 0.0 on the first collapsed position and then says
                # nothing more; this keeps moving. ONE .item() for the whole step.
                frac = (self._kd_tail_sat_sum.float() / self._kd_tail_sat_n).item()
                metrics["train/KDTailSaturatedFrac"] = frac
            # Teacher-state input diagnostics: entropy of the (temperature-adjusted) input
            # distributions over the top-k support (so its max is log(k), not log(V)),
            # and how much full-softmax mass the top-k support captured.
            if "vsv_logits" in batch:
                with torch.no_grad():
                    # The INPUT support, not the KD support: this entropy's ceiling is log(k) of
                    # the input support, so it stays comparable across runs with different KD
                    # supports.
                    input_k = getattr(self.state_config, "vsv_top_k", 256)
                    ent_logits = batch["vsv_logits"]
                    if 0 < input_k < ent_logits.shape[-1]:
                        ent_logits = ent_logits[..., :input_k]
                    ent_temp = self.state_config.vsv_temperature
                    p = F.softmax(ent_logits.float() / ent_temp, dim=-1)
                    metrics["train/VSVInputEntropy"] = -(p * p.clamp_min(1e-12).log()).sum(-1).mean().item()
            if "vsv_topk_coverage" in batch:
                metrics["train/VSVTopkCoverage"] = batch["vsv_topk_coverage"].mean().item()
            if self.state_config.vsv_dummy_enable:
                # These come from the LAST microbatch of the step, not the whole batch: the
                # pass count is drawn per microbatch, so a step-level average would hide it.
                # DummyFrac is the fraction of positions whose VSV was withheld.
                metrics["train/DummyProb"] = self._last_dummy_stats["prob"]
                metrics["train/DummyFrac"] = self._last_dummy_stats["frac"]
                metrics["train/DummyPasses"] = self._last_dummy_stats["passes"]
                # The configured maximum prefix fraction.
                metrics["train/DummyKmax"] = self._last_dummy_stats["kmax_frac"]

        if z_batch_loss is not None:
            metrics["train/ZLoss"] = z_batch_loss.item()

        # Post-step optimizer metrics
        if should_log_optim_metrics_this_step:
            optim_metrics = self.optim.get_post_step_metrics(
                self.dist_model, process_group=self.dist_model.process_group
            )
            for key, value in optim_metrics.items():
                metrics[f"optim/{key}"] = value.item()

        return metrics

    def split_batch(self, batch: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Split batch into micro-batches, including target_states.
        """
        microbatch_size = self.cfg.device_train_microbatch_size
        batch_size = batch["input_ids"].shape[0]

        if batch_size <= microbatch_size:
            return [batch]
        else:
            micro_batches = {}
            for key, value in batch.items():
                if isinstance(value, torch.Tensor):
                    micro_batches[key] = value.split(microbatch_size, dim=0)
                elif isinstance(value, list):
                    micro_batches[key] = [
                        value[microbatch_size * i : microbatch_size * i + microbatch_size]
                        for i in range(math.ceil(batch_size / microbatch_size))
                    ]
                else:
                    raise ValueError(f"unexpected item in batch: '{key}={value}'")

            return [
                {key: value[i] for key, value in micro_batches.items()}
                for i in range(len(micro_batches["input_ids"]))
            ]

    def eval_batch_with_teacher(self, batch: Dict[str, Any]) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Evaluate a batch with state vector input from teacher model.

        During evaluation, the model receives dual input (tokens + states) just like training.
        States are extracted from the teacher model on-the-fly.

        Input states are prepared as:
        - input_states[0] = init_state (learnable)
        - input_states[i] = teacher_states[i-1] for i > 0
        """
        if self._self_teacher:
            raise RuntimeError(
                "eval_batch_with_teacher under vsv_self_teacher: no teacher model exists in this "
                "process; use eval_batch_self_teacher (the eval() method map already does)"
            )
        # Get teacher states for this batch
        teacher_manager = TeacherModelManager.get_instance(
            model_name=self.state_config.teacher_model_name,
            revision=self.state_config.teacher_revision,
            device=str(self.device),
            compile_model=self.state_config.compile_teacher,
        )

        with torch.no_grad():
            # Extract teacher states.
            vsv_logits, vsv_indices = self._teacher_topk_for_eval(teacher_manager, batch["input_ids"])

        # Forward pass with state vectors (same as training)
        with torch.autocast("cuda", enabled=True, dtype=self.cfg.autocast_precision):
            output = self.dist_model(
                input_ids=batch["input_ids"],
                vsv_logits=vsv_logits,
                vsv_indices=vsv_indices,
                attention_mask=batch.get("attention_mask"),
                attention_bias=batch.get("attention_bias"),
                doc_lens=batch.get("doc_lens"),
                max_doc_lens=batch.get("max_doc_lens"),
            )

            logits = output.logits

            # Compute CE loss
            logits_for_loss = logits[..., :-1, :].contiguous()
            logits_for_loss = logits_for_loss.view(-1, logits_for_loss.size(-1))
            labels = self.get_labels(batch)
            labels = labels.view(-1)

            ce_loss = F.cross_entropy(logits_for_loss, labels, ignore_index=-100, reduction="none")
            ce_loss = ce_loss.view(batch["input_ids"].shape[0], -1)

        return ce_loss.mean(dim=-1), logits

    def eval_batch_with_dummy(self, batch: Dict[str, Any], n_passes: int = 1) -> Tuple[torch.Tensor, torch.Tensor]:
        """Evaluate with the VSV withheld at EVERY position but 0 — parallel prefill, worst case.

        This is what serving does when the whole context is prompt. ``n_passes > 1`` runs the
        Jacobi refinement: pass j rebuilds the masked positions from the model's own top-k logits
        from pass j-1, through the same transform used at inference.

        Note the teacher is still consulted for ``vsv_logits`` even though every position is
        masked. That is deliberate — it keeps this path byte-for-byte the training path with the
        mask set to all-ones, so a discrepancy here is a real discrepancy and not a second
        implementation. It costs one teacher forward per eval batch.
        """
        input_ids = batch["input_ids"]
        teacher_manager = None
        if not self._self_teacher:
            teacher_manager = TeacherModelManager.get_instance(
                model_name=self.state_config.teacher_model_name,
                revision=self.state_config.teacher_revision,
                device=str(self.device),
                compile_model=self.state_config.compile_teacher,
            )
        with torch.no_grad():
            vsv_logits, vsv_indices = self._placeholder_or_teacher_topk(teacher_manager, input_ids)

        dummy_mask = torch.ones_like(input_ids, dtype=torch.bool)
        dummy_mask[:, 0] = False

        with torch.autocast("cuda", enabled=True, dtype=self.cfg.autocast_precision):
            refine = None
            for _ in range(max(1, n_passes)):
                output = self.dist_model(
                    input_ids=input_ids,
                    vsv_logits=vsv_logits,
                    vsv_indices=vsv_indices,
                    vsv_dummy_mask=dummy_mask,
                    vsv_refine_logits=None if refine is None else refine[0],
                    vsv_refine_indices=None if refine is None else refine[1],
                    attention_mask=batch.get("attention_mask"),
                    attention_bias=batch.get("attention_bias"),
                    doc_lens=batch.get("doc_lens"),
                    max_doc_lens=batch.get("max_doc_lens"),
                )
                refine = own_topk_of(self.state_config, output.logits)

            logits = output.logits
            logits_for_loss = logits[..., :-1, :].contiguous()
            logits_for_loss = logits_for_loss.view(-1, logits_for_loss.size(-1))
            labels = self.get_labels(batch).view(-1)
            ce_loss = F.cross_entropy(logits_for_loss, labels, ignore_index=-100, reduction="none")
            ce_loss = ce_loss.view(input_ids.shape[0], -1)

        return ce_loss.mean(dim=-1), logits

    def eval_batch_self_teacher(self, batch: Dict[str, Any]) -> Tuple[torch.Tensor, torch.Tensor]:
        """The self-teacher ablation's stand-in for the `teacher` method: two parallel passes.

        Pass 1 is the dummy at every position but 0; pass 2 feeds the model's own top-k from pass
        1 at every position -- exactly what the training's loss-carrying pass sees off the prefix, so
        this is "the training regime" readout in the same sense `teacher` is for a teacher-fed run.
        It is `eval_batch_with_dummy` at n_passes=2, named so its metric key says what it is.
        """
        return self.eval_batch_with_dummy(batch, n_passes=2)

    def eval_batch_plain(self, batch: Dict[str, Any]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Plain LM eval (no state vectors) — used by the regular logits-KD baseline.

        Runs the student as an ordinary OLMo LM and returns (per-sequence mean CE, logits),
        matching the (ce_loss, logits) contract the evaluators expect.
        """
        with torch.autocast("cuda", enabled=True, dtype=self.cfg.autocast_precision):
            output = self.dist_model(
                input_ids=batch["input_ids"],
                attention_mask=batch.get("attention_mask"),
                attention_bias=batch.get("attention_bias"),
                doc_lens=batch.get("doc_lens"),
                max_doc_lens=batch.get("max_doc_lens"),
            )
            logits = output.logits
            logits_for_loss = logits[..., :-1, :].contiguous().view(-1, logits.size(-1))
            labels = self.get_labels(batch).view(-1)
            ce_loss = F.cross_entropy(logits_for_loss, labels, ignore_index=-100, reduction="none")
            ce_loss = ce_loss.view(batch["input_ids"].shape[0], -1)
        return ce_loss.mean(dim=-1), logits

    def eval_batch_with_zeros(self, batch: Dict[str, Any]) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Evaluate a batch using zeros for state vectors (except init_state at position 0).

        This is a fast parallel evaluation method where input states are prepared as:
        - input_states[0] = init_state (learnable)
        - input_states[i] = zeros for i > 0

        This is done by passing zeros as target_states, so that:
        - _prepare_input_states_from_targets sets input_states[0] = init_state
        - _prepare_input_states_from_targets sets input_states[1:] = target_states[:-1] = zeros
        """
        input_ids = batch["input_ids"]
        batch_size, seq_len = input_ids.shape

        with torch.autocast("cuda", enabled=True, dtype=self.cfg.autocast_precision):
            # Create zero target_states so that input_states[1:] = zeros
            # while input_states[0] = init_state (handled by _prepare_input_states_from_targets)
            zero_target_states = torch.zeros(
                batch_size,
                seq_len,
                self.model.config.d_model,
                device=input_ids.device,
                dtype=self.cfg.autocast_precision,
            )

            output = self.dist_model(
                input_ids=input_ids,
                target_states=zero_target_states,  # Model computes input_states internally
                attention_mask=batch.get("attention_mask"),
                attention_bias=batch.get("attention_bias"),
                doc_lens=batch.get("doc_lens"),
                max_doc_lens=batch.get("max_doc_lens"),
            )

            logits = output.logits

            # Compute CE loss
            logits_for_loss = logits[..., :-1, :].contiguous()
            logits_for_loss = logits_for_loss.view(-1, logits_for_loss.size(-1))
            labels = self.get_labels(batch)
            labels = labels.view(-1)

            ce_loss = F.cross_entropy(logits_for_loss, labels, ignore_index=-100, reduction="none")
            ce_loss = ce_loss.view(batch_size, -1)

        return ce_loss.mean(dim=-1), logits

    # Alias for backward compatibility
    def eval_batch(self, batch: Dict[str, Any]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Alias for eval_batch_with_teacher for backward compatibility."""
        return self.eval_batch_with_teacher(batch)

    def eval_batch_autoregressive(self, batch: Dict[str, Any]) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Evaluate a batch using autoregressive state vector generation.

        For LM evaluation, the model must generate its own state vectors autoregressively
        since we don't have access to teacher states at inference time. This method
        processes tokens one-by-one, using the predicted state from step i as input
        for step i+1.

        Uses FSDP.summon_full_params to gather all model parameters temporarily.
        This is safe and efficient because:
        - We're in torch.no_grad() context, no gradient sync needed
        - Memory is sufficient: student (~2-4GB) + teacher (~2GB) + activations fits easily
        - Each GPU temporarily holds the full model during eval only
        - Parameters are automatically re-sharded after the context exits

        Returns:
            Tuple of (ce_loss, logits) where ce_loss has shape (batch_size,)
        """
        input_ids = batch["input_ids"]
        batch_size, seq_len = input_ids.shape
        attention_mask = batch.get("attention_mask")

        # Use summon_full_params to gather all model parameters temporarily
        # This allows direct access to init_state and other parameters
        # without meta tensor issues. Parameters are re-sharded after context exits.
        summon_context = (
            FSDP.summon_full_params(self.dist_model, writeback=False, recurse=True)
            if isinstance(self.dist_model, FSDP)
            else torch.no_grad()  # No-op context for non-FSDP
        )

        with summon_context:
            # Access init_state directly from the model (now materialized)
            model = self.model
            init_state = model.init_state.data

            with torch.autocast("cuda", enabled=True, dtype=self.cfg.autocast_precision):
                # Initialize state with learnable init_state
                # Shape: (batch, 1, d_model)
                current_state = init_state.unsqueeze(0).unsqueeze(0).expand(batch_size, 1, -1).clone()

                # Compute loss incrementally instead of storing all logits.
                # This saves ~1.5GB per 1000 steps (batch=8, vocab=100K).
                total_ce_loss = torch.zeros(batch_size, device=input_ids.device)
                num_tokens = 0
                kv_cache = None
                current_mask = attention_mask
                last_logits = None  # Keep only last logits for return value

                for pos in range(seq_len):
                    # Get single token
                    token = input_ids[:, pos : pos + 1]  # (batch, 1)

                    # Run forward pass through the unwrapped model directly
                    # (inside summon_full_params, parameters are fully materialized)
                    output = model(
                        token,
                        input_states=current_state,
                        attention_mask=current_mask,
                        past_key_values=kv_cache,
                        use_cache=True,
                    )

                    # Compute loss incrementally: logits at pos predict token at pos+1
                    if pos < seq_len - 1:
                        next_token = input_ids[:, pos + 1]  # (batch,)
                        step_loss = F.cross_entropy(
                            output.logits.squeeze(1),  # (batch, vocab)
                            next_token,
                            ignore_index=-100,
                            reduction="none",
                        )  # (batch,)
                        total_ce_loss += step_loss
                        num_tokens += 1

                    # Update state for next position (VSV: own output distribution, same
                    # transform as training — see StateVectorOLMo.vsv_state_from_logits).
                    current_state = model.vsv_state_from_logits(output.logits[:, -1:, :])

                    # Update KV cache
                    kv_cache = output.attn_key_values

                    # Update attention mask if present
                    if current_mask is not None and pos < seq_len - 1:
                        current_mask = torch.cat((current_mask, current_mask.new_ones((batch_size, 1))), dim=-1)

                    # Keep last logits for compatibility (some evaluators may need it)
                    last_logits = output.logits

                # Average loss over sequence
                ce_loss = total_ce_loss / max(num_tokens, 1)

        # Return mean loss per sample and last logits (for compatibility)
        return ce_loss, last_logits

    def eval_step(self, batch: Dict[str, Any], evaluator: Evaluator) -> None:
        """
        Execute a single evaluation step.

        For LM evaluation (perplexity), uses autoregressive state generation.
        For downstream evaluation, uses teacher states (same as training).
        """
        # Move tensors to the right device
        batch = move_to_device(batch, self.device)

        # Run forward pass
        with torch.no_grad():
            if self.state_config.distill_logits or self._vsv_input_off:
                # Both KD-only baselines are plain LMs (no states).
                ce_loss, logits = self.eval_batch_plain(batch)
            elif evaluator.type == EvaluatorType.lm:
                # LM perplexity: use autoregressive state generation
                ce_loss, logits = self.eval_batch_autoregressive(batch)
            elif self._self_teacher:
                # Downstream tasks on the self-teacher ablation: its training regime is its own
                # bootstrapped state, and there is no teacher to consult anyway.
                ce_loss, logits = self.eval_batch_self_teacher(batch)
            else:
                # Downstream tasks: use teacher states (matches training behavior)
                ce_loss, logits = self.eval_batch(batch)

        # Update metrics
        evaluator.update_metrics(batch, ce_loss, logits)

        barrier()

    def eval(self) -> Dict[str, Any]:
        """
        Run evaluation with several input-state methods for LM evaluation.

        For each LM evaluator, runs every method in _lm_eval_methods(), typically:
        1. autoregressive: the model's own state from step i is the input for step i+1 (slow)
        2. zeros: init_state at position 0, zeros elsewhere (fast, parallel)
        3. teacher: teacher states as input (fast, parallel, like training), or selfteacher
           when no teacher exists
        4. dummy: the dummy state at every position but 0 (when prefix dummy is enabled)
        Plain-LM baselines run only "plain".

        For each method, logs:
        - Perplexity per dataset
        - Average latency per batch

        For downstream evaluators, uses teacher states (same as training behavior).
        """
        # Zero gradients and set model to 'eval' mode.
        self.optim.zero_grad(set_to_none=True)
        self.dist_model.eval()

        # Track total eval time
        eval_start_time = time.perf_counter()
        total_tokens_processed = 0

        eval_metrics = {}

        # Define LM evaluation methods. The 'zeros' and 'autoregressive' methods depend on the
        # input-state fusion mechanism; see _lm_eval_methods for the per-run map.
        lm_eval_methods = self._lm_eval_methods()

        for evaluator in self.evaluators:
            log.info(f"Running evaluation for '{evaluator.label}'...")

            if evaluator.type == EvaluatorType.lm:
                # For LM evaluation, run all three methods
                for method_name, eval_fn in lm_eval_methods.items():
                    log.info(f"  Running LM eval with method: {method_name}")

                    # Reset metrics for this method
                    evaluator.reset_metrics()

                    # Initialize data loader iterator
                    eval_batches = iter(evaluator.eval_loader)

                    # Adjust how many batches to evaluate on.
                    #
                    # 'subset_num_batches' is a GLOBAL instance budget, split across ranks so that
                    # the scored sequences -- and therefore the perplexity -- do not depend on how
                    # many GPUs the run holds. See lm_eval_budget().
                    eval_batch_size = evaluator.eval_loader.batch_size or 1
                    num_eval_batches, max_eval_instances = lm_eval_budget(
                        evaluator.subset_num_batches
                        if evaluator.subset_num_batches is not None
                        else self.cfg.eval_subset_num_batches,
                        eval_batch_size,
                        get_world_size(),
                        get_global_rank(),
                        len(evaluator.eval_loader),
                    )
                    eval_batches = islice(eval_batches, num_eval_batches)
                    batch_takes = instances_per_batch(num_eval_batches, eval_batch_size, max_eval_instances)

                    # Track latency
                    total_latency = 0.0
                    batch_count = 0

                    # Run model over batches
                    for eval_step_idx, eval_batch in enumerate(eval_batches):
                        # Move tensors to the right device
                        eval_batch = move_to_device(eval_batch, self.device)

                        # Time the evaluation
                        torch.cuda.synchronize() if torch.cuda.is_available() else None
                        start_time = time.perf_counter()

                        with torch.no_grad():
                            ce_loss, logits = eval_fn(eval_batch)

                        torch.cuda.synchronize() if torch.cuda.is_available() else None
                        end_time = time.perf_counter()

                        total_latency += end_time - start_time
                        batch_count += 1

                        # Count tokens for throughput calculation
                        batch_tokens = eval_batch["input_ids"].numel()
                        total_tokens_processed += batch_tokens

                        # Update metrics. The tail batch of this rank's share of the global budget
                        # is computed in full but only partly scored, so the set of sequences behind
                        # the metric is identical at every world size.
                        evaluator.update_metrics(eval_batch, ce_loss[: batch_takes[eval_step_idx]], logits)

                        barrier()

                        # Log to console
                        if (
                            eval_step_idx + 1 == num_eval_batches
                            or (eval_step_idx + 1) % self.cfg.console_log_interval == 0
                        ):
                            log.info(f"  [eval_step={eval_step_idx + 1}/{num_eval_batches}] method={method_name}")

                    # Compute metrics for this method
                    method_metrics = evaluator.compute_metrics()

                    # Rename metrics to include method name and add latency
                    for key, value in method_metrics.items():
                        # Original key format: eval/{label}/Perplexity
                        # New key format: eval/{label}/{method}/Perplexity
                        parts = key.split("/")
                        if len(parts) >= 3:
                            # Insert method name before the metric name
                            new_key = f"{parts[0]}/{parts[1]}/{method_name}/{parts[2]}"
                        else:
                            new_key = f"{key}/{method_name}"
                        eval_metrics[new_key] = value

                    # Add average latency metric
                    avg_latency = total_latency / batch_count if batch_count > 0 else 0.0
                    eval_metrics[f"eval/{evaluator.label}/{method_name}/AvgLatency"] = avg_latency

                    # Log perplexity values from this method's metrics
                    # method_metrics has keys like "eval/c4_en-validation/Perplexity"
                    # which we transformed to "eval/c4_en-validation/{method}/Perplexity"
                    ppl_values = {k: v for k, v in method_metrics.items() if "Perplexity" in k}
                    if ppl_values:
                        ppl_strs = [f"{k.split('/')[1]}={v:.2f}" for k, v in sorted(ppl_values.items())]
                        log.info(f"  Method {method_name}: {', '.join(ppl_strs)}, avg_latency={avg_latency:.4f}s")
                    else:
                        log.info(f"  Method {method_name}: avg_latency={avg_latency:.4f}s")

                    del eval_batches

                # Log combined metrics for this evaluator
                # Filter by method names we just added (metrics have dataset labels, not evaluator label)
                lm_method_names = ["autoregressive", "zeros", "teacher", "selfteacher", "dummy", "plain"]
                self.log_metrics_to_console(
                    f"{evaluator.label}",
                    {
                        k: v
                        for k, v in eval_metrics.items()
                        if any(method in k for method in lm_method_names) or evaluator.label in k
                    },
                )

            else:
                # For downstream evaluation, use teacher states (same as training behavior)
                evaluator.reset_metrics()

                eval_batches = iter(evaluator.eval_loader)

                num_eval_batches = (
                    evaluator.subset_num_batches
                    if evaluator.subset_num_batches is not None
                    else self.cfg.eval_subset_num_batches
                )
                if num_eval_batches > 0:
                    num_eval_batches = min(num_eval_batches, len(evaluator.eval_loader))
                    eval_batches = islice(eval_batches, num_eval_batches)

                for eval_step_idx, eval_batch in enumerate(eval_batches):
                    self.eval_step(eval_batch, evaluator)

                    if (
                        eval_step_idx + 1 == num_eval_batches
                        or (eval_step_idx + 1) % self.cfg.console_log_interval == 0
                    ):
                        log.info(f"[eval_step={eval_step_idx + 1}/{num_eval_batches}]")

                metrics = evaluator.compute_metrics()
                eval_metrics.update(metrics)
                self.log_metrics_to_console(f"{evaluator.label}", metrics)

                del eval_batches

        # Eval compiles a bunch more versions, and the result is terrible. This way we get back to zero.
        if self.cfg.compile is not None:
            torch.compiler.reset()

        # Log total eval time and throughput
        eval_end_time = time.perf_counter()
        total_eval_time = eval_end_time - eval_start_time
        avg_throughput = total_tokens_processed / total_eval_time if total_eval_time > 0 else 0

        log.info("=== EVAL SUMMARY ===")
        log.info(f"  Total eval time: {total_eval_time:.2f}s")
        log.info(f"  Total tokens processed: {total_tokens_processed:,}")
        log.info(f"  Average throughput: {avg_throughput:.1f} tokens/sec")

        eval_metrics["eval/total_time_seconds"] = total_eval_time
        eval_metrics["eval/total_tokens"] = total_tokens_processed
        eval_metrics["eval/throughput_tokens_per_sec"] = avg_throughput

        # Clear CUDA memory cache after eval to release fragmented memory before training resumes
        # This is important because eval uses summon_full_params which can cause significant fragmentation
        import gc

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            # Log memory state after cleanup
            allocated = torch.cuda.memory_allocated() / 1024**3
            reserved = torch.cuda.memory_reserved() / 1024**3
            log.info(f"  Memory after cleanup: allocated={allocated:.2f}GB, reserved={reserved:.2f}GB")

        return eval_metrics
