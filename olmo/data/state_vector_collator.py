"""
Data collator that adds the teacher's top-k output distribution to each batch.
The teacher runs on the fly; the model shifts the state so input_state(i) = teacher_state(i-1).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Any, Dict, List, Union

import torch

from .collator import DataCollator
from ..teacher_model import TeacherModelManager
from ..vsv import (
    apply_cached_teacher_signal,
    load_topk_codebook,
    placeholder_vsv_topk,
    topk_coverage_per_sequence,
)


__all__ = ["StateVectorDataCollator"]


@dataclass
class StateVectorDataCollator(DataCollator):
    """
    Extends DataCollator with the teacher's top-k output logits.

    - batch["vsv_logits"] / batch["vsv_indices"]: the teacher's top-k values and vocab indices,
      aligned with input_ids (position i is the teacher's prediction after token i)
    - the model shifts them right internally, with init_state at position 0
    """

    teacher_model_name: str = "allenai/OLMo-2-0425-1B-early-training"
    teacher_revision: str = "stage1-step36000-tokens76B"
    teacher_device: str = "cuda:0"
    compile_teacher: bool = True  # Whether to use torch.compile on teacher model
    # VSV: emit the teacher's top-k output logits. Raw values — the model applies vsv_temperature
    # itself.
    vsv_top_k: int = 256
    # Teacher top-k extraction options; see TeacherModelManager.extract_topk_logits. The defaults
    # give the reference (bit-exact) behaviour.
    vsv_topk_select_bf16: bool = False  # select top-k in the teacher's native dtype
    vsv_coverage_mode: str = "all"  # "all" | "first_chunk" | "off"
    teacher_clone_logits: bool = True  # False drops the full-vocab defensive clone
    teacher_topk_microbatch_size: int = 2  # sequences per teacher forward
    # Emit the teacher's full-vocab logsumexp as batch["vsv_logsumexp"], (B, T) fp32. Needed only
    # by the top-k KD term; off by default so runs that do not use it pay nothing.
    vsv_return_logsumexp: bool = False
    # The KD support, independent of the teacher-state input support; <= 0 means "same as
    # vsv_top_k". Selection happens ONCE at max(vsv_top_k, vsv_kd_top_k) -- torch.topk returns
    # descending, so the input path takes the first vsv_top_k and the KD term takes the whole
    # selection. One teacher forward, two supports.
    vsv_kd_top_k: int = -1
    # Temperature of the SECOND full-vocab logsumexp, emitted as batch["vsv_kd_logsumexp"] when it
    # differs from 1.0. batch["vsv_logsumexp"] stays at T=1 always, because that is what
    # train/VSVTopkCoverage is defined against.
    vsv_kd_lse_temperature: float = 1.0
    # The self-teacher ablation: emit a zero placeholder in the teacher's slot and never load a
    # teacher. The model validates the rest.
    vsv_self_teacher: bool = False
    # Cached teacher signal: snap the top-k log-ratios to a codebook of `vsv_quant_levels` levels,
    # exactly as a precomputed cache would store them. Off when 0; see olmo.vsv.
    vsv_quant_levels: int = 0
    vsv_quant_codebook: str = ""
    _cs_codebook: Optional[torch.Tensor] = None

    _teacher_initialized: bool = False

    def __post_init__(self):
        # Validate the cached-signal knobs at construction, not at the first batch.
        if self.vsv_quant_levels > 0:
            if not self.vsv_quant_codebook:
                raise ValueError(
                    "vsv_quant_levels > 0 needs vsv_quant_codebook (a .npy of dequantised log-ratios)"
                )
            self._cs_codebook = load_topk_codebook(self.vsv_quant_codebook, self.vsv_quant_levels)
        elif self.vsv_quant_codebook:
            raise ValueError("vsv_quant_codebook given but vsv_quant_levels is 0")

    @property
    def cached_signal_active(self) -> bool:
        return self.vsv_quant_levels > 0

    def _placeholder_device(self) -> Optional[str]:
        """Where a self-teacher run's zero placeholder is built: the training GPU, not the CPU.

        The teacher-fed path's top-k is produced on ``teacher_device`` (the rank's GPU), so it never
        crosses the host link. A placeholder built on the CPU would be copied over by the trainer
        every step (over a GB per device batch at k=1024, synchronous and unpinned), so it is built
        where the teacher's output would have been. Only in the main process: a DataLoader worker
        must not touch CUDA, so with ``num_workers > 0`` it stays on the CPU (``None``).
        """
        if (
            str(self.teacher_device).startswith("cuda")
            and torch.cuda.is_available()
            and torch.utils.data.get_worker_info() is None
        ):
            return self.teacher_device
        return None

    def _ensure_teacher_initialized(self) -> TeacherModelManager:
        """Lazily initialize the teacher model manager."""
        if not self._teacher_initialized:
            self._teacher_manager = TeacherModelManager.get_instance(
                model_name=self.teacher_model_name,
                revision=self.teacher_revision,
                device=self.teacher_device,
                compile_model=self.compile_teacher,
            )
            self._teacher_initialized = True
        return self._teacher_manager

    def __call__(self, items: Union[List[Dict[str, Any]], List[torch.Tensor]]) -> Dict[str, Any]:
        """
        Collate the batch and add the teacher's top-k output distribution.

        The teacher runs on every position; the model shifts the result so that
        input_state[i] comes from position i-1 and input_state[0] = model.init_state.

        Returns:
            Batch dict with input_ids and the base collator's keys, plus vsv_logits,
            vsv_indices, and optionally vsv_logsumexp, vsv_kd_logsumexp, vsv_topk_coverage
        """
        # First, use parent collator to create base batch
        batch = super().__call__(items)

        # Self-teacher ablation: no teacher is ever instantiated. Checked BEFORE
        # `_ensure_teacher_initialized`, because the teacher's load, compile and per-batch
        # forward are what this flag removes. The zero placeholder keeps
        # every downstream consumer's key/shape/dtype contract; the model masks it out of the
        # input at every position (see vsv_self_teacher in state_vector_model.py) and the
        # trainer's KD block is gated off by the same validation. No coverage key is emitted, so
        # train/VSVTopkCoverage is simply absent rather than a meaningless 0.
        if self.vsv_self_teacher:
            vals, idx = placeholder_vsv_topk(
                batch["input_ids"], max(self.vsv_top_k, self.vsv_kd_top_k), device=self._placeholder_device()
            )
            batch["vsv_logits"] = vals
            batch["vsv_indices"] = idx
            return batch

        # Ensure teacher is initialized
        teacher_manager = self._ensure_teacher_initialized()

        # The teacher's output distribution (top-k) is the auxiliary input.
        # `tuple`, not the declared union: extract_topk_logits returns a 3-tuple or a 4-tuple
        # depending on return_lse, and a plain bool cannot narrow that for a type checker.
        out: tuple
        # ONE selection at the wider of the two supports. The VSV input path slices the front
        # off inside the model, so with vsv_kd_top_k <= vsv_top_k this is a single selection at
        # vsv_top_k.
        k_select = max(self.vsv_top_k, self.vsv_kd_top_k)
        with torch.no_grad():
            out = teacher_manager.extract_topk_logits(
                batch["input_ids"],
                k_select,
                microbatch_size=self.teacher_topk_microbatch_size,
                select_in_bf16=self.vsv_topk_select_bf16,
                coverage_mode=self.vsv_coverage_mode,
                clone_logits=self.teacher_clone_logits,
                return_lse=self.vsv_return_logsumexp,
                kd_lse_temperature=self.vsv_kd_lse_temperature,
                # Pin the diagnostic to the INPUT support even when the KD support is wider,
                # so train/VSVTopkCoverage always reports the input support's coverage.
                coverage_top_k=self.vsv_top_k,
            )
        vals, idx, coverage = out[0], out[1], out[2]
        if self.cached_signal_active:
            # Make the live teacher's top-k the object a precomputed cache would hold. The
            # coverage diagnostic is recomputed on the transformed values so
            # train/VSVTopkCoverage reports what the student is actually fed.
            lse_t1 = out[3] if self.vsv_return_logsumexp else None
            vals = apply_cached_teacher_signal(vals, lse_t1, codebook=self._cs_codebook)
            if coverage is not None and lse_t1 is not None:
                coverage = topk_coverage_per_sequence(vals, lse_t1, self.vsv_top_k)
        batch["vsv_logits"] = vals
        if idx is not None:
            batch["vsv_indices"] = idx
        if self.vsv_return_logsumexp:
            # (B, T) fp32 — the teacher's full-vocab logsumexp. The key's
            # ABSENCE is the signal that no KD term can run, exactly as for vsv_topk_coverage.
            # Trainer.split_batch slices it along dim 0 with everything else, so nothing
            # further is needed to reach the microbatch.
            batch["vsv_logsumexp"] = out[3]
            if len(out) > 4 and out[4] is not None:
                # Only when kd_lse_temperature != 1.0 -- see the field's comment. Its ABSENCE
                # is the signal to the trainer that the T=1 tensor is the right one to use.
                batch["vsv_kd_logsumexp"] = out[4]
        # None only when vsv_coverage_mode="off"; the key's ABSENCE is what makes the trainer
        # skip the train/VSVTopkCoverage metric, so do not insert a placeholder here.
        if coverage is not None:
            batch["vsv_topk_coverage"] = coverage
        return batch
