"""
VSV (Vocabulary State Vector) building blocks.

The VSV model replaces the teacher hidden-state input of the SV model with the teacher's
OUTPUT DISTRIBUTION over the vocabulary, and drops the state loss entirely: at inference the
model feeds its own output distribution forward, so the LM head doubles as the state generator.

This module holds the pure pieces: top-k selection over logits, the temperature softmax, the
distribution -> d_model "soft token" embedder, and the top-k Hinton KD term. Everything is
shape-agnostic over leading dims.
"""

from __future__ import annotations

import logging
import math
import os
from typing import Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig

log = logging.getLogger(__name__)

_INDEX_BOUNDS_LOGGED = False


# Read once at import. `check_vsv_index_bounds` is called from `VSVEmbedder.forward`, inside the
# `torch.compile`d model, and an `os.environ` read is not traceable: reading it per call would put a
# graph break in every forward even with the flag unset. As a module constant, dynamo specialises on
# a Python bool and folds the check away when it is False. Toggling the env var at runtime therefore
# has no effect; tests patch `olmo.vsv._DEBUG_INDEX_BOUNDS` directly.
_DEBUG_INDEX_BOUNDS = os.environ.get("VSV_DEBUG_INDEX_BOUNDS", "") not in ("", "0", "false", "False", "no")


def _debug_index_bounds_enabled() -> bool:
    """The import-time value. Used by olmo.teacher_model's producer-side checks."""
    return _DEBUG_INDEX_BOUNDS


def check_vsv_index_bounds(indices: Optional[torch.Tensor], probs: torch.Tensor, mat: torch.Tensor) -> None:
    """Host-side bounds check on the VSV embedder's index tensor. OFF unless VSV_DEBUG_INDEX_BOUNDS.

    A device-side ``ScatterGatherKernel.cu:163`` assert names no values: it says an index was out of
    bounds and nothing about which, how far, or against what. This turns it into a host-side message
    carrying the actual ranges, shapes and dtypes.

    Gated because ``.min()``/``.max()`` force a GPU sync, and this runs on every micro-batch. Unset,
    it costs nothing. Set ``VSV_DEBUG_INDEX_BOUNDS=1`` to enable it.

    The observed ranges are logged once per process even when they are legal, so a passing run
    still records what the indices were.
    """
    if indices is None or not _DEBUG_INDEX_BOUNDS:
        return
    global _INDEX_BOUNDS_LOGGED
    if indices.numel() == 0:
        return
    lo, hi = int(indices.min()), int(indices.max())
    detail = (
        f"indices {tuple(indices.shape)} {indices.dtype} range [{lo}, {hi}]; "
        f"probs {tuple(probs.shape)} {probs.dtype}; matrix {tuple(mat.shape)} {mat.dtype}; "
        f"contiguous idx={indices.is_contiguous()} probs={probs.is_contiguous()}"
    )
    if lo < 0 or hi >= mat.shape[0]:
        raise IndexError(
            f"VSV embedder index out of bounds for the embedding matrix: {detail}. "
            f"Valid range is [0, {mat.shape[0]}). This is the host-side form of "
            f"ScatterGatherKernel.cu:163."
        )
    if not _INDEX_BOUNDS_LOGGED:
        _INDEX_BOUNDS_LOGGED = True
        log.info("VSV_DEBUG_INDEX_BOUNDS: %s", detail)


__all__ = [
    "topk_logits",
    "probs_from_topk_logits",
    "VSVEmbedder",
    "kd_loss_topk_aggtail",
    "log1mexp",
    "parse_pass_probs",
    "logsumexp_from_max",
    "load_topk_codebook",
    "quantise_topk_logits",
    "apply_cached_teacher_signal",
    "rescale_head_mass",
    "topk_coverage_per_sequence",
]


@torch.compile(dynamic=False)
def _logsumexp_from_max_compiled(logits: torch.Tensor, maxes: torch.Tensor, temperature: float) -> torch.Tensor:
    """The compiled kernel behind ``logsumexp_from_max``. Call the wrapper, never this."""
    shifted = (logits.float() - maxes.float()) / temperature
    return shifted.exp().sum(-1).log() + maxes.squeeze(-1).float() / temperature


def logsumexp_from_max(logits: torch.Tensor, maxes: torch.Tensor, temperature: float) -> torch.Tensor:
    """Full-vocab ``logsumexp(logits / temperature)`` in fp32, given a precomputed max.

    ``logits`` is (..., V) in any float dtype; ``maxes`` is (..., 1) and must be >= the row max
    (it is subtracted for stability, so any upper bound is CORRECT, and the true max is the
    best-conditioned one). Returns (...) float32.

    Several design choices here are deliberate; tests/test_teacher_lse_coverage.py asserts them.

    1. **Not ``torch.logsumexp``.** On a bf16 input eager ``logsumexp`` returns bf16 and
       accumulates in bf16; over a 100,352-wide vocabulary that costs ~0.02 nats of precision.
       ATen also materializes ``(self - maxes).exp_()`` at the INPUT dtype (10.7 GB per chunk at
       ``teacher_topk_microbatch_size=52``), and ``logits.float().logsumexp(-1)`` doubles that to
       21.4 GB, because under ``amp_bf16`` autocast ``logsumexp`` is on the fp32 promotion list.
    2. **``temperature`` is an argument, not applied by the caller.** An eager ``logits / T``
       outside this function materializes a full (chunk, T, V) copy in the input dtype, which is
       exactly the cost this exists to avoid. Inside, it fuses into the reduction.
    3. **``maxes`` is passed in.** ``torch.topk`` has already computed the row max (the global
       argmax is always inside the top-k), so the caller hands over ``vals[..., 0:1]`` and the
       vocabulary is swept once, not twice.

    Compiled with ``dynamic=False`` (specialize per shape) and never ``fullgraph=True``: the
    bf16/fp32 grad-dtype dynamo error is reproducible on this path.

    4. **Call it only with grad disabled; the assert below is an invariant.** Grad mode is part of
       dynamo's global-state guard, so a grad-enabled caller compiles a second variant of this
       kernel, which may first compile after an earlier ``loss.backward()``. There, FSDP
       (SHARD_GRAD_OP, bf16 params, fp32 reduction) holds a bf16 param view carrying an fp32
       ``.grad`` via a ``.data`` assignment; dynamo's fakifier redoes that assignment without it
       and fails with ``RuntimeError: attempting to assign a gradient with dtype 'float' to a
       tensor with dtype 'c10::BFloat16'``. Every legitimate caller is already inside
       ``@torch.no_grad()`` or an ``autograd.Function.forward`` (which runs with grad disabled), so
       the assert costs nothing and turns a violation into an immediate crash rather than a hang.

       The assert lives in this eager wrapper, not in the compiled kernel, so it fires before
       dynamo traces anything.
    """
    assert not torch.is_grad_enabled(), (
        "logsumexp_from_max must be called with grad disabled -- a grad-enabled caller compiles a "
        "second dynamo variant that can first-compile after a backward and hit the FSDP bf16/fp32 "
        "grad-dtype error. Wrap the call in torch.no_grad()."
    )
    return _logsumexp_from_max_compiled(logits, maxes, temperature)


def placeholder_vsv_topk(input_ids: torch.Tensor, k: int, device: Optional[Union[str, torch.device]] = None):
    """The (vals, idx) pair a self-teacher run carries in the teacher's slot: zeros.

    Under ``vsv_self_teacher`` no teacher is loaded, but every consumer of the batch still expects
    ``vsv_logits`` (B, T, k) fp32 and ``vsv_indices`` (B, T, k) int64, the dtypes
    ``TeacherModelManager.extract_topk_logits`` emits. The model embeds these into an input state
    that the bootstrap pass masks at every position but 0 (which is ``init_state`` regardless), so
    their values never reach the loss; ``tests/test_self_teacher_ablation.py`` checks that the loss
    and gradients are identical under any teacher, this one included. Zeros rather than random so
    the placeholder is reproducible and obviously not a distribution.

    ``device`` (default: ``input_ids.device``) is where the zeros are built. The collator passes the
    training GPU: at k=1024 the pair can exceed a gigabyte, and building it on the CPU (where the
    collator's ``input_ids`` live) would add a host allocation and a blocking host-to-device copy to
    every step. Same shape, dtype and values either way.
    """
    B, T = input_ids.shape
    dev = input_ids.device if device is None else device
    vals = torch.zeros(B, T, k, dtype=torch.float32, device=dev)
    idx = torch.zeros(B, T, k, dtype=torch.int64, device=dev)
    return vals, idx


def parse_pass_probs(spec) -> list:
    """Parse ``vsv_dummy_pass_probs`` into a normalized list over n_passes = 1, 2, 3, ...

    Accepts a str, a float or a list, because the parsed type depends on the value: the
    `--state_config.*` parser coerces `1.0` to a float while `0.5,0.3,0.2` has no numeric reading
    and stays a string.

    Raises rather than silently normalizing a degenerate input such as `0,0,0`: a run that quietly
    fell back to 1 pass would look like a healthy run.
    """
    if isinstance(spec, (int, float)):
        vals = [float(spec)]
    elif isinstance(spec, (list, tuple)):
        vals = [float(x) for x in spec]
    else:
        vals = [float(x) for x in str(spec).split(",") if x.strip() != ""]
    total = sum(vals)
    if not vals or any(v < 0 for v in vals) or total <= 0:
        raise ValueError(f"vsv_dummy_pass_probs={spec!r} is not a distribution")
    return [v / total for v in vals]


def topk_logits(logits: torch.Tensor, top_k: int) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Select the top-k raw logit values (and their vocab indices) along the last dim.

    Returns (vals, idx) with shapes (..., k); idx is None when top_k <= 0 or >= vocab size,
    meaning "dense" — downstream consumers treat vals as the full (..., V) logits.
    Selection is temperature-invariant, so temperature is applied later (probs_from_topk_logits).
    """
    if top_k is None or top_k <= 0 or top_k >= logits.shape[-1]:
        return logits, None
    vals, idx = torch.topk(logits, top_k, dim=-1)
    return vals, idx


def probs_from_topk_logits(vals: torch.Tensor, temperature: Union[float, torch.Tensor]) -> torch.Tensor:
    """Temperature softmax over the (top-k or dense) logit values, in float32.

    ``temperature`` may be a Tensor (a learnable log-temperature, passed as exp(logT) shaped
    (1,)). It broadcasts against the last axis exactly as the float does, and the
    division is where the gradient to that parameter comes from -- so do NOT wrap this in
    no_grad or coerce the argument with float().

    softmax over the k raw values == the full-vocab softmax renormalized over the same support,
    so this is "top-k truncation + renormalize" in one op.
    """
    return F.softmax(vals.float() / temperature, dim=-1)


class VSVEmbedder(nn.Module):
    """Maps a (possibly top-k sparse) vocab distribution to a d_model "soft token" embedding:
    the probability-weighted sum of rows of a (vocab, d_model) matrix.

    The matrix is the model's input embedding ("wte"), passed in via ``matrix`` (shared, zero
    new parameters).

    ``scatter_matmul`` selects HOW the weighted sum is computed; both forms compute the same
    function (see ``forward``).
    """

    def __init__(
        self,
        config: ModelConfig,
        mode: str,
        scatter_matmul: bool = False,
    ):
        super().__init__()
        if mode != "wte":
            raise ValueError(f"unknown vsv_embedding_mode: {mode!r} (want 'wte')")
        self.config = config
        self.mode = mode
        self.scatter_matmul = scatter_matmul

    def forward(
        self,
        probs: torch.Tensor,
        indices: Optional[torch.Tensor],
        matrix: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """probs (..., k) + indices (..., k) -> (..., d_model). indices=None means dense (..., V).

        TWO FORMS OF THE SAME WEIGHTED SUM, selected by ``self.scatter_matmul``:

        * **gather** (default): fetch the k rows and reduce over k. Materializes a
          ``(..., k, d_model)`` intermediate (26 GiB at mb=52, T=1024, k=256, d=1024, bf16),
          which is then reduced away.
        * **scatter+matmul**: scatter the k probabilities into a dense ``(N, V)`` row and take one
          matmul against the matrix. The non-selected columns are exactly zero, so the matmul's
          reduction over V *is* the probability-weighted sum -- algebraically identical, agreeing
          to reassociation only (rel. L2 ~2.4e-3 in bf16, ~1.5e-4 in fp32, and closer to an fp32
          reference than the gather form). It trades that large transient for a persistent dense
          probability matrix (~10 GiB at the same shapes), its cost is flat in k, and it is
          substantially faster.

        PRECONDITION of the scatter form: **no duplicate indices**. ``Tensor.scatter_`` keeps one
        value per (row, column) where the gather form would add both. ``topk_logits`` cannot
        return duplicates, so this holds for every caller in this code, but hand-built indices
        would silently mis-reduce. ``tests/test_vsv_scatter_matmul.py`` covers that boundary.
        """
        assert matrix is not None, "the shared embedding matrix must be passed in"
        mat = matrix
        probs = probs.to(mat.dtype)

        # Placed above the branch so it covers the scatter and gather forms identically.
        # No-op unless VSV_DEBUG_INDEX_BOUNDS is set.
        check_vsv_index_bounds(indices, probs, mat)

        if indices is None:
            out = probs @ mat
        elif self.scatter_matmul:
            *lead, k = probs.shape
            n = math.prod(lead)
            dense = torch.zeros(n, mat.shape[0], device=mat.device, dtype=mat.dtype)
            dense.scatter_(1, indices.reshape(n, k), probs.reshape(n, k))
            out = (dense @ mat).view(*lead, mat.shape[1])
        else:
            rows = F.embedding(indices, mat)  # (..., k, d_model)
            out = (probs.unsqueeze(-1) * rows).sum(dim=-2)
        return out


_LN2 = math.log(2.0)
# Below this, the top-k support is the whole distribution to numerical resolution: the tail bucket
# is empty and its term must be switched off rather than evaluated. See log1mexp / kd_loss_topk_aggtail.
_TAIL_EPS = 1e-12


def log1mexp(d: torch.Tensor) -> torch.Tensor:
    """``log(1 - exp(-d))`` for ``d >= 0``, evaluated on the accurate side of the branch point.

    TWO BRANCHES, NOT ONE, and the naive form fails exactly where this objective operates.
    ``log1p(-exp(-d))`` loses the whole quantity as ``d -> 0``, because ``exp(-d)`` rounds to 1.0
    and the log takes ``log1p(-1) = -inf``; ``d -> 0`` is the high-coverage limit, i.e. a teacher
    whose top-k captures nearly all the mass. At coverage 0.9999999 the relative error is ~2e-8
    for the two-branch form and ~0.15 for the naive one
    (tests/test_vsv.py::test_log1mexp_two_branch_beats_naive_at_high_coverage).

    ``d`` is clamped away from zero first. ``torch.where`` evaluates BOTH branches, so at d=0 the
    untaken ``log1p`` branch is ``-inf``; that is harmless for the value (where discards it) but
    would poison a gradient, which is one of the two reasons kd_loss_topk_aggtail carries a custom
    backward instead of differentiating through this (see its ``(d)`` note).
    """
    d = d.clamp_min(_TAIL_EPS)
    return torch.where(d <= _LN2, torch.log(-torch.expm1(-d)), torch.log1p(-torch.exp(-d)))


def _full_vocab_lse(logits: torch.Tensor, maxes: torch.Tensor, temperature: float) -> torch.Tensor:
    """Full-vocab LSE for the KD term, in fp32 -- or in float64 when the caller is working there.

    Training uses bf16 logits and fp32 accumulation, which is exactly ``logsumexp_from_max``. The
    float64 branch exists for the gradient tests: ``logsumexp_from_max`` hardcodes ``.float()``, so
    routing float64 through it would truncate the digits the closed-form-vs-autograd comparison
    (test T4) relies on.
    """
    if logits.dtype == torch.float64:
        return torch.logsumexp(logits / temperature, dim=-1)
    return logsumexp_from_max(logits, maxes, temperature)


class _AggTailKL(torch.autograd.Function):
    """Aggregated-tail KL with a closed-form backward. See ``kd_loss_topk_aggtail``."""

    @staticmethod
    @torch.amp.custom_fwd(device_type="cuda")
    def forward(ctx, s, t, idx, teacher_lse, labels, temperature, reduction, stats=None):
        # `s` is ALREADY sliced to (B, T-1, V) by the wrapper, so the zero-padded gradient for the
        # unscored last position is produced by autograd's slice-backward rather than by hand.
        with torch.autocast(device_type=s.device.type, enabled=False):
            # One accumulation dtype for the whole scalar chain: fp32 normally, float64 only
            # when the caller is already there, because a hardcoded .float() here silently
            # truncates the digits the gradient tests are made of.
            acc = torch.float64 if s.dtype == torch.float64 else torch.float32
            zs = s if idx is None else torch.gather(s, -1, idx)  # GATHER BEFORE CAST
            zsf, tf = zs.to(acc), t.to(acc)
            s_max = s.amax(-1, keepdim=True)

            A_t = teacher_lse.to(acc)
            A_s = _full_vocab_lse(s, s_max, temperature).to(acc)
            a_t = torch.logsumexp(tf / temperature, dim=-1)
            a_s = torch.logsumexp(zsf / temperature, dim=-1)

            # d = A - a >= 0 is the log of the mass OUTSIDE the support. The clamp is numerical
            # only: a subset's LSE cannot exceed the whole's.
            d_t = (A_t - a_t).clamp_min(0.0)
            d_s = (A_s - a_s).clamp_min(0.0)
            P, Q = torch.exp(-d_t), torch.exp(-d_s)

            p = (tf / temperature - A_t.unsqueeze(-1)).exp()  # (..., k) full-vocab teacher probs on S
            head = (p * ((tf - zsf) / temperature)).sum(-1) - P * (A_t - A_s)

            # THE k=V NaN TRAP. There, d_t = d_s = 0, so log1mexp(0) = -inf and the term is
            # 0 * (-inf - -inf) = NaN. `where` is the SECOND guard; the clamp inside log1mexp is
            # the first, and both are needed because `where` evaluates its untaken branch.
            empty_tail = d_t <= _TAIL_EPS
            tail = (1.0 - P) * (log1mexp(d_t) - log1mexp(d_s))
            tail = torch.where(empty_tail, torch.zeros_like(tail), tail)

            mask = (labels != -100).to(head.dtype)

            # train/KDMinTailGap. `-d_s` is the log of the student's on-support mass, so a small
            # `d_s` means the student has pushed nearly everything onto the teacher's top-k: the
            # regime where `d = A - a` loses its digits to cancellation and the forward stops
            # moving (flat by 1 - Q ~ 1e-9). The guard on `c` bounds the catastrophic end; no
            # threshold recovers precision that is already gone, so this is monitored rather than
            # clamped harder.
            #
            # Masked, so an ignored position cannot raise a false alarm, and kept as a tensor: an
            # `.item()` here would be a GPU sync per micro-batch.
            if stats is not None:
                valid = mask > 0
                if bool(valid.any()):
                    stats["min_d_s"] = torch.where(valid, d_s, torch.full_like(d_s, float("inf"))).min()
                    # train/KDTeacherCoverage. `P` is the teacher's coverage at the KD support, the
                    # direct readout for `vsv_kd_top_k`. train/VSVTopkCoverage is pinned to the
                    # INPUT support (collator, `coverage_top_k=self.vsv_top_k`), so it stays
                    # constant when only the KD support changes.
                    #
                    # Reported as a masked sum plus its count rather than a mean, so the trainer can
                    # take an exact position-level mean over a batch whose micro-batches hold
                    # different numbers of valid positions. `teacher_coverage` is the micro-batch
                    # mean, which the tests assert against.
                    #
                    # `torch.where`, not `(P * valid).sum()` or `P[valid]`. `A_t - a_t` is
                    # `inf - inf = NaN` at a padded position where the teacher emits -inf logits,
                    # so `P` is not guaranteed finite at ignored positions, and `0 * NaN` is NaN.
                    # `where` selects, so the untaken branch is discarded rather than multiplied
                    # (the same idiom `min_d_s` uses above).
                    # tests/test_vsv.py::test_teacher_coverage_is_immune_to_garbage_at_masked_positions
                    # plants a NaN at an ignored position to check this. `P[valid]` would also be a
                    # masked_select, whose data-dependent output size forces a host sync.
                    #
                    # train/KDTailSaturatedFrac: the fraction of valid positions whose student tail
                    # is saturated. It complements min_d_s: a minimum floors as soon as one position
                    # collapses, while a fraction stays informative across 0..1.
                    #
                    # NaN-safe by construction: `d_s` is not guaranteed finite at ignored positions,
                    # and `<=` returns False on NaN rather than propagating it. Do not rewrite this
                    # comparison as arithmetic.
                    #
                    # Reported as sum + count, like teacher_coverage, for an exact position-level
                    # mean. Both metrics share `n`: they are means over the same mask.
                    n = valid.sum()
                    stats["tail_saturated_sum"] = ((d_s <= _TAIL_EPS) & valid).sum()
                    stats["tail_saturated_n"] = n
                    stats["teacher_coverage_sum"] = torch.where(valid, P, torch.zeros_like(P)).sum()
                    stats["teacher_coverage_n"] = n
                    stats["teacher_coverage"] = stats["teacher_coverage_sum"] / n

            loss = (temperature**2) * ((head + tail) * mask).sum()
            denom = mask.sum().clamp(min=1.0)
            if reduction == "mean":
                loss = loss / denom

            # The off-support gradient coefficient, one scalar per position -- see the class
            # docstring.
            #
            # The guard is symmetric, and must be. `empty_tail` is about the TEACHER, but the coefficient blows up on the STUDENT: as
            # the student pushes its mass onto the teacher's top-k, `1 - Q` underflows to zero,
            # the clamp substitutes _TAIL_EPS, and `c` jumps ~12 orders of magnitude with a sign
            # flip. It stays finite and never NaN, so nothing downstream notices.
            #
            # The magnitude is not the main problem. Once `d_s` is clamped, the forward's
            # `log1mexp(d_s)` is CONSTANT in the student's logits, so the forward has saturated --
            # while an unclamped analytic `c` keeps moving. The Function would then return a
            # gradient that is not the gradient of the value it returned, which is the one risk a
            # custom autograd.Function takes on and the one thing T1-T4 cannot see (they are
            # value-only, or run in float64 far from the clamp).
            #
            # Where the tail is clamped on either side, the tail term contributes NO gradient and
            # the coefficient is exactly the head's `P`. Saturating here rather than zeroing keeps
            # the head's own contribution, which is a real gradient and is bounded by construction.
            # tests/test_vsv.py::test_off_support_gradient_stays_head_only_when_the_student_tail_empties
            # and ::test_backward_matches_finite_differences_of_its_own_forward cover both halves.
            #
            # What this guard does not reach: for `_TAIL_EPS < 1 - Q < ~1e-7` the tail is still
            # "live" here, but `d = A - a` has already lost its significant digits to cancellation
            # (the safe floor is around d ~ 1e-4), so the forward is flat in fp64 while this
            # coefficient still moves:
            #
            #     1 - Q     analytic g_off     finite-difference g_off
            #     8.7e-06   -3.744543e-03      -3.744122e-03   (agree to 1.1e-04)
            #     5.9e-08   -3.744581e-03      -3.687447e-03   (1.6e-02)
            #     4.0e-10   -3.744566e-03       0.0            (forward cannot move)
            #
            # That band is a precision limit, not a guard bug: no threshold placed here fixes it,
            # because the information is already gone from `d_s`. Entering it needs student
            # coverage above ~1 - 1e-7 at k=256 of V=100,352, far above typical teacher coverage
            # (~0.94). The mitigation is to monitor `min(d_s)` (train/KDMinTailGap).
            tail_live = (d_t > _TAIL_EPS) & (d_s > _TAIL_EPS)
            c = P - Q * (1.0 - P) / (1.0 - Q).clamp_min(_TAIL_EPS)
            c = torch.where(tail_live, c, P)

        ctx.save_for_backward(s, idx, p, c, mask, A_s, s_max)
        ctx.temperature = temperature
        ctx.dense = idx is None
        ctx.scale = 1.0 / denom.item() if reduction == "mean" else 1.0
        return loss

    @staticmethod
    @torch.amp.custom_bwd(device_type="cuda")
    def backward(ctx, grad_out):
        s, idx, p, c, mask, A_s, s_max = ctx.saved_tensors
        T = ctx.temperature
        acc = p.dtype  # the forward's accumulation dtype; never hardcode float32 here
        # No T**2 here. The closed forms below are dL/dz for the T^2-SCALED loss already:
        # d(head+tail)/dz = (1/T)(q - p), and T^2 * (1/T) = T, which is the T in `T * (...)`.
        # Multiplying by T^2 again is a silent T^2 error in the gradient that leaves the forward
        # value -- and therefore T1/T2/T3 -- completely untouched. Only T4 sees it.
        scale = grad_out * ctx.scale

        # q = softmax(s / T) over the FULL vocabulary, built in the STUDENT's dtype: the returned
        # gradient must match `s`'s dtype anyway, and this is the one dense allocation on the path.
        # exp((s - m)/T) * exp(m/T - A_s) == exp(s/T - A_s), with the shift computed in fp32 so the
        # bf16 factor only ever holds values in (0, 1].
        shift = torch.exp(s_max.to(acc) / T - A_s.unsqueeze(-1)).to(s.dtype)
        q = (s - s_max).div_(T).exp_().mul_(shift)

        if ctx.dense:
            g = (q.to(acc) - p).mul_(T).to(s.dtype)
        else:
            q_s = q.gather(-1, idx)  # BEFORE q is scaled in place
            g = q.mul_((T * c).unsqueeze(-1).to(q.dtype))  # off-support: T * q_u * c
            g.scatter_(-1, idx, (T * (q_s.to(acc) - p)).to(g.dtype))  # on-support: T * (q_u - p_u)

        g.mul_(mask.unsqueeze(-1).to(g.dtype)).mul_(scale.to(g.dtype) if torch.is_tensor(scale) else scale)
        return g, None, None, None, None, None, None, None


def kd_loss_topk_aggtail(
    student_logits: torch.Tensor,
    teacher_topk_logits: torch.Tensor,
    teacher_topk_indices: Optional[torch.Tensor],
    teacher_lse: torch.Tensor,
    labels: torch.Tensor,
    temperature: float,
    reduction: str = "sum",
    stats: Optional[dict] = None,
) -> torch.Tensor:
    """T^2 * KL(teacher || student) on the partition ``{{v} : v in S} u {S^c}`` -- the AGGREGATED TAIL.

    Every top-k token keeps its own cell; the entire tail collapses into one bucket carrying mass
    ``1 - P``. Both sides are full-vocab softmaxes at ``temperature``; nothing is renormalized over
    the support.

        head = (1/T) * sum_{v in S} p_v * (z_t,v - z_s,v)  -  P * (A_t - A_s)
        tail = (1 - P) * ( log1mexp(d_t) - log1mexp(d_s) )
        L    = T^2 * (head + tail)

    with ``A`` the full-vocab LSE, ``a`` the LSE over the k selected values, ``d = A - a >= 0``,
    ``P = exp(-d_t)`` and ``Q = exp(-d_s)``. **No (B, T, V) tensor is built in the forward.**

    WHY THIS AND NOT A PLAIN TRUNCATION. Dropping the tail term gives an objective whose gradient
    off-support is ``T * q_u * P`` -- strictly positive on all ~99k tokens the teacher's top-k
    missed, i.e. a standing pressure to sharpen the student. The aggregated form's off-support gradient is ``T * q_u * c`` with

        c = P - Q * (1 - P) / (1 - Q)   <   P        (because Q < P while the student is flatter)

    so it pushes strictly less hard, and its minimiser matches the teacher exactly (``p_t`` on S,
    ``1 - P`` off it) instead of annihilating the tail. It is also a proper KL on a coarsening, so
    by the data-processing inequality it is a genuine lower bound on the dense KL and is monotone
    non-decreasing in k, which makes results at different k comparable.

    Tests: tests/test_vsv.py T1-T4. **T1 (k=V equals dense KL) passes on the plain truncated form
    too** -- T2 (<= dense) and T3 (monotone in k) are the discriminating ones.

    Args:
        student_logits: (B, T, V). Sliced to ``[..., :-1, :]`` here.
        teacher_topk_logits: (B, T, k) RAW teacher top-k values (or (B, T, V) when dense).
        teacher_topk_indices: (B, T, k) vocab indices, or None for the dense support.
        teacher_lse: (B, T) float32 -- the teacher's FULL-VOCAB logsumexp AT ``temperature``.
            From ``batch["vsv_kd_logsumexp"]``, or ``batch["vsv_logsumexp"]`` when T == 1.
        labels: (B, T-1); -100 marks positions excluded from both the loss and its gradient.
        temperature: Hinton T. The T^2 factor is derived for a proper softmax KL, which this is.
        reduction: "sum" (caller normalizes by tokens, as CE does) or "mean".
        stats: optional dict; when given, receives ``teacher_coverage`` (the masked mean of ``P``,
            the teacher's mass captured by THIS k -- logged as ``train/KDTeacherCoverage``), its
            ``teacher_coverage_sum``/``teacher_coverage_n`` parts for an exact batch-level mean,
            and ``min_d_s`` -- the masked minimum of
            ``d_s = A_s - a_s`` as a 0-dim TENSOR (not a float: ``.item()`` here would be a GPU
            sync per micro-batch). The trainer logs it as ``train/KDMinTailGap``. Opt-in, so runs
            that do not log it pay nothing.

    A CUSTOM autograd.Function, for two independent reasons. (1) Memory: a naive graph retains the
    full-vocab LSE's input (10.7 GB bf16 at mb=52, 21.4 GB if upcast first), where saving
    only ``s``, ``A_s`` and the (B, T) scalars retains nothing that is not already alive. (2)
    Correctness structure: computing ``c`` in the forward keeps ``log1mexp``'s branch discontinuity
    and its ``0 * inf`` structurally out of the backward graph rather than merely guarded inside it.
    """
    if reduction not in ("sum", "mean"):
        raise ValueError(f"reduction must be 'sum' or 'mean', got {reduction!r}")
    s = student_logits[..., :-1, :]
    t = teacher_topk_logits[..., :-1, :]
    idx = None if teacher_topk_indices is None else teacher_topk_indices[..., :-1, :]
    return _AggTailKL.apply(s, t, idx, teacher_lse[..., :-1], labels, temperature, reduction, stats)


# =====================================================================================
# CACHED TEACHER SIGNAL: emulate a precomputed, quantised top-k cache while the teacher runs live
# =====================================================================================
# These functions make a live run consume exactly the object a stored top-k cache would hold, so the
# training cost of each storage format can be measured. Applied to the collator's (and the eval path's) teacher top-k BEFORE anything
# downstream sees it, so the VSV input, the KD target and train/VSVTopkCoverage all see the cached
# object: `quantise_topk_logits` snaps the log-ratio to the top-1 to a fixed codebook (16 levels =
# "int4", 256 = "8-bit"); the top-1 logit is kept exact (the cache's anchor).


def load_topk_codebook(path: str, levels: int) -> torch.Tensor:
    """Load an ascending fp32 codebook of dequantised log-ratios (nats below the top-1); level 0 = 0."""
    import numpy as np

    cb = torch.as_tensor(np.load(path), dtype=torch.float32).reshape(-1)
    if cb.numel() != levels:
        raise ValueError(f"codebook {path!r} has {cb.numel()} levels, expected vsv_quant_levels={levels}")
    if cb[0].item() != 0.0 or not bool((cb[1:] > cb[:-1]).all()):
        raise ValueError(f"codebook {path!r} must be strictly ascending and start at 0.0")
    return cb


def quantise_topk_logits(vals: torch.Tensor, codebook: torch.Tensor) -> torch.Tensor:
    """Snap ``vals`` (..., k), descending raw logits, to ``top1 - codebook[level(top1 - val)]``."""
    v = vals.float()
    r = v[..., :1] - v
    cb = codebook.to(v.device, torch.float32)
    mids = 0.5 * (cb[1:] + cb[:-1])
    lev = torch.bucketize(r, mids)
    return (v[..., :1] - cb[lev]).to(vals.dtype)


def rescale_head_mass(vals: torch.Tensor, quant: torch.Tensor, lse_all: torch.Tensor) -> torch.Tensor:
    """Shift ``quant[..., 1:]`` so the KEPT head mass equals the original's.

    A codebook on the log-ratio does not preserve mass: at k=1024 a 16-level codebook can dequantise
    the head to 0.99-1.00 of the vocabulary where the true head holds ~0.98, and a head mass >= 1 makes
    the aggregated-tail KD's ``log1mexp`` NaN. A cache stores the anchor exactly and can store the
    head mass P exactly too (one more fp16 per token), so the consumer rescales the non-anchor
    entries to it: ``p_i <- p_i * (P - p_0) / sum_{i>=1} p_i``. The top-1 is untouched.
    """
    v = vals.float()
    q = quant.float()
    lse = lse_all.float().unsqueeze(-1)
    p_true = torch.exp(v - lse)
    p_q = torch.exp(q - lse)
    rest_true = p_true[..., 1:].sum(-1)
    rest_q = p_q[..., 1:].sum(-1)
    ok = (rest_true > 0) & (rest_q > 0)
    scale = torch.where(ok, rest_true / rest_q.clamp_min(1e-38), torch.ones_like(rest_true))
    out = q.clone()
    out[..., 1:] = out[..., 1:] + torch.log(scale).unsqueeze(-1)
    return out.to(quant.dtype)


def apply_cached_teacher_signal(
    vals: torch.Tensor,
    lse_all: Optional[torch.Tensor] = None,
    codebook: Optional[torch.Tensor] = None,
    preserve_head_mass: bool = True,
) -> torch.Tensor:
    """The cached object. Off (no codebook) returns ``vals`` itself.

    With a codebook AND the full-vocab logsumexp, the head mass is restored to the true one
    (``rescale_head_mass``) -- the cache is assumed to store P; without the logsumexp the
    dequantised mass is left as the codebook makes it (and the KD term is off in that case anyway,
    since the trainer only emits the logsumexp for runs that use it).
    """
    out = vals
    if codebook is not None:
        out = quantise_topk_logits(out, codebook)
        if preserve_head_mass and lse_all is not None:
            out = rescale_head_mass(vals, out, lse_all)
    return out


def topk_coverage_per_sequence(vals: torch.Tensor, lse_all: torch.Tensor, top_k: int) -> torch.Tensor:
    """(B,) mean over positions of the head mass exp(LSE_K(vals[..., :top_k]) - LSE_all), T = 1."""
    k = top_k if top_k > 0 else vals.shape[-1]
    lse_k = torch.logsumexp(vals[..., :k].float(), dim=-1)
    return torch.exp(lse_k - lse_all.float()).mean(dim=-1)
