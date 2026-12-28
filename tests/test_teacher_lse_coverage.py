"""Tests for the teacher's full-vocab logsumexp and the exact top-k coverage derived from it.

The naive top-k coverage diagnostic is a full-vocab softmax:

    probs = F.softmax(logits, dim=-1, dtype=torch.float32)
    cov   = probs.gather(-1, idx).sum(-1).mean(-1)

which writes a whole (chunk, T, V) tensor before gathering k of its columns. `extract_topk_logits`
instead derives it from the identity

    coverage = sum_{i in K} softmax(l)_i = exp(LSE_K - LSE_all)

which writes only (chunk, T), is EXACT at every chunk, and hands back the full-vocab LSE that
the truncated-FKL KD term needs.

Three things are pinned here, in the order they matter:

  1. ``test_coverage_identity_matches_softmax_reference`` -- the identity really is the same
     number as the softmax it replaces, at several k and both selection dtypes.
  2. ``test_logsumexp_from_max_beats_eager_logsumexp_on_bf16`` -- WHY the hand-written helper
     exists. Eager ``torch.logsumexp`` on a bf16 input returns bf16 and accumulates in bf16;
     over a 100k-wide vocabulary that is worth ~0.02 nats, comparable to the differences between
     model variants. This test asserts the eager error is LARGE and
     ours is small, so the reason the helper is not a one-liner is documented by a failing
     assertion if anyone "simplifies" it.
  3. ``test_lse_shape_dtype_and_split_batch`` -- the returned (B, T) fp32 tensor is what the
     collator emits as ``batch["vsv_logsumexp"]``, and it must survive ``Trainer.split_batch``
     unchanged. Checked against the REAL ``split_batch``, not a reimplementation of it.
"""

from types import SimpleNamespace

import torch
import torch.nn.functional as F


from olmo.config import ModelConfig
from olmo.model import OLMo
from olmo.teacher_model import TeacherModelManager
from olmo.vsv import logsumexp_from_max


def _model_config(vocab: int = 512) -> ModelConfig:
    return ModelConfig(
        d_model=64,
        n_heads=4,
        n_layers=2,
        mlp_hidden_size=128,
        vocab_size=vocab,
        embedding_size=vocab,
        max_sequence_length=32,
        eos_token_id=0,
        rope=True,
        weight_tying=True,
        init_device="cpu",
    )


def _teacher(bf16: bool = True):
    """A tiny frozen OLMo injected into the TeacherModelManager singleton (as in test_vsv_remedies)."""
    TeacherModelManager.reset()
    mgr = TeacherModelManager()
    mcfg = _model_config()
    m = OLMo(mcfg, init_params=True).eval()
    if bf16:
        m = m.to(torch.bfloat16)
    for p in m.parameters():
        p.requires_grad = False
    mgr._teacher_model = m
    mgr._is_olmo_native = True
    mgr._device = "cpu"
    return mgr, mcfg


# ------------------------------------------------------------------------------------------
# 1. The identity is the same number as the softmax it replaces
# ------------------------------------------------------------------------------------------
def test_coverage_identity_matches_softmax_reference():
    mgr, mcfg = _teacher()
    ids = torch.randint(0, mcfg.vocab_size, (6, 11))

    # The reference: the full-vocab softmax computation, run on the same teacher logits.
    full = mgr._teacher_model(ids, use_cache=False).logits.float()

    for k in (1, 4, 32, 256):
        _, ref_idx = torch.topk(full, k, dim=-1)
        ref_cov = F.softmax(full, dim=-1).gather(-1, ref_idx).sum(-1).mean(-1)

        for select_in_bf16 in (False, True):
            _, idx, cov = mgr.extract_topk_logits(ids, top_k=k, microbatch_size=2, select_in_bf16=select_in_bf16)
            assert cov.shape == (6,), f"coverage must stay (B,), got {tuple(cov.shape)}"
            # The coverage must be measured on the SAME support as the reference, or a matching
            # number would be a coincidence rather than the identity holding. Only asserted for
            # fp32 selection: the bf16 top-k may legitimately reorder EXACT ties at rank k
            # (tests/test_vsv_remedies.py owns that boundary).
            if not select_in_bf16:
                assert torch.equal(idx, ref_idx), f"k={k}: coverage measured on a different support"
            err = (cov - ref_cov).abs().max().item()
            assert err < 1e-4, f"k={k} select_in_bf16={select_in_bf16}: coverage off by {err:.3e}"
            assert (cov > 0).all() and (cov <= 1.0 + 1e-5).all(), "coverage must lie in (0, 1]"
        print(f"       k={k:>3}: max |identity - softmax reference| = {err:.3e}")

    # k >= V is the dense path: the top-k IS the whole vocabulary, so coverage is exactly 1.
    _, didx, dcov = mgr.extract_topk_logits(ids, top_k=-1, microbatch_size=2)
    assert didx is None and torch.allclose(dcov, torch.ones(6))
    print("[OK] coverage == exp(LSE_k - LSE_all) matches the full-vocab softmax at every k")
    TeacherModelManager.reset()


def test_coverage_is_exact_in_every_chunk():
    """Coverage is exact per chunk; the identity is cheap enough not to estimate it.

    The tell is chunk-invariance: coverage must be identical whether the batch is processed in
    one chunk or three, for EVERY coverage_mode. A first-chunk estimate would fail this by
    construction (rows 2+ would carry chunk 0's mean).
    """
    mgr, mcfg = _teacher()
    ids = torch.randint(0, mcfg.vocab_size, (6, 9))

    whole = mgr.extract_topk_logits(ids, top_k=8, microbatch_size=64)[2]
    for mode in ("all", "first_chunk"):
        chunked = mgr.extract_topk_logits(ids, top_k=8, microbatch_size=2, coverage_mode=mode)[2]
        assert torch.allclose(chunked, whole, atol=1e-6), (
            f"coverage_mode={mode!r} is not chunk-invariant -- it is still an estimate"
        )
    assert mgr.extract_topk_logits(ids, top_k=8, coverage_mode="off")[2] is None
    print("[OK] coverage is exact and chunk-invariant in every mode ('first_chunk' is now a no-op alias)")
    TeacherModelManager.reset()


# ------------------------------------------------------------------------------------------
# 2. WHY the helper is hand-written: eager torch.logsumexp is unusable on bf16
# ------------------------------------------------------------------------------------------
def test_logsumexp_from_max_beats_eager_logsumexp_on_bf16():
    """Eager `torch.logsumexp` on bf16 input returns bf16 and accumulates in bf16.

    At a realistic vocabulary width that error is on the order of the effects being measured. `logsumexp_from_max` subtracts the max (which `torch.topk` already
    computed), does the exp/sum/log in fp32, and returns fp32.

    RUNS UNDER no_grad, and that is not incidental: `logsumexp_from_max` asserts grad is disabled,
    because a grad-enabled caller compiles a second dynamo variant that can first-compile after a
    backward and hit an FSDP bf16/fp32 grad-dtype error. Every training
    caller is already inside `@torch.no_grad()` or an `autograd.Function.forward`, so exercising it
    that way here keeps the test faithful to how it is actually called.
    """
    torch.manual_seed(7)
    V = 100352  # the real vocabulary
    x = (torch.randn(2, 8, V) * 3.0).to(torch.bfloat16)

    ref = x.double().logsumexp(-1)  # ground truth
    eager = x.logsumexp(-1)
    with torch.no_grad():
        ours = logsumexp_from_max(x, x.amax(-1, keepdim=True), 1.0)

    eager_err = (eager.double() - ref).abs().max().item()
    our_err = (ours.double() - ref).abs().max().item()
    print(f"       eager torch.logsumexp(bf16) max error : {eager_err:.5f} nats")
    print(f"       logsumexp_from_max          max error : {our_err:.3e} nats")

    assert eager.dtype == torch.bfloat16, "premise changed: eager logsumexp no longer returns bf16"
    assert ours.dtype == torch.float32, "the helper must return fp32"
    assert eager_err > 5e-3, (
        f"premise changed: eager bf16 logsumexp is now accurate ({eager_err:.3e}); "
        "if torch fixed this, the helper may be simplifiable -- re-measure before doing so"
    )
    assert our_err < 1e-3, f"logsumexp_from_max is inaccurate: {our_err:.3e}"
    assert our_err < eager_err / 10, "the helper must be at least 10x more accurate than eager bf16"

    # The max may be supplied from topk's already-sorted first column; same answer either way.
    top1 = torch.topk(x, 4, dim=-1).values[..., 0:1]
    with torch.no_grad():
        assert torch.equal(ours, logsumexp_from_max(x, top1, 1.0)), "topk's max must give the same LSE"

        # Temperature is an ARGUMENT so no `logits / T` is ever materialized outside the kernel.
        for T in (2.0, 0.5):
            want = (x.double() / T).logsumexp(-1)
            got = logsumexp_from_max(x, x.amax(-1, keepdim=True), T)
            assert (got.double() - want).abs().max().item() < 1e-3, f"temperature {T} path is wrong"
    print("[OK] logsumexp_from_max: fp32, accurate, max-agnostic, temperature-parameterized")


# ------------------------------------------------------------------------------------------
# 3. The returned LSE: shape, dtype, opt-in, and it survives split_batch
# ------------------------------------------------------------------------------------------
def test_lse_shape_dtype_and_split_batch():
    from olmo.train import Trainer

    mgr, mcfg = _teacher()
    B, T = 6, 11
    ids = torch.randint(0, mcfg.vocab_size, (B, T))

    # Opt-in: the 3-tuple is unchanged for every existing caller.
    assert len(mgr.extract_topk_logits(ids, top_k=8, microbatch_size=2)) == 3

    vals, idx, cov, lse = mgr.extract_topk_logits(ids, top_k=8, microbatch_size=2, return_lse=True)
    assert lse.shape == (B, T), f"LSE must be per-position (B, T), got {tuple(lse.shape)}"
    assert lse.dtype == torch.float32, f"LSE must be fp32, got {lse.dtype}"
    # Asking for the LSE must not disturb the first three returns -- coverage above all, since it
    # is computed from the same LSE and a shape change there breaks split_batch.
    assert cov.shape == (B,), f"coverage changed shape under return_lse=True: {tuple(cov.shape)}"
    assert vals.shape == (B, T, 8) and idx.shape == (B, T, 8)

    # It is the real full-vocab LSE of the teacher's logits.
    full = mgr._teacher_model(ids, use_cache=False).logits.float()
    assert (lse - full.double().logsumexp(-1).float()).abs().max().item() < 1e-3

    # ...and it is chunk-invariant, i.e. genuinely per-position and not a per-chunk statistic.
    lse_whole = mgr.extract_topk_logits(ids, top_k=8, microbatch_size=64, return_lse=True)[3]
    assert torch.allclose(lse, lse_whole, atol=1e-5), "LSE is not chunk-invariant"

    # Trainer.split_batch slices dim 0 of every tensor -- verified against the real method, which
    # needs nothing from `self` but cfg.device_train_microbatch_size.
    batch = {"input_ids": ids, "vsv_logits": vals, "vsv_indices": idx, "vsv_logsumexp": lse}
    fake = SimpleNamespace(cfg=SimpleNamespace(device_train_microbatch_size=2))
    micro = Trainer.split_batch(fake, batch)
    assert len(micro) == 3, f"expected 3 microbatches of 2, got {len(micro)}"
    for i, mb in enumerate(micro):
        assert mb["vsv_logsumexp"].shape == (2, T), (
            f"microbatch {i} LSE has shape {tuple(mb['vsv_logsumexp'].shape)}"
        )
        assert torch.equal(mb["vsv_logsumexp"], lse[2 * i : 2 * i + 2])
        assert mb["vsv_logsumexp"].shape[0] == mb["input_ids"].shape[0], "LSE rows must track input_ids rows"
    print("[OK] LSE is (B, T) fp32, opt-in, chunk-invariant, and slices correctly in split_batch")
    TeacherModelManager.reset()


def test_collator_emits_vsv_logsumexp():
    """The collator plumbs it as batch['vsv_logsumexp'], and only when asked for."""
    from olmo.data.state_vector_collator import StateVectorDataCollator

    mgr, mcfg = _teacher()
    B, T = 4, 9

    def _make(**kw):
        c = StateVectorDataCollator(
            pad_direction="right",
            pad_token_id=0,
            vsv_top_k=8,
            teacher_topk_microbatch_size=2,
            **kw,
        )
        c._teacher_manager = mgr
        c._teacher_initialized = True
        return c

    items = [{"input_ids": torch.randint(0, mcfg.vocab_size, (T,))} for _ in range(B)]

    off = _make()(list(items))
    assert "vsv_logsumexp" not in off, "the LSE must not appear unless requested (non-KD arms pay nothing)"

    on = _make(vsv_return_logsumexp=True)(list(items))
    assert "vsv_logsumexp" in on, "collator did not emit vsv_logsumexp"
    assert on["vsv_logsumexp"].shape == (B, T) and on["vsv_logsumexp"].dtype == torch.float32
    assert torch.equal(on["vsv_logits"], off["vsv_logits"]), "requesting the LSE changed the VSV input"
    print("[OK] collator: batch['vsv_logsumexp'] is (B, T) fp32 and strictly opt-in")
    TeacherModelManager.reset()


def test_collator_two_supports_one_selection_and_the_kd_lse():
    """One teacher topk at max(input, KD), coverage pinned to the INPUT support, and a
    second LSE only when the KD temperature differs from 1.

    The three properties that keep a wide-KD run interpretable: widening the KD support must not change
    what the VSV INPUT sees (the model slices the front off), must not change what
    train/VSVTopkCoverage reports (or the diagnostic silently changes meaning on the run that
    widens it), and must not cost a second teacher forward.
    """
    from olmo.data.state_vector_collator import StateVectorDataCollator

    mgr, mcfg = _teacher()
    B, T = 4, 9

    def _make(**kw):
        c = StateVectorDataCollator(
            pad_direction="right",
            pad_token_id=0,
            vsv_top_k=8,
            teacher_topk_microbatch_size=2,
            **kw,
        )
        c._teacher_manager = mgr
        c._teacher_initialized = True
        return c

    items = [{"input_ids": torch.randint(0, mcfg.vocab_size, (T,))} for _ in range(B)]

    narrow = _make(vsv_return_logsumexp=True)(list(items))
    wide = _make(vsv_return_logsumexp=True, vsv_kd_top_k=32)(list(items))

    # ONE selection, at the wider support.
    assert narrow["vsv_logits"].shape[-1] == 8
    assert wide["vsv_logits"].shape[-1] == 32, "the KD support must widen the single selection"
    # THE VSV INPUT IS THE FRONT OF IT -- and the invariant is the VALUES, not the indices.
    # torch.topk's tie-break is k-dependent, so slicing top-8 out of top-32 can return a different
    # vocab id than a direct top-8 wherever two logits are exactly equal at the boundary. On this
    # toy that happens in 17 of 288 slots and the retained values are BIT-IDENTICAL (max |dv| = 0),
    # which is the whole of the effect: identical weights, permuted rows. Training sees it at
    # scale because select_in_bf16 quantizes the top-256 hard enough that only ~148 of 256 values
    # are distinct.
    front_v = wide["vsv_logits"][..., :8]
    front_i = wide["vsv_indices"][..., :8]
    assert torch.equal(front_v, narrow["vsv_logits"]), (
        "the front of the wide selection carries different VALUES than a direct narrow selection"
    )
    tied = front_i != narrow["vsv_indices"]
    if tied.any():
        assert torch.equal(front_v[tied], narrow["vsv_logits"][tied]), (
            "indices differ where the values do NOT tie -- that is a real support change, not a tie permutation"
        )
    # COVERAGE STAYS ON THE INPUT SUPPORT. Without coverage_top_k this reads coverage@32 and the
    # metric quietly changes meaning on exactly the run that widens k.
    assert torch.allclose(wide["vsv_topk_coverage"], narrow["vsv_topk_coverage"], atol=1e-6), (
        "train/VSVTopkCoverage followed the KD support instead of the input support"
    )
    # The full-vocab LSE cannot depend on either k.
    assert torch.allclose(wide["vsv_logsumexp"], narrow["vsv_logsumexp"], atol=1e-6)

    # The second LSE is emitted only when the KD temperature differs from 1, and it really is a
    # different quantity -- P = exp(-d) is strongly temperature-dependent.
    assert "vsv_kd_logsumexp" not in narrow, "T=1 must reuse the T=1 tensor, not duplicate it"
    hot = _make(vsv_return_logsumexp=True, vsv_kd_lse_temperature=2.0)(list(items))
    assert "vsv_kd_logsumexp" in hot, "no second LSE at kd_temperature != 1"
    assert hot["vsv_kd_logsumexp"].shape == (B, T) and hot["vsv_kd_logsumexp"].dtype == torch.float32
    assert not torch.allclose(hot["vsv_kd_logsumexp"], hot["vsv_logsumexp"], atol=1e-3), (
        "the T=2 LSE equals the T=1 one -- the temperature never reached the reduction"
    )
    ref = torch.logsumexp(mgr.extract_logits(torch.stack([i["input_ids"] for i in items])).double() / 2.0, -1)
    assert (hot["vsv_kd_logsumexp"].double() - ref).abs().max().item() < 1e-3
    print("[OK] collator: one selection at max(input, KD), coverage pinned to input, kd LSE at its own T")
    TeacherModelManager.reset()


def test_kd_top_k_sentinels_resolve_to_the_input_support():
    """The "<= 0 means same as vsv_top_k" sentinel branch.

    Both sentinels must produce a batch that is
    BIT-IDENTICAL to naming the value, since the KD loss is a pure function of that batch.
    """
    from olmo.data.state_vector_collator import StateVectorDataCollator

    mgr, mcfg = _teacher()
    B, T, K = 4, 9, 8

    def _batch(**kw):
        c = StateVectorDataCollator(
            pad_direction="right",
            pad_token_id=0,
            vsv_top_k=K,
            teacher_topk_microbatch_size=2,
            vsv_return_logsumexp=True,
            **kw,
        )
        c._teacher_manager = mgr
        c._teacher_initialized = True
        torch.manual_seed(3)
        items = [{"input_ids": torch.randint(0, mcfg.vocab_size, (T,))} for _ in range(B)]
        return c(items)

    explicit = _batch(vsv_kd_top_k=K)
    for sentinel in (-1, 0):
        got = _batch(vsv_kd_top_k=sentinel)
        for key in ("vsv_logits", "vsv_indices", "vsv_logsumexp", "vsv_topk_coverage"):
            assert torch.equal(got[key], explicit[key]), (
                f"vsv_kd_top_k={sentinel} did not resolve to vsv_top_k: {key} differs"
            )
        assert "vsv_kd_logsumexp" not in got
    default = _batch()  # the field default is -1, i.e. the same sentinel
    assert torch.equal(default["vsv_logits"], explicit["vsv_logits"])
    print("[OK] collator: vsv_kd_top_k in {-1, 0, default} is bit-identical to naming vsv_top_k")
    TeacherModelManager.reset()


def main():
    test_coverage_identity_matches_softmax_reference()
    test_coverage_is_exact_in_every_chunk()
    test_logsumexp_from_max_beats_eager_logsumexp_on_bf16()
    test_lse_shape_dtype_and_split_batch()
    test_collator_emits_vsv_logsumexp()
    test_collator_two_supports_one_selection_and_the_kd_lse()
    test_kd_top_k_sentinels_resolve_to_the_input_support()
    print("\nAll teacher LSE / coverage tests passed.")


if __name__ == "__main__":
    main()
