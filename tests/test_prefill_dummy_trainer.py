"""Trainer-level tests for prefill-dummy augmentation and multi-pass refinement.

Same harness style as ``test_vsv_trainer.py``: a bare object with borrowed
``StateVectorTrainer`` methods, so no optimizer or FSDP scaffolding is needed.

What these pin, in order of what they would have cost:

  * the p=0 path is byte-identical to the trainer without augmentation (a drift here
    invalidates every comparison against a run without it);
  * the augmentation actually reaches the model (the failure mode with no symptom -- a clean
    run that answers a different question);
  * the multi-pass loss variants differ from each other in the intended way.
"""

from types import MethodType, SimpleNamespace

import pytest
import torch


from olmo.config import ModelConfig
from olmo.state_vector_model import StateVectorConfig, StateVectorOLMo
from olmo.state_vector_trainer import StateVectorTrainer
from olmo.train import cross_entropy_loss
from olmo.vsv import topk_logits

B, T, V = 4, 12, 128


def _model(**scfg_kwargs):
    torch.manual_seed(0)
    mcfg = ModelConfig(
        d_model=64,
        n_heads=4,
        n_layers=2,
        mlp_hidden_size=128,
        vocab_size=V,
        embedding_size=V,
        max_sequence_length=32,
        eos_token_id=0,
        pad_token_id=1,
        rope=True,
        weight_tying=False,
        init_device="cpu",
        flash_attention=False,
    )
    base = dict(state_source="teacher_probs", vsv_top_k=8, vsv_kd_lambda=0.0)
    base.update(scfg_kwargs)
    scfg = StateVectorConfig(**base)
    return StateVectorOLMo(mcfg, scfg), scfg


def _fake_trainer(model, scfg, global_step=1000, seed=6198):
    ft = SimpleNamespace()
    ft.state_config = scfg
    ft.dist_model = model
    ft.model = model
    ft.loss_fn = cross_entropy_loss
    ft.get_labels = lambda batch: batch["input_ids"].clone()[..., 1:].contiguous()
    ft._is_vsv = True
    ft.global_step = global_step
    ft.cfg = SimpleNamespace(seed=seed, softmax_auxiliary_loss=False)
    # Stands in for Trainer.z_loss_multiplier (a property, so it cannot be borrowed onto a
    # SimpleNamespace). 1e-5 is what every config in the repo asks for.
    ft.z_loss_multiplier = 1e-5
    ft._last_dummy_stats = {"prob": 0.0, "frac": 0.0, "passes": 1.0, "kmax_frac": 1.0}
    ft._kd_min_tail_gap = None
    ft._kd_coverage_sum = ft._kd_coverage_n = None
    ft._kd_tail_sat_sum = ft._kd_tail_sat_n = None
    # Per-step accumulators. The real trainer resets these at the top of every train_step; a fake
    # that never calls train_step has to start them itself or _vsv_model_forward's soft branch
    # would touch an attribute that does not exist.
    for name in (
        "_vsv_model_forward",
        "state_vector_model_forward",
        "_sample_dummy_mask",
        "_kd_select_k",
        "train_micro_batch",
    ):
        setattr(ft, name, MethodType(getattr(StateVectorTrainer, name), ft))
    return ft


def _batch(scfg):
    torch.manual_seed(1)
    input_ids = torch.randint(2, V, (B, T))
    vals, idx = topk_logits(torch.randn(B, T, V), scfg.vsv_top_k)
    return {"input_ids": input_ids, "vsv_logits": vals, "vsv_indices": idx}


# --- the no-op guarantee -------------------------------------------------------------------


def test_disabled_augmentation_leaves_the_loss_untouched():
    """With the augmentation off the loss must be exactly the unaugmented loss."""
    model_a, scfg_a = _model()
    model_b, scfg_b = _model(vsv_dummy_enable=True, vsv_dummy_prob=0.0)
    model_a.eval()
    model_b.eval()
    batch = _batch(scfg_a)

    ce_a, *_ = _fake_trainer(model_a, scfg_a).state_vector_model_forward(batch, loss_reduction="sum")
    ce_b, *_ = _fake_trainer(model_b, scfg_b).state_vector_model_forward(batch, loss_reduction="sum")
    # p=0 draws an all-False mask, which is a different code path but must agree bit for bit.
    assert torch.equal(ce_a, ce_b), f"{ce_a.item()} != {ce_b.item()}"


# --- the augmentation reaches the model ----------------------------------------------------


def test_augmentation_changes_the_loss():
    model, scfg = _model(vsv_dummy_enable=True, vsv_dummy_prob=1.0)
    model.eval()
    batch = _batch(scfg)

    ft_off = _fake_trainer(model, StateVectorConfig(state_source="teacher_probs", vsv_top_k=8))
    ce_off, *_ = ft_off.state_vector_model_forward(batch, loss_reduction="sum")

    ft_on = _fake_trainer(model, scfg)
    ce_on, *_ = ft_on.state_vector_model_forward(batch, loss_reduction="sum")

    assert not torch.isclose(ce_off, ce_on), "dummy mask did not reach the model"
    assert ft_on._last_dummy_stats["frac"] > 0.0
    assert torch.isfinite(ce_on)


def test_sampled_mask_is_a_prefix_and_spares_position_zero():
    model, scfg = _model(vsv_dummy_enable=True, vsv_dummy_prob=1.0)
    ft = _fake_trainer(model, scfg)
    mask, n_passes = ft._sample_dummy_mask(_batch(scfg))
    assert n_passes == 1
    assert not mask[:, 0].any(), "position 0 must keep init_state"
    for row in mask:
        # A prefix mask never has a False before a True (position 0 aside).
        idx = row[1:].nonzero().flatten()
        if idx.numel():
            assert torch.equal(idx, torch.arange(idx.numel())), f"not a prefix: {row.tolist()}"


def test_sampling_is_reproducible_for_a_given_step_and_seed():
    model, scfg = _model(vsv_dummy_enable=True, vsv_dummy_prob=0.5)
    batch = _batch(scfg)
    m1, p1 = _fake_trainer(model, scfg, global_step=77)._sample_dummy_mask(batch)
    m2, p2 = _fake_trainer(model, scfg, global_step=77)._sample_dummy_mask(batch)
    m3, _ = _fake_trainer(model, scfg, global_step=78)._sample_dummy_mask(batch)
    assert torch.equal(m1, m2) and p1 == p2, "same (seed, step) must reproduce the same masks"
    assert not torch.equal(m1, m3), "different steps must draw different masks"


def test_kmax_frac_bounds_the_prefix():
    """MuteBench: robustness stops at the largest withholding seen, so this bound is load-bearing."""
    model, scfg = _model(vsv_dummy_enable=True, vsv_dummy_prob=1.0, vsv_dummy_kmax_frac=0.25)
    ft = _fake_trainer(model, scfg)
    for step in range(30):
        ft.global_step = step
        mask, _ = ft._sample_dummy_mask(_batch(scfg))
        assert int(mask.sum(dim=1).max()) <= max(1, round(0.25 * T))


# --- multi-pass refinement -----------------------------------------------------------------


def _forward_with_passes():
    model, scfg = _model(
        vsv_dummy_enable=True,
        vsv_dummy_prob=1.0,
        vsv_dummy_pass_probs="0,0,1",  # force exactly 3 passes, deterministically
    )
    model.eval()
    ft = _fake_trainer(model, scfg)
    batch = _batch(scfg)
    ce, z, kd, logits = ft.state_vector_model_forward(batch, loss_reduction="sum")
    return ft, ce, logits


def test_multipass_runs_the_requested_number_of_passes():
    ft, ce, logits = _forward_with_passes()
    assert ft._last_dummy_stats["passes"] == 3.0
    assert torch.isfinite(ce) and ce > 0
    assert logits.shape == (B, T, V)


def test_pass_probs_must_be_a_distribution():
    import pytest

    model, scfg = _model(vsv_dummy_enable=True, vsv_dummy_prob=0.5, vsv_dummy_pass_probs="0,0,0")
    ft = _fake_trainer(model, scfg)
    with pytest.raises(ValueError, match="not a distribution"):
        ft._sample_dummy_mask(_batch(scfg))


# --- independence across the micro-batches of one optimizer step ---------------------------


def _wide_batch(scfg, batch_size=64):
    """A wider batch than _batch(): for "these two draws differ" to mean anything, an accidental
    collision has to be negligible, and B=4 rows over T=12 positions is a small enough space that
    it is not."""
    torch.manual_seed(3)
    input_ids = torch.randint(2, V, (batch_size, T))
    vals, idx = topk_logits(torch.randn(batch_size, T, V), scfg.vsv_top_k)
    return {"input_ids": input_ids, "vsv_logits": vals, "vsv_indices": idx}


def test_micro_batches_of_one_step_draw_different_masks():
    """Seeding on the OPTIMIZER step alone would give every micro-batch of an accumulation step
    the same masks and the same pass count -- correct marginals, accum-fold fewer draws."""
    model, scfg = _model(vsv_dummy_enable=True, vsv_dummy_prob=0.5)
    ft = _fake_trainer(model, scfg, global_step=77)
    batch = _wide_batch(scfg)
    masks = [ft._sample_dummy_mask(batch, i)[0] for i in range(10)]
    for i in range(1, len(masks)):
        assert not torch.equal(masks[0], masks[i]), f"micro-batch {i} redrew micro-batch 0's mask"


def test_pass_count_varies_across_micro_batches_of_one_step():
    model, scfg = _model(vsv_dummy_enable=True, vsv_dummy_prob=0.5, vsv_dummy_pass_probs="0.5,0.3,0.2")
    ft = _fake_trainer(model, scfg, global_step=77)
    batch = _batch(scfg)
    counts = {ft._sample_dummy_mask(batch, i)[1] for i in range(20)}
    assert len(counts) > 1, f"pass count is constant within a step: {counts}"


def test_same_step_micro_batch_and_rank_reproduce_exactly():
    """Reproducibility is what makes a rerun of a step debuggable."""
    model, scfg = _model(vsv_dummy_enable=True, vsv_dummy_prob=0.5)
    batch = _wide_batch(scfg)
    a, pa = _fake_trainer(model, scfg, global_step=77)._sample_dummy_mask(batch, 3)
    b, pb = _fake_trainer(model, scfg, global_step=77)._sample_dummy_mask(batch, 3)
    assert torch.equal(a, b) and pa == pb, "same (seed, step, micro-batch, rank) must reproduce"
    # The micro-batch index must not alias the step: (step 77, mb 1) is not (step 78, mb 0).
    c, _ = _fake_trainer(model, scfg, global_step=78)._sample_dummy_mask(batch, 0)
    d, _ = _fake_trainer(model, scfg, global_step=77)._sample_dummy_mask(batch, 1)
    assert not torch.equal(c, d), "micro-batch index aliases the step"


def test_two_ranks_draw_different_masks():
    """Rank-distinctness has to hold at every micro-batch index, not only at index 0."""
    import olmo.state_vector_trainer as svt

    model, scfg = _model(vsv_dummy_enable=True, vsv_dummy_prob=0.5)
    ft = _fake_trainer(model, scfg, global_step=77)
    batch = _wide_batch(scfg)
    real_get_global_rank = svt.get_global_rank
    try:
        by_rank = []
        for rank in (0, 1, 2):
            svt.get_global_rank = lambda r=rank: r
            by_rank.append(ft._sample_dummy_mask(batch, 2))
    finally:
        svt.get_global_rank = real_get_global_rank
    assert not torch.equal(by_rank[0][0], by_rank[1][0]), "ranks 0 and 1 drew the same mask"
    assert not torch.equal(by_rank[0][0], by_rank[2][0]), "ranks 0 and 2 drew the same mask"


def test_the_pass_count_is_the_same_on_every_rank():
    """Control flow must agree across ranks even though the masks do not.

    Each refinement pass is another model forward, and under FSDP a forward is a round of
    all-gathers: a rank that runs a different number of them mismatches its peers' collectives and
    the job hangs. The masks are local data and stay rank-distinct.
    """
    import olmo.state_vector_trainer as svt

    model, scfg = _model(vsv_dummy_enable=True, vsv_dummy_prob=0.5, vsv_dummy_pass_probs="0.34,0.33,0.33")
    ft = _fake_trainer(model, scfg)
    batch = _batch(scfg)
    real_get_global_rank = svt.get_global_rank
    try:
        for step in range(25):
            ft.global_step = step
            counts = set()
            for rank in (0, 1, 2, 3):
                svt.get_global_rank = lambda r=rank: r
                counts.add(ft._sample_dummy_mask(batch, step % 4)[1])
            assert len(counts) == 1, f"step {step}: ranks disagree on the pass count: {counts}"
    finally:
        svt.get_global_rank = real_get_global_rank


# --- what is logged vs what is optimised ---------------------------------------------------


def _forced(n_passes: int, kd_lambda: float = 0.0):
    """A trainer with the mask and the pass count pinned.

    Two configurations can then be compared on an identical mask without depending on how many
    numbers each draw consumes from the generator.
    """
    model, scfg = _model(
        vsv_dummy_enable=True,
        vsv_dummy_prob=1.0,
        vsv_kd_lambda=kd_lambda,
    )
    model.eval()
    ft = _fake_trainer(model, scfg)
    mask = torch.zeros(B, T, dtype=torch.bool)
    mask[:, 1:6] = True
    ft._sample_dummy_mask = lambda batch, micro_batch_idx=0: (mask, n_passes)
    return ft, scfg


def test_final_pass_variant_optimises_only_the_final_pass():
    """The multi-pass schedule optimises one loss: the final pass's CE (no KD here)."""
    ft, scfg = _forced(n_passes=3)
    batch = _batch(scfg)
    loss, ce, _, _ = ft.train_micro_batch(batch, batch_size_in_tokens=B * (T - 1))
    assert torch.allclose(loss, ce, atol=1e-6)


# --- the two supports: KD selection vs VSV input ------------------------------------------


def test_kd_select_k_is_the_wider_support():
    """The teacher selection is one topk at max(input, KD); the model slices the front off.

    Selecting at the input k in eval while training selected wider and sliced would disagree on
    which TIED rows were kept -- bf16 quantizes the top-256 hard enough that only ~148 of 256
    values are distinct -- so a wide-KD run would be evaluated on an input support it never trained on.
    """
    model, scfg = _model(vsv_top_k=256, vsv_kd_top_k=2048)
    assert _fake_trainer(model, scfg)._kd_select_k() == 2048
    model, scfg = _model(vsv_top_k=256, vsv_kd_top_k=256)
    assert _fake_trainer(model, scfg)._kd_select_k() == 256
    model, scfg = _model(vsv_top_k=256)  # vsv_kd_top_k defaults to -1 => "same as the input"
    assert _fake_trainer(model, scfg)._kd_select_k() == 256
    # The "<= 0 means same as vsv_top_k" sentinel branch.
    for sentinel in (-1, 0):
        model, scfg = _model(vsv_top_k=256, vsv_kd_top_k=sentinel)
        assert _fake_trainer(model, scfg)._kd_select_k() == 256, f"vsv_kd_top_k={sentinel} did not resolve"


def test_input_support_slice_is_a_noop_when_the_two_k_agree():
    """With equal supports the slice must be a no-op, byte for byte."""
    model, scfg = _model(vsv_top_k=8)
    vals, idx = topk_logits(torch.randn(B, T, V), 8)
    out_v, out_i = model._slice_to_input_support(vals, idx)
    assert out_v is vals and out_i is idx, "equal supports must pass the SAME tensors through"


def test_input_support_slice_takes_the_front_of_a_wider_selection():
    """topk returns descending, so the input support is the first vsv_top_k of the selection."""
    model, scfg = _model(vsv_top_k=4)
    wide_v, wide_i = topk_logits(torch.randn(B, T, V), 16)
    out_v, out_i = model._slice_to_input_support(wide_v, wide_i)
    assert out_v.shape[-1] == 4 and out_i.shape[-1] == 4
    assert torch.equal(out_v, wide_v[..., :4]) and torch.equal(out_i, wide_i[..., :4])
    # ... and that front IS what a direct k=4 selection would have chosen, on tie-free fp32 logits.
    torch.manual_seed(11)
    logits = torch.randn(B, T, V, dtype=torch.float64)
    direct_v, direct_i = topk_logits(logits, 4)
    wide_v, wide_i = topk_logits(logits, 16)
    sliced_v, sliced_i = model._slice_to_input_support(wide_v, wide_i)
    assert torch.equal(sliced_i, direct_i) and torch.equal(sliced_v, direct_v)


# --- the kmax ramp -------------------------------------------------------------------------


def test_kmax_frac_is_reported_for_wandb():
    """train/DummyKmax reports the configured prefix fraction the masks were drawn with."""
    model, scfg = _model(vsv_dummy_enable=True, vsv_dummy_prob=1.0, vsv_dummy_kmax_frac=0.625)
    model.eval()
    ft = _fake_trainer(model, scfg)
    assert "kmax_frac" in ft._last_dummy_stats, "the field default must declare it"
    ft.state_vector_model_forward(_batch(scfg), loss_reduction="sum")
    assert ft._last_dummy_stats["kmax_frac"] == pytest.approx(0.625)
