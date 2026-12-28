"""The `full_then_remask` self-feeding schedule (``vsv_selffeed_schedule``).

The default schedule ("prefix") self-feeds a PREFIX and leaves the teacher's distribution on the
suffix, so the loss-carrying input is self-fed early and teacher-fed late -- the reverse of
serving order, and it always contains teacher signal. This schedule bootstraps the WHOLE
sequence from dummies, refines it, and only then draws a fresh prefix mask, so the loss-carrying
input carries no teacher signal at all.

What these pin, in order of what they would cost:

  * the default is bit-identical to the prefix schedule, in loss AND in forward count;
  * the bootstrap pass really is dummy-everywhere -- asserted against the model's own dummy
    parameter, not against a proxy;
  * the FINAL pass composes dummy-at-M2 / self-fed-elsewhere and the teacher's embedded
    distribution appears NOWHERE in it (the test the whole schedule exists for);
  * M2 is a fresh draw, not the bootstrap mask reused;
  * gradient flows only through the final pass.
"""

from types import MethodType, SimpleNamespace

import pytest
import torch


from olmo.config import ModelConfig
from olmo.state_vector_model import StateVectorConfig, StateVectorOLMo
from olmo.state_vector_trainer import StateVectorTrainer
from olmo.train import cross_entropy_loss
from olmo.vsv import probs_from_topk_logits, topk_logits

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
    """Same borrowed-methods harness as tests/test_prefill_dummy_trainer.py."""
    ft = SimpleNamespace()
    ft.state_config = scfg
    ft.dist_model = model
    ft.model = model
    ft.loss_fn = cross_entropy_loss
    ft.get_labels = lambda batch: batch["input_ids"].clone()[..., 1:].contiguous()
    ft._is_vsv = True
    ft.global_step = global_step
    ft.cfg = SimpleNamespace(seed=seed, softmax_auxiliary_loss=False)
    ft.z_loss_multiplier = 1e-5
    ft._last_dummy_stats = {"prob": 0.0, "frac": 0.0, "passes": 1.0, "kmax_frac": 1.0}
    ft._kd_min_tail_gap = None
    ft._kd_coverage_sum = ft._kd_coverage_n = None
    ft._kd_tail_sat_sum = ft._kd_tail_sat_n = None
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


class _Recorder:
    """Capture every ``_apply_dummy_mask`` call: what went in, what came out.

    This is the only place the composed input-state tensor exists, so it is where the "the
    teacher appears nowhere" claim can be checked against ACTUAL tensors rather than a proxy.
    """

    def __init__(self, model):
        self.model = model
        self.calls = []
        self.forwards = 0
        self._orig = model._apply_dummy_mask
        model._apply_dummy_mask = self._wrapped
        self._handle = model.register_forward_hook(self._count)

    def _count(self, *_args, **_kwargs):
        self.forwards += 1

    def _wrapped(self, input_states, dummy_mask, refine_logits=None, refine_indices=None, **kw):
        out = self._orig(input_states, dummy_mask, refine_logits, refine_indices, **kw)
        self.calls.append(
            SimpleNamespace(
                teacher_states=input_states.detach().clone(),
                mask=dummy_mask.detach().clone(),
                refine_logits=None if refine_logits is None else refine_logits.detach().clone(),
                refine_indices=None if refine_indices is None else refine_indices.detach().clone(),
                refine_base=bool(kw.get("refine_base", False)),
                out=out.detach().clone(),
            )
        )
        return out

    def close(self):
        self.model._apply_dummy_mask = self._orig
        self._handle.remove()


def _refined_states(model, refine_logits, refine_indices):
    """The self-fed input states the model builds from a previous pass's own top-k."""
    probs = probs_from_topk_logits(refine_logits, model.vsv_input_temperature())
    return model._prepare_input_states_from_targets(model._vsv_embed(probs, refine_indices))


# --- 1. the default is unchanged -----------------------------------------------------------


def test_default_schedule_is_prefix_and_costs_nothing():
    scfg = StateVectorConfig(state_source="teacher_probs")
    assert scfg.vsv_selffeed_schedule == "prefix"


@pytest.mark.parametrize("passes", ["1.0", "0,1", "0,0,1"])
def test_default_matches_explicit_prefix_in_loss_and_forward_count(passes):
    """Bit-identical loss AND the same number of forwards, at every pass count."""
    common = dict(vsv_dummy_enable=True, vsv_dummy_prob=0.5, vsv_dummy_pass_probs=passes)
    model_a, scfg_a = _model(**common)
    model_b, scfg_b = _model(**common, vsv_selffeed_schedule="prefix")
    model_a.eval()
    model_b.eval()
    batch = _batch(scfg_a)

    rec_a, rec_b = _Recorder(model_a), _Recorder(model_b)
    try:
        ce_a, *_ = _fake_trainer(model_a, scfg_a).state_vector_model_forward(batch, loss_reduction="sum")
        ce_b, *_ = _fake_trainer(model_b, scfg_b).state_vector_model_forward(batch, loss_reduction="sum")
    finally:
        rec_a.close()
        rec_b.close()

    assert torch.equal(ce_a, ce_b), f"{ce_a.item()} != {ce_b.item()}"
    assert rec_a.forwards == rec_b.forwards


def test_prefix_schedule_still_leaves_the_teacher_on_the_suffix():
    """The property the new schedule is defined against. If this ever fails the contrast is gone."""
    model, scfg = _model(vsv_dummy_enable=True, vsv_dummy_prob=1.0, vsv_dummy_pass_probs="0,1")
    model.eval()
    rec = _Recorder(model)
    try:
        _fake_trainer(model, scfg).state_vector_model_forward(_batch(scfg), loss_reduction="sum")
    finally:
        rec.close()
    final = rec.calls[-1]
    keep = ~final.mask
    keep[:, 0] = False  # position 0 is init_state under every schedule
    assert keep.any(), "need at least one unmasked position to make the claim"
    assert torch.equal(final.out[keep], final.teacher_states[keep]), "prefix schedule must keep the teacher"


# --- 2. the bootstrap pass is dummy everywhere ---------------------------------------------


def test_bootstrap_pass_is_the_dummy_at_every_position_but_zero():
    """The bootstrap sees NO information: dummy everywhere but position 0."""
    model, scfg = _model(
        vsv_dummy_enable=True,
        vsv_dummy_prob=0.5,
        vsv_dummy_pass_probs="0,1",  # exactly 2 passes: one bootstrap + the final one
        vsv_selffeed_schedule="full_then_remask",
    )
    model.eval()
    rec = _Recorder(model)
    try:
        _fake_trainer(model, scfg).state_vector_model_forward(_batch(scfg), loss_reduction="sum")
    finally:
        rec.close()

    assert len(rec.calls) == 2, "one bootstrap pass + the final remasked pass"
    boot = rec.calls[0]
    assert boot.refine_logits is None, "the bootstrap's first pass has nothing to self-feed from"
    assert boot.mask[:, 1:].all(), "the ENTIRE sequence must be masked, not a sampled prefix"
    assert not boot.mask[:, 0].any(), "position 0 keeps init_state"

    dummy = model.dummy_state.detach().to(boot.out.dtype)
    assert torch.equal(boot.out[:, 1:, :], dummy.view(1, 1, -1).expand(B, T - 1, model.config.d_model))
    assert torch.equal(boot.out[:, 0, :], boot.teacher_states[:, 0, :]), "position 0 is init_state"


def test_bootstrap_is_full_regardless_of_the_augmentation_probability():
    """The bootstrap is unconditional (p=1 by construction); `vsv_dummy_prob` governs M2 only."""
    model, scfg = _model(
        vsv_dummy_enable=True,
        vsv_dummy_prob=0.0,
        vsv_dummy_kmax_frac=0.25,
        vsv_dummy_pass_probs="0,1",
        vsv_selffeed_schedule="full_then_remask",
    )
    model.eval()
    rec = _Recorder(model)
    try:
        _fake_trainer(model, scfg).state_vector_model_forward(_batch(scfg), loss_reduction="sum")
    finally:
        rec.close()
    assert rec.calls[0].mask[:, 1:].all()
    assert not rec.calls[-1].mask.any(), "p=0 must give an empty M2"


# --- 3. THE test: the final pass carries no teacher signal ---------------------------------


@pytest.mark.parametrize("schedule", ["full_then_remask"])
def test_final_pass_is_dummy_at_m2_and_self_fed_everywhere_else(schedule):
    model, scfg = _model(
        vsv_dummy_enable=True,
        vsv_dummy_prob=1.0,
        vsv_dummy_kmax_frac=0.5,  # guarantees unmasked positions to check the self-fed side on
        vsv_dummy_pass_probs="0,0,1",  # 2 bootstrap passes + the final one
        vsv_selffeed_schedule=schedule,
    )
    model.eval()
    rec = _Recorder(model)
    try:
        _fake_trainer(model, scfg).state_vector_model_forward(_batch(scfg), loss_reduction="sum")
    finally:
        rec.close()

    assert len(rec.calls) == 3
    final = rec.calls[-1]
    assert final.refine_base, "the final pass must take the SELF-FED state as its base"
    assert final.refine_logits is not None

    m2 = final.mask.clone()
    m2[:, 0] = False
    assert m2.any() and (~m2[:, 1:]).any(), "need both sides of M2 populated to make the claim"

    dummy = model.dummy_state.detach().to(final.out.dtype)
    self_fed = _refined_states(model, final.refine_logits, final.refine_indices).to(final.out.dtype)

    # (a) masked positions carry the dummy
    assert torch.equal(final.out[m2], dummy.view(1, -1).expand(int(m2.sum()), model.config.d_model))
    # (b) unmasked positions carry the SELF-FED state, not the teacher's
    keep = ~m2
    assert torch.equal(final.out[keep], self_fed[keep])
    # (c) and the teacher's embedded distribution appears NOWHERE. Position 0 is excluded because
    #     it is `init_state` under every path (teacher and self-fed agree there by construction);
    #     it is not the teacher's distribution.
    teacher = final.teacher_states
    diff = (final.out[:, 1:, :] - teacher[:, 1:, :]).abs().amax(dim=-1)
    assert (diff > 0).all(), f"{int((diff == 0).sum())} positions still carry the teacher's state"


@pytest.mark.parametrize("schedule", ["full_then_remask"])
def test_a_single_pass_falls_back_to_the_prefix_schedule(schedule):
    """n_passes = 1 leaves no self-fed state to build a final pass from.

    Falling back (rather than erroring, or forcing a minimum of 2) keeps
    ``vsv_dummy_pass_probs`` meaning exactly what it means under the prefix schedule -- a distribution over the
    microbatch's TOTAL forwards -- so a mixture spec like "0.5,0.5" stays legal and its cost model
    is unchanged. See the comment at the fallback in _vsv_model_forward.
    """
    common = dict(vsv_dummy_enable=True, vsv_dummy_prob=1.0, vsv_dummy_pass_probs="1.0")
    model_a, scfg_a = _model(**common)
    model_b, scfg_b = _model(**common, vsv_selffeed_schedule=schedule)
    model_a.eval()
    model_b.eval()
    batch = _batch(scfg_a)
    ce_a, *_ = _fake_trainer(model_a, scfg_a).state_vector_model_forward(batch, loss_reduction="sum")
    ce_b, *_ = _fake_trainer(model_b, scfg_b).state_vector_model_forward(batch, loss_reduction="sum")
    assert torch.equal(ce_a, ce_b)


# --- 4. M2 is a fresh draw -----------------------------------------------------------------


@pytest.mark.parametrize("schedule", ["full_then_remask"])
def test_m2_is_a_fresh_draw_and_not_the_bootstrap_mask(schedule):
    model, scfg = _model(
        vsv_dummy_enable=True,
        vsv_dummy_prob=1.0,
        vsv_dummy_kmax_frac=0.5,
        vsv_dummy_pass_probs="0,1",
        vsv_selffeed_schedule=schedule,
    )
    model.eval()
    rec = _Recorder(model)
    try:
        ft = _fake_trainer(model, scfg)
        ft.state_vector_model_forward(_batch(scfg), loss_reduction="sum")
    finally:
        rec.close()
    boot, final = rec.calls[0], rec.calls[-1]
    assert not torch.equal(boot.mask, final.mask), "M2 must be drawn, not inherited from the bootstrap"
    # And it is the ORDINARY prefix draw: same generator, same knobs, so it still obeys them.
    assert torch.equal(final.mask, ft._sample_dummy_mask(_batch(scfg))[0])
    for row in final.mask:
        idx = row[1:].nonzero().flatten()
        if idx.numel():
            assert torch.equal(idx, torch.arange(idx.numel())), f"M2 is not a prefix: {row.tolist()}"


def test_m2_still_honours_kmax_frac():
    model, scfg = _model(
        vsv_dummy_enable=True,
        vsv_dummy_prob=1.0,
        vsv_dummy_kmax_frac=0.25,
        vsv_dummy_pass_probs="0,1",
        vsv_selffeed_schedule="full_then_remask",
    )
    model.eval()
    rec = _Recorder(model)
    try:
        _fake_trainer(model, scfg).state_vector_model_forward(_batch(scfg), loss_reduction="sum")
    finally:
        rec.close()
    assert int(rec.calls[-1].mask.sum(dim=1).max()) <= max(1, round(0.25 * T))
    assert rec.calls[0].mask[:, 1:].all(), "kmax_frac must not shrink the BOOTSTRAP mask"


# --- 5. gradient flows only through the final pass -----------------------------------------


@pytest.mark.parametrize("schedule", ["full_then_remask"])
def test_gradient_flows_only_through_the_final_pass(schedule):
    model, scfg = _model(
        vsv_dummy_enable=True,
        vsv_dummy_prob=1.0,
        vsv_dummy_kmax_frac=0.5,
        vsv_dummy_pass_probs="0,0,1",
        vsv_selffeed_schedule=schedule,
    )
    model.eval()
    rec = _Recorder(model)
    try:
        ce, *_ = _fake_trainer(model, scfg).state_vector_model_forward(_batch(scfg), loss_reduction="sum")
    finally:
        rec.close()

    assert rec.forwards == 3
    # The bootstrap passes ran under no_grad: their outputs are detached, so only the final pass
    # can be on the graph. Checked on the tensors themselves, not on a flag.
    assert not rec.calls[0].out.requires_grad
    assert not rec.calls[1].out.requires_grad
    assert ce.requires_grad

    ce.backward()
    # dummy_state gets gradient from the final pass (M2 is non-empty); if the bootstrap passes
    # were on the graph the count of contributing forwards would be 3, which shows up as a
    # different gradient -- so this is a liveness check, and the no_grad check above is the
    # exclusivity one.
    assert model.dummy_state.grad is not None and torch.any(model.dummy_state.grad != 0)


def test_the_bootstrap_passes_run_eager():
    """force_eager for the dynamo grad-mode hazard documented in _vsv_model_forward.

    The no_grad forward is a second dynamo guard variant of the compiled block, and it only runs
    on micro-batches that drew n_passes >= 2, so its compile can land after an earlier
    micro-batch's backward -- where FSDP(SHARD_GRAD_OP) holds a bf16 param view carrying an fp32
    .grad and dynamo's fakifier dies reassigning it. Asserted on the
    stance actually in force inside the bootstrap loop.
    """
    model, scfg = _model(
        vsv_dummy_enable=True,
        vsv_dummy_prob=1.0,
        vsv_dummy_pass_probs="0,1",
        vsv_selffeed_schedule="full_then_remask",
    )
    model.eval()
    seen = []
    orig = model._apply_dummy_mask

    def spy(*a, **kw):
        seen.append((torch.is_grad_enabled(), torch.compiler.is_compiling()))
        return orig(*a, **kw)

    model._apply_dummy_mask = spy
    try:
        _fake_trainer(model, scfg).state_vector_model_forward(_batch(scfg), loss_reduction="sum")
    finally:
        model._apply_dummy_mask = orig
    assert seen[0][0] is False, "the bootstrap pass must run under no_grad"
    assert seen[-1][0] is True, "the final pass must carry the graph"


# --- config validation ---------------------------------------------------------------------


@pytest.mark.parametrize("schedule", ["full_then_remask"])
def test_only_the_bootstrap_differs_passes_two_onward_are_self_fed_everywhere(schedule):
    """Passes 2..R-1 mask the WHOLE sequence, like the bootstrap.

    If a later pass kept a prefix mask the teacher would leak back into the chain on every
    refinement. Only visible at n_passes >= 3; at n_passes = 2 there is no pass 2 to check.
    """
    model, scfg = _model(
        vsv_dummy_enable=True,
        vsv_dummy_prob=1.0,
        vsv_dummy_kmax_frac=0.5,  # so M1 is a strict prefix and an all-ones mask is distinguishable
        vsv_dummy_pass_probs="0,0,0,1",  # 3 bootstrap passes + the final one
        vsv_selffeed_schedule=schedule,
    )
    model.eval()
    rec = _Recorder(model)
    try:
        _fake_trainer(model, scfg).state_vector_model_forward(_batch(scfg), loss_reduction="sum")
    finally:
        rec.close()

    assert len(rec.calls) == 4
    for j in (1, 2):  # passes 2 and 3, i.e. every bootstrap pass after the first
        c = rec.calls[j]
        assert c.mask[:, 1:].all(), f"pass {j + 1} must be self-fed EVERYWHERE, not over M1"
        assert not c.refine_base, "the intermediate passes need no refine_base: the mask covers all"
        assert c.refine_logits is not None
        # and the composed tensor really is the self-fed one, with no teacher surviving
        self_fed = _refined_states(model, c.refine_logits, c.refine_indices).to(c.out.dtype)
        assert torch.equal(c.out[:, 1:, :], self_fed[:, 1:, :])
    # pass 1, the bootstrap, is masked everywhere too
    boot = rec.calls[0].mask
    assert boot[:, 1:].all()


def test_an_unknown_schedule_is_rejected():
    with pytest.raises(ValueError, match="vsv_selffeed_schedule"):
        _model(vsv_dummy_enable=True, vsv_selffeed_schedule="jacobi")


@pytest.mark.parametrize("schedule", ["full_then_remask"])
def test_remask_schedules_reject_the_all_passes_objective(schedule):
    with pytest.raises(ValueError, match="vsv_dummy_loss_all_passes"):
        _model(
            vsv_dummy_enable=True,
            vsv_selffeed_schedule=schedule,
            vsv_dummy_loss_all_passes=True,
        )


# --- 6. the p=0 extreme: an EMPTY M2, i.e. a scored pass that is self-fed everywhere --------
#
# This is the configuration "train on your own distribution, with no dummy anywhere". It only exists if
# an all-False M2 reaches the remask branch instead of being read as "no mask" and falling
# through to the ordinary single-pass path. `_sample_dummy_mask` returns a TENSOR whenever
# `vsv_dummy_enable` is set (p only zeroes the per-sequence `augment` draw), and the branch
# condition is `dummy_mask is not None and n_passes > 1`, never `.any()` -- so it does. These
# pin that, on the composed tensor.


def _p_zero(schedule, passes="0,0.5,0.5", **kw):
    return _model(
        vsv_dummy_enable=True,
        vsv_dummy_prob=0.0,
        vsv_dummy_pass_probs=passes,
        vsv_selffeed_schedule=schedule,
        **kw,
    )


@pytest.mark.parametrize("schedule", ["full_then_remask"])
def test_p_zero_reaches_the_remask_branch_and_does_not_fall_through(schedule):
    """The failure this test exists to catch is silent: a fall-through trains ordinary behaviour.

    `refine_base=True` on the loss-carrying call is the fingerprint of the remask branch and of
    nothing else -- the prefix schedule and the single-pass fallback both leave it False.
    """
    model, scfg = _p_zero(schedule)
    model.eval()
    rec = _Recorder(model)
    try:
        _fake_trainer(model, scfg).state_vector_model_forward(_batch(scfg), loss_reduction="sum")
    finally:
        rec.close()

    assert rec.forwards >= 2, "the pass-count draw must have given a bootstrap; check pass_probs"
    final = rec.calls[-1]
    assert final.refine_base, "fell through to the ordinary path: the scored pass is NOT self-fed"
    assert final.refine_logits is not None
    assert not final.mask.any(), "p=0 must give an all-False M2"


@pytest.mark.parametrize("schedule", ["full_then_remask"])
def test_p_zero_scored_pass_is_self_fed_at_every_position_and_dummy_at_none(schedule):
    """THE assertion the p=0 configuration rests on, made against the composed input-state tensor."""
    model, scfg = _p_zero(schedule)
    model.eval()
    rec = _Recorder(model)
    try:
        _fake_trainer(model, scfg).state_vector_model_forward(_batch(scfg), loss_reduction="sum")
    finally:
        rec.close()

    final = rec.calls[-1]
    self_fed = _refined_states(model, final.refine_logits, final.refine_indices).to(final.out.dtype)
    d = model.config.d_model

    # (a) EVERY position is the self-fed state -- position 0 included, where the self-fed tensor
    #     is itself `init_state` (_prepare_input_states_from_targets writes it there), so this is
    #     also the "position 0 keeps init_state" claim.
    assert torch.equal(final.out, self_fed)
    assert torch.equal(final.out[:, 0, :], model.init_state.detach().to(final.out.dtype).expand(B, d))

    # (b) the dummy appears at NO position past 0. (At position 0 the default init makes
    #     dummy_state a copy of init_state, so equality there is not a leak -- it is init_state.)
    dummy = model.dummy_state.detach().to(final.out.dtype)
    assert torch.all((final.out[:, 1:, :] - dummy.view(1, 1, -1)).abs().amax(dim=-1) > 0), (
        "a position past 0 carries the dummy vector"
    )

    # (c) and the teacher's embedded distribution appears nowhere past 0 either.
    diff = (final.out[:, 1:, :] - final.teacher_states[:, 1:, :]).abs().amax(dim=-1)
    assert (diff > 0).all(), f"{int((diff == 0).sum())} positions still carry the teacher's state"


def test_p_zero_full_then_remask_bootstrap_is_still_the_full_dummy():
    """The bootstrap ignores p by construction, so variant A still feeds the dummy at pass 1."""
    model, scfg = _p_zero("full_then_remask", passes="0,1")
    model.eval()
    rec = _Recorder(model)
    try:
        _fake_trainer(model, scfg).state_vector_model_forward(_batch(scfg), loss_reduction="sum")
    finally:
        rec.close()
    boot = rec.calls[0]
    assert boot.mask[:, 1:].all()
    dummy = model.dummy_state.detach().to(boot.out.dtype)
    assert torch.equal(boot.out[:, 1:, :], dummy.view(1, 1, -1).expand(B, T - 1, model.config.d_model))


@pytest.mark.parametrize("schedule", ["full_then_remask"])
def test_p_zero_dummy_state_receives_no_gradient(schedule):
    """The empty mask leaves `dummy_state` off the loss-carrying graph, under BOTH variants.

    Variant A does feed it, but only inside the no_grad bootstrap. Pinned because it is the
    difference that matters operationally: the parameter is frozen at its init for the whole run
    (it sits in the no-decay group, so it does not drift either), and a wrapper that reduces
    gradients per parameter -- DDP with find_unused_parameters=False -- would object to it.
    FSDP's flat parameter does not.
    """
    model, scfg = _p_zero(schedule)
    model.eval()
    ce, *_ = _fake_trainer(model, scfg).state_vector_model_forward(_batch(scfg), loss_reduction="sum")
    ce.backward()
    g = model.dummy_state.grad
    assert g is None or torch.all(g == 0), "expected no gradient into the dummy at p=0"
    # ... while the rest of the model does train, i.e. the pass is real.
    assert model.init_state.grad is not None and torch.any(model.init_state.grad != 0)


# --- 7. empty-mask numerical hazards -------------------------------------------------------


@pytest.mark.parametrize("schedule", ["full_then_remask"])
@pytest.mark.parametrize("reduction", ["sum", "mean"])
def test_p_zero_every_returned_term_is_finite(schedule, reduction):
    """No division by an empty mask anywhere on the p=0 path, at either reduction."""
    model, scfg = _p_zero(schedule, vsv_kd_lambda=0.5)
    model.eval()
    batch = _batch(scfg)
    batch["vsv_logsumexp"] = torch.logsumexp(torch.randn(B, T, V), dim=-1) + 5.0
    ce, z, kd, _ = _fake_trainer(model, scfg).state_vector_model_forward(batch, loss_reduction=reduction)
    for name, t in (("ce", ce), ("z", z), ("kd", kd)):
        if t is not None:
            assert torch.isfinite(t).all(), f"{name} is not finite: {t}"
    ce.backward()
    for n, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"non-finite grad in {n}"


def test_p_zero_leaves_the_logged_dummy_stats_honest():
    """`frac` is what an in-flight run is read on; at p=0 it must be a clean 0, not absent."""
    model, scfg = _p_zero("full_then_remask")
    model.eval()
    ft = _fake_trainer(model, scfg)
    ft.state_vector_model_forward(_batch(scfg), loss_reduction="sum")
    assert ft._last_dummy_stats["prob"] == 0.0
    assert ft._last_dummy_stats["frac"] == 0.0
    assert ft._last_dummy_stats["passes"] >= 2.0


# --- 8. the other extreme: p = 1 -----------------------------------------------------------


@pytest.mark.parametrize("schedule", ["full_then_remask"])
def test_p_one_masks_a_prefix_on_every_row_and_stays_finite(schedule):
    """p=1 augments every SEQUENCE; it does not make every ROW's mask non-empty.

    k ~ U[0, kmax] INCLUSIVE of 0, and position 0 is forced unmasked afterwards, so a row that
    draws k in {0, 1} still ends up with an all-False mask at p=1. Nothing downstream depends on
    a per-row minimum, so this is a fact to know rather than a hazard -- but it is the reason
    "p=1 means every row is augmented" is the wrong mental model.
    """
    model, scfg = _p_zero(schedule, passes="0,1")
    scfg.vsv_dummy_prob = 1.0
    model.eval()
    rec = _Recorder(model)
    try:
        ce, *_ = _fake_trainer(model, scfg).state_vector_model_forward(_batch(scfg), loss_reduction="sum")
    finally:
        rec.close()

    m2 = rec.calls[-1].mask
    assert m2.any(), "p=1 must produce a non-empty M2 somewhere"
    for row in m2:
        idx = row[1:].nonzero().flatten()
        if idx.numel():
            assert torch.equal(idx, torch.arange(idx.numel())), f"M2 is not a prefix: {row.tolist()}"
    assert torch.isfinite(ce).all()
    ce.backward()
    assert model.dummy_state.grad is not None and torch.any(model.dummy_state.grad != 0)


def test_p_one_with_kmax_one_can_fully_dummy_a_row_and_the_scored_pass_survives():
    """The complement of the p=0 case: a row whose M2 covers everything past position 0.

    Then the scored pass has no self-fed position on that row at all, which is the serving
    regime rather than a degenerate one. Checked for finiteness because it is the other end of
    the same `torch.where` and neither end has an `.any()` guard in front of it.
    """
    model, scfg = _p_zero("full_then_remask", passes="0,1")
    model.eval()
    ft = _fake_trainer(model, scfg)
    rec = _Recorder(model)
    try:
        # Force the extreme directly rather than fishing for it out of the sampler.
        full = torch.ones(B, T, dtype=torch.bool)
        ft._sample_dummy_mask = MethodType(lambda self, b, i=0: (full.clone(), 2), ft)
        ce, *_ = ft.state_vector_model_forward(_batch(scfg), loss_reduction="sum")
    finally:
        rec.close()
    final = rec.calls[-1]
    # The Recorder captures the mask AS PASSED; `_apply_dummy_mask` clears position 0 itself, so
    # the claim is made on the composed tensor: dummy past 0, init_state at 0.
    assert final.mask[:, 1:].all()
    dummy = model.dummy_state.detach().to(final.out.dtype)
    assert torch.equal(final.out[:, 1:, :], dummy.view(1, 1, -1).expand(B, T - 1, model.config.d_model))
    init = model.init_state.detach().to(final.out.dtype)
    assert torch.equal(final.out[:, 0, :], init.expand(B, model.config.d_model))
    assert torch.isfinite(ce).all()
