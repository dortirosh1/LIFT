"""The self-teacher ablation: the student is its own teacher, from step 0.

The ablation is expressed with flags that already exist -- ``vsv_selffeed_schedule=full_then_remask``
with ``vsv_dummy_pass_probs="0,1"`` (always exactly two passes) and ``vsv_kd_lambda=0`` -- and
its whole claim is that the TEACHER MODEL IS INERT: it is still loaded (the launcher requires
one, and the eval-time ``teacher`` mode reads it), but nothing the optimiser sees depends on it.

What these pin, in order of what a violation would cost:

  * the loss AND every parameter gradient are bit-identical under two different teachers
    (the ablation's cleanliness, checked on tensors rather than argued from the code);
  * every microbatch runs exactly two forwards -- one no-grad bootstrap fed the dummy at every
    position but 0, then the loss-carrying pass;
  * the loss-carrying pass is dummy at the fresh prefix mask M2 and self-fed everywhere else,
    with the teacher's embedded distribution at NO position;
  * the launcher wires every flag the ablation sets.
"""


import torch


from olmo.vsv import topk_logits
from tests.test_full_then_remask import B, T, V, _batch, _fake_trainer, _model, _Recorder, _refined_states

# The ablation's functional flags, at test scale (k=8 instead of 1024; V=128 instead of 100k).
ARM = dict(
    vsv_embedding_mode="wte",
    vsv_temperature=1.5,
    swiglu_fusion=True,
    vsv_kd_lambda=0.0,
    vsv_dummy_enable=True,
    vsv_dummy_strategy="prefix",
    vsv_dummy_mode="vector",
    vsv_dummy_kmax_frac=1.0,
    vsv_dummy_prob=0.5,
    vsv_selffeed_schedule="full_then_remask",
    vsv_dummy_pass_probs="0,1",
    vsv_dummy_loss_all_passes=False,
)


def _other_teacher(batch, scfg, seed):
    """The same tokens under a DIFFERENT teacher: fresh random top-k logits and indices."""
    g = torch.Generator().manual_seed(seed)
    vals, idx = topk_logits(torch.randn(B, T, V, generator=g), scfg.vsv_top_k)
    return {**batch, "vsv_logits": vals, "vsv_indices": idx}


def _loss_and_grads(model, ft, batch):
    """One scored microbatch in TRAIN mode, with the global RNG pinned.

    The toy ModelConfig keeps OLMo's default dropout of 0.1 (the production config runs 0.0), so
    the only thing the pin removes is dropout noise -- the mask and pass draws use their own
    (step, microbatch)-seeded generators and never touch the global RNG. Without the pin, two
    forwards under the SAME teacher differ by dropout noise; with it, two teachers agree
    bit-for-bit.
    """
    model.zero_grad(set_to_none=True)
    torch.manual_seed(0)
    ce, *_ = ft.state_vector_model_forward(batch, loss_reduction="sum")
    ce.backward()
    grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
    return ce.detach().clone(), grads


def test_loss_and_gradients_do_not_depend_on_the_teacher():
    model, scfg = _model(**ARM)
    model.train()
    ft = _fake_trainer(model, scfg)
    base = _batch(scfg)

    ref_loss, ref_grads = _loss_and_grads(model, ft, base)
    assert ref_grads, "no gradients reached any parameter"
    # A sanity check on the sanity check: the teacher batches really are different tensors.
    for seed in (11, 12, 13):
        other = _other_teacher(base, scfg, seed)
        assert not torch.equal(other["vsv_logits"], base["vsv_logits"])
        loss, grads = _loss_and_grads(model, ft, other)
        assert torch.equal(loss, ref_loss), f"loss moved with the teacher (seed {seed})"
        assert grads.keys() == ref_grads.keys()
        for name in ref_grads:
            assert torch.equal(grads[name], ref_grads[name]), f"grad of {name} moved with the teacher"


def test_the_same_holds_across_steps_and_microbatches():
    """The mask/pass draws are seeded by (step, microbatch), not by the teacher's values.

    Checked over several draws so a coincidentally empty M2 on one draw cannot carry the test.
    """
    model, scfg = _model(**ARM)
    model.train()
    base = _batch(scfg)
    for step in (1, 777, 20000):
        ft = _fake_trainer(model, scfg, global_step=step)
        ref, _ = _loss_and_grads(model, ft, base)
        alt, _ = _loss_and_grads(model, ft, _other_teacher(base, scfg, step))
        assert torch.equal(ref, alt), f"step {step}: loss depends on the teacher"


def test_every_microbatch_is_one_bootstrap_and_one_scored_pass():
    model, scfg = _model(**ARM)
    model.eval()
    for step in (1, 2, 3, 500, 20001):
        rec = _Recorder(model)
        try:
            ce, *_ = _fake_trainer(model, scfg, global_step=step).state_vector_model_forward(
                _batch(scfg), loss_reduction="sum"
            )
        finally:
            rec.close()
        assert rec.forwards == 2, f"step {step}: {rec.forwards} forwards, expected exactly 2"
        boot, final = rec.calls
        # Pass 1: the dummy at every position but 0, under no_grad.
        assert not boot.out.requires_grad
        assert not boot.refine_base and boot.refine_logits is None
        assert bool(boot.mask[:, 0].any()) is False and bool(boot.mask[:, 1:].all())
        dummy = model.dummy_state.detach().to(boot.out.dtype)
        assert torch.equal(boot.out[:, 1:], dummy.view(1, 1, -1).expand(B, T - 1, -1))
        # Pass 2: carries the graph, self-fed base, dummy at M2, teacher nowhere.
        assert ce.requires_grad
        assert final.refine_base and final.refine_logits is not None
        m2 = final.mask.clone()
        m2[:, 0] = False
        self_fed = _refined_states(model, final.refine_logits, final.refine_indices).to(final.out.dtype)
        assert torch.equal(final.out[~m2], self_fed[~m2])
        assert torch.equal(final.out[m2], dummy.view(1, -1).expand(int(m2.sum()), -1))
        diff = (final.out[:, 1:, :] - final.teacher_states[:, 1:, :]).abs().amax(dim=-1)
        assert (diff > 0).all(), f"step {step}: {int((diff == 0).sum())} positions carry the teacher's state"


def test_the_bootstrap_feeds_the_scored_pass_its_own_previous_logits():
    """The self-fed state is the top-k of PASS 1's logits, not something else."""
    model, scfg = _model(**ARM)
    model.eval()
    logits_seen = []

    def _keep_logits(*hook_args):
        logits_seen.append(hook_args[-1].logits.detach().clone())

    handle = model.register_forward_hook(_keep_logits)
    rec = _Recorder(model)
    try:
        _fake_trainer(model, scfg).state_vector_model_forward(_batch(scfg), loss_reduction="sum")
    finally:
        rec.close()
        handle.remove()
    vals, idx = topk_logits(logits_seen[0], scfg.vsv_top_k)
    final = rec.calls[-1]
    assert torch.equal(final.refine_indices, idx)
    assert torch.allclose(final.refine_logits, vals)


def test_the_arm_flags_are_wired_through_the_launcher():
    from tests._paths import load_train_lift

    mod = load_train_lift()
    overrides = {"state_source": "teacher_probs", "vsv_top_k": 1024, **ARM}
    cfg = mod.build_state_config(overrides)
    for key, want in overrides.items():
        assert getattr(cfg, key) == want, f"{key}: launcher built {getattr(cfg, key)!r}, spec says {want!r}"
