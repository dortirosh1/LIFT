"""``vsv_self_teacher``: the self-teacher ablation with NO teacher model in the process.

The companion file, tests/test_self_teacher_ablation.py, proves the teacher is inert under the
ablation's flags. This one pins what the flag does with that fact:

  * the collator emits a zero placeholder of the teacher's shape/dtype contract and NEVER
    instantiates TeacherModelManager;
  * that placeholder gives the same loss and gradients as any real teacher would;
  * the flag is refused unless every condition that makes the teacher inert holds;
  * eval swaps `teacher` for `selfteacher` (and keeps the teacher-free methods), and the
    downstream path follows;
  * the launcher wires it.
"""

from types import MethodType

import pytest
import torch


from olmo.data.state_vector_collator import StateVectorDataCollator
from olmo.state_vector_trainer import StateVectorTrainer
from olmo.vsv import placeholder_vsv_topk
from tests.test_self_teacher_ablation import ARM, _batch, _fake_trainer, _loss_and_grads, _model, _other_teacher

FLAGGED = {**ARM, "vsv_self_teacher": True}


# --- the collator ------------------------------------------------------------------------


def _collator(**kw):
    return StateVectorDataCollator(
        pad_direction="right",
        pad_token_id=1,
        teacher_model_name="this/teacher-must-never-load",
        teacher_revision="none",
        teacher_device="cpu",
        compile_teacher=False,
        vsv_top_k=8,
        **kw,
    )


def test_collator_emits_the_placeholder_and_never_touches_the_teacher(monkeypatch):
    from olmo import teacher_model

    def boom(*_a, **_k):
        raise AssertionError("TeacherModelManager.get_instance was called under vsv_self_teacher")

    monkeypatch.setattr(teacher_model.TeacherModelManager, "get_instance", classmethod(boom))
    col = _collator(vsv_self_teacher=True, vsv_kd_top_k=-1)
    items = [torch.randint(2, 100, (12,)) for _ in range(3)]
    batch = col(items)
    assert batch["vsv_logits"].shape == (3, 12, 8) and batch["vsv_logits"].dtype == torch.float32
    assert batch["vsv_indices"].shape == (3, 12, 8) and batch["vsv_indices"].dtype == torch.int64
    assert not batch["vsv_logits"].any() and not batch["vsv_indices"].any()
    assert "vsv_topk_coverage" not in batch, "no teacher, so no coverage metric -- absence, not zero"
    assert "vsv_logsumexp" not in batch
    assert col._teacher_initialized is False


def test_collator_selects_at_the_wider_support_like_the_teacher_path():
    col = _collator(vsv_self_teacher=True, vsv_kd_top_k=16)
    batch = col([torch.randint(2, 100, (12,)) for _ in range(2)])
    assert batch["vsv_logits"].shape[-1] == 16


def test_collator_without_the_flag_still_asks_for_the_teacher(monkeypatch):
    from olmo import teacher_model

    calls = []

    def record(*_a, **_k):
        calls.append(1)
        raise RuntimeError("stop here")

    monkeypatch.setattr(teacher_model.TeacherModelManager, "get_instance", classmethod(record))
    with pytest.raises(RuntimeError, match="stop here"):
        _collator()([torch.randint(2, 100, (12,))])
    assert calls


# --- the placeholder through the objective -------------------------------------------------


def test_placeholder_gives_the_same_loss_and_gradients_as_a_real_teacher():
    model, scfg = _model(**FLAGGED)
    model.train()
    ft = _fake_trainer(model, scfg)
    real = _batch(scfg)
    vals, idx = placeholder_vsv_topk(real["input_ids"], scfg.vsv_top_k)
    placeholder = {**real, "vsv_logits": vals, "vsv_indices": idx}

    ref_loss, ref_grads = _loss_and_grads(model, ft, real)
    loss, grads = _loss_and_grads(model, ft, placeholder)
    assert torch.equal(loss, ref_loss)
    for name in ref_grads:
        assert torch.equal(grads[name], ref_grads[name]), name
    # And a third teacher, for the avoidance of doubt that "equal" is not "trivially constant".
    loss3, _ = _loss_and_grads(model, ft, _other_teacher(real, scfg, 99))
    assert torch.equal(loss3, ref_loss)


# --- validation -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad, match",
    [
        ({"vsv_selffeed_schedule": "prefix"}, "full_then_remask"),
        ({"vsv_dummy_pass_probs": "1.0"}, "single pass"),
        ({"vsv_dummy_pass_probs": "0.5,0.5"}, "single pass"),
        ({"vsv_kd_lambda": 1.5}, "vsv_kd_lambda=0"),
        ({"vsv_dummy_enable": False}, "vsv_dummy_enable=True"),
    ],
)
def test_the_flag_is_refused_when_the_teacher_would_not_be_inert(bad, match):
    with pytest.raises(ValueError, match=match):
        _model(**{**FLAGGED, **bad})


def test_the_arms_exact_flags_are_accepted():
    model, scfg = _model(**FLAGGED)
    assert scfg.vsv_self_teacher and model.dummy_state is not None


# --- eval routing ---------------------------------------------------------------------------


class _EvalStub:
    """Just enough of the trainer for the eval method map: the config and the two properties."""

    _vsv_input_off = StateVectorTrainer._vsv_input_off
    _self_teacher = StateVectorTrainer._self_teacher
    _is_vsv = True

    def __init__(self, scfg):
        self.state_config = scfg
        for name in ("_lm_eval_methods",):
            setattr(self, name, MethodType(getattr(StateVectorTrainer, name), self))
        for name in (
            "eval_batch_autoregressive",
            "eval_batch_with_zeros",
            "eval_batch_with_teacher",
            "eval_batch_self_teacher",
            "eval_batch_with_dummy",
            "eval_batch_plain",
        ):
            setattr(self, name, name)


def test_eval_swaps_teacher_for_selfteacher_and_keeps_the_teacher_free_methods():
    _, scfg = _model(**FLAGGED)
    methods = _EvalStub(scfg)._lm_eval_methods()
    assert set(methods) == {"autoregressive", "zeros", "selfteacher", "dummy"}
    assert methods["selfteacher"] == "eval_batch_self_teacher"


def test_eval_without_the_flag_is_unchanged():
    _, scfg = _model(**ARM)
    methods = _EvalStub(scfg)._lm_eval_methods()
    assert set(methods) == {"autoregressive", "zeros", "teacher", "dummy"}
    _, plain = _model(state_source="teacher_probs", vsv_top_k=8, vsv_kd_lambda=0.0)
    assert set(_EvalStub(plain)._lm_eval_methods()) == {"autoregressive", "zeros", "teacher"}


def test_eval_batch_with_teacher_refuses_under_the_flag():
    model, scfg = _model(**FLAGGED)
    ft = _fake_trainer(model, scfg)
    ft.device = torch.device("cpu")
    ft.eval_batch_with_teacher = MethodType(StateVectorTrainer.eval_batch_with_teacher, ft)
    ft._self_teacher = True  # the property, on the SimpleNamespace stand-in
    with pytest.raises(RuntimeError, match="no teacher model"):
        ft.eval_batch_with_teacher(_batch(scfg))


def test_self_teacher_eval_is_two_passes_from_the_dummy():
    """Pass 1 dummy everywhere but 0, pass 2 the model's own top-k everywhere: two forwards."""
    model, scfg = _model(**FLAGGED)
    model.eval()
    ft = _fake_trainer(model, scfg)
    ft.device = torch.device("cpu")
    ft.cfg.autocast_precision = torch.bfloat16
    for name in ("eval_batch_with_dummy", "eval_batch_self_teacher", "_placeholder_or_teacher_topk"):
        setattr(ft, name, MethodType(getattr(StateVectorTrainer, name), ft))
    ft._self_teacher = True  # the property, on the SimpleNamespace stand-in
    forwards = []
    seen_refine = []
    def _spy(_module, _args, kwargs):
        forwards.append(1)
        seen_refine.append(kwargs.get("vsv_refine_logits") is not None)
        return None  # observe only; a non-None return would REPLACE (args, kwargs)

    handle = model.register_forward_pre_hook(_spy, with_kwargs=True)
    try:
        ce, logits = ft.eval_batch_self_teacher(_batch(scfg))
    finally:
        handle.remove()
    assert forwards == [1, 1]
    assert seen_refine == [False, True]
    assert torch.isfinite(ce).all() and ce.shape == (_batch(scfg)["input_ids"].shape[0],)


# --- launcher ------------------------------------------------------------------------------


def test_the_flag_is_wired_through_the_launcher():
    from tests._paths import load_train_lift

    mod = load_train_lift()
    cfg = mod.build_state_config({"state_source": "teacher_probs", "vsv_self_teacher": True})
    assert cfg.vsv_self_teacher is True
    assert mod.build_state_config({"state_source": "teacher_probs"}).vsv_self_teacher is False
