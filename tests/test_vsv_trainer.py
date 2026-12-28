"""
Trainer-level tests for the VSV forward/loss path, using a bare object with borrowed
StateVectorTrainer methods (no optimizer/FSDP scaffolding needed).
"""

from types import MethodType, SimpleNamespace

import torch


from olmo.config import ModelConfig
from olmo.state_vector_model import StateVectorConfig, StateVectorOLMo
from olmo.state_vector_trainer import StateVectorTrainer
from olmo.train import cross_entropy_loss
from olmo.vsv import kd_loss_topk_aggtail, topk_logits


def _model():
    torch.manual_seed(0)
    mcfg = ModelConfig(
        d_model=64,
        n_heads=4,
        n_layers=2,
        mlp_hidden_size=128,
        vocab_size=128,
        embedding_size=128,
        max_sequence_length=32,
        eos_token_id=0,
        pad_token_id=1,
        rope=True,
        weight_tying=False,
        init_device="cpu",
        flash_attention=False,
    )
    scfg = StateVectorConfig(state_source="teacher_probs", vsv_top_k=8, vsv_kd_lambda=0.5)
    return StateVectorOLMo(mcfg, scfg), scfg


def _fake_trainer(model, scfg):
    ft = SimpleNamespace()
    ft.state_config = scfg
    ft.dist_model = model
    ft.model = model
    ft.loss_fn = cross_entropy_loss
    ft.get_labels = lambda batch: batch["input_ids"].clone()[..., 1:].contiguous()
    ft._is_vsv = True  # instance attr stands in for the class property
    ft.z_loss_multiplier = 1e-5  # ditto for Trainer.z_loss_multiplier
    ft._kd_min_tail_gap = None
    ft._kd_coverage_sum = None
    ft._kd_coverage_n = None
    # Seeded because the real forward WRITES these, and the double is a SimpleNamespace with no
    # class defaults. Deliberately not `getattr(self, ..., None)` on the trainer side: that would
    # make a genuinely missing field on the REAL trainer silently do nothing instead of failing.
    ft._kd_tail_sat_sum = None
    ft._kd_tail_sat_n = None
    ft._vsv_model_forward = MethodType(StateVectorTrainer._vsv_model_forward, ft)
    ft.state_vector_model_forward = MethodType(StateVectorTrainer.state_vector_model_forward, ft)
    return ft


def test_vsv_model_forward_losses():
    model, scfg = _model()
    model.eval()
    ft = _fake_trainer(model, scfg)

    torch.manual_seed(1)
    B, T, V = 2, 7, 128
    input_ids = torch.randint(2, V, (B, T))
    teacher_logits = torch.randn(B, T, V)
    vals, idx = topk_logits(teacher_logits, scfg.vsv_top_k)
    batch = {
        "input_ids": input_ids,
        "vsv_logits": vals,
        "vsv_indices": idx,
        "vsv_topk_coverage": torch.full((B,), 0.9),
        "vsv_logsumexp": torch.logsumexp(teacher_logits / scfg.kd_temperature, dim=-1),
    }

    ce, z, kd, logits = ft.state_vector_model_forward(batch, loss_reduction="sum", compute_z_loss=False)
    assert torch.isfinite(ce) and ce > 0
    assert z is None
    assert logits.shape == (B, T, V)

    # KD in the state-loss slot equals a direct kd_loss_topk_aggtail call at kd_temperature
    labels = ft.get_labels(batch)
    ref_kd = kd_loss_topk_aggtail(
        logits, vals, idx, batch["vsv_logsumexp"], labels, temperature=scfg.kd_temperature, reduction="sum"
    )
    assert torch.allclose(kd, ref_kd, atol=1e-4), f"slot KD {kd} != direct {ref_kd}"

    # vsv_kd_lambda = 0 -> zero KD tensor, and no student-side KD compute
    scfg0 = StateVectorConfig(state_source="teacher_probs", vsv_top_k=8, vsv_kd_lambda=0.0)
    model0 = _model()[0]
    model0.state_config = scfg0  # same weights, kd off
    ft0 = _fake_trainer(model0, scfg0)
    _, _, kd0, _ = ft0.state_vector_model_forward(batch, loss_reduction="sum", compute_z_loss=False)
    assert kd0.item() == 0.0
    print("[OK] _vsv_model_forward: CE finite, KD slot == kd_loss_topk_aggtail, zero when lambda=0")


def test_micro_batch_combine():
    # The combine rule: total = ce (+z) + vsv_kd_lambda * kd  (state-loss slot carries KD)
    model, scfg = _model()
    ft = _fake_trainer(model, scfg)
    ft.cfg = SimpleNamespace(softmax_auxiliary_loss=False)
    ft.train_micro_batch = MethodType(StateVectorTrainer.train_micro_batch, ft)

    torch.manual_seed(2)
    B, T, V = 2, 7, 128
    teacher_logits = torch.randn(B, T, V)
    vals, idx = topk_logits(teacher_logits, scfg.vsv_top_k)
    batch = {
        "input_ids": torch.randint(2, V, (B, T)),
        "vsv_logits": vals,
        "vsv_indices": idx,
        "vsv_logsumexp": torch.logsumexp(teacher_logits / scfg.kd_temperature, dim=-1),
    }

    n_tokens = B * (T - 1)
    loss, ce, z, kd = ft.train_micro_batch(batch, batch_size_in_tokens=n_tokens)
    expected = ce + scfg.vsv_kd_lambda * kd
    assert torch.allclose(loss, expected, atol=1e-6), f"combine {loss} != ce + lambda*kd {expected}"
    print("[OK] train_micro_batch combine: total = ce + vsv_kd_lambda * kd")


def main():
    test_vsv_model_forward_losses()
    test_micro_batch_combine()
    test_aggtail_arm_accumulates_the_min_tail_gap()
    print("\nAll VSV trainer tests passed.")


def test_aggtail_arm_accumulates_the_min_tail_gap():
    """The trainer must carry min(d_s) out of the loss so train_step can log train/KDMinTailGap.

    Accumulated as the running MINIMUM across the step's micro-batches and kept as a TENSOR: a
    `.item()` per micro-batch is a GPU sync in the hot path, and one per step is enough.
    """
    from olmo.state_vector_model import StateVectorConfig, StateVectorOLMo
    from olmo.vsv import topk_logits

    torch.manual_seed(4)
    B, T, V, K = 2, 7, 128, 8
    mcfg = _model()[0].config
    for form, expect in (("aggtail", True),):
        scfg = StateVectorConfig(state_source="teacher_probs", vsv_top_k=K, vsv_kd_lambda=0.5, vsv_kd_form=form)
        model = StateVectorOLMo(mcfg, scfg)
        model.eval()
        ft = _fake_trainer(model, scfg)
        teacher = torch.randn(B, T, V)
        vals, idx = topk_logits(teacher, K)
        batch = {
            "input_ids": torch.randint(2, V, (B, T)),
            "vsv_logits": vals,
            "vsv_indices": idx,
            "vsv_logsumexp": torch.logsumexp(teacher / scfg.kd_temperature, dim=-1),
        }
        ce, z, kd, logits = ft.state_vector_model_forward(batch, loss_reduction="sum")
        assert torch.isfinite(kd) and kd > 0
        if expect:
            assert ft._kd_min_tail_gap is not None, "aggtail arm did not record the tail gap"
            assert torch.is_tensor(ft._kd_min_tail_gap) and ft._kd_min_tail_gap.item() > 0
            assert ft._kd_coverage_sum is not None and ft._kd_coverage_n is not None, (
                "aggtail arm did not record the teacher coverage"
            )
            cov = (ft._kd_coverage_sum / ft._kd_coverage_n).item()
            assert 0.0 < cov <= 1.0, f"teacher coverage out of range: {cov}"
            # The LEVEL that accompanies the extreme above. `_kd_min_tail_gap` reduces by MINIMUM
            # and floors on one collapsed position; this reduces by SUM and keeps discriminating.
            assert ft._kd_tail_sat_sum is not None and ft._kd_tail_sat_n is not None, (
                "aggtail arm did not record the saturated fraction"
            )
            frac = (ft._kd_tail_sat_sum.float() / ft._kd_tail_sat_n).item()
            assert 0.0 <= frac <= 1.0, f"saturated fraction out of range: {frac}"
            assert int(ft._kd_tail_sat_n) == int(ft._kd_coverage_n), (
                "both metrics are means over the SAME valid mask, so their denominators must agree"
            )
    print("[OK] trainer accumulates min(d_s) and the saturated fraction")


if __name__ == "__main__":
    main()


def test_vsv_kd_form_defaults_to_aggtail():
    """The default (and only) KD form is the aggregated-tail one; any other value is refused."""
    import pytest

    assert StateVectorConfig(state_source="teacher_probs").vsv_kd_form == "aggtail"
    mcfg = _model()[0].config
    with pytest.raises(ValueError, match="vsv_kd_form"):
        StateVectorOLMo(mcfg, StateVectorConfig(state_source="teacher_probs", vsv_kd_form="renorm"))


def test_aggtail_default_requires_the_logsumexp_and_says_so():
    """An aggtail arm whose batch lacks the teacher logsumexp must fail LOUDLY, not silently.

    The launcher derives `vsv_return_logsumexp` from `vsv_kd_lambda`, so in training this cannot
    happen -- which is exactly why it needs a test: nothing else would notice if the derivation
    were removed, and the aggtail branch would then be reached with no logsumexp to read.
    """
    import pytest

    model, _ = _model()
    model.eval()
    scfg = StateVectorConfig(state_source="teacher_probs", vsv_top_k=8, vsv_kd_lambda=0.5)
    assert scfg.vsv_kd_form == "aggtail", "this test is about the DEFAULT; pin it if it moves"
    model.state_config = scfg
    ft = _fake_trainer(model, scfg)

    torch.manual_seed(1)
    B, T, V = 2, 7, 128
    teacher_logits = torch.randn(B, T, V)
    vals, idx = topk_logits(teacher_logits, scfg.vsv_top_k)
    batch = {
        "input_ids": torch.randint(2, V, (B, T)),
        "vsv_logits": vals,
        "vsv_indices": idx,
        "vsv_topk_coverage": torch.full((B,), 0.9),
    }  # NOTE: no "vsv_logsumexp" -- that is the point of the test

    with pytest.raises(ValueError, match=r"needs batch\['vsv_logsumexp'\]"):
        ft.state_vector_model_forward(batch, loss_reduction="sum", compute_z_loss=False)
