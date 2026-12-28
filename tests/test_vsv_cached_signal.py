"""Tests for the cached-teacher-signal emulation.

With this enabled, the student consumes the teacher's top-k AFTER it has been made to look like a
precomputed cache: log-ratios snapped to a codebook (int4 / 8-bit). These tests pin (1) the pure
functions, (2) the off path is bit-exact, (3) the collator applies the transform and recomputes the
coverage diagnostic, and (4) build_state_config threads the two fields through (a field that is not
listed there is silently inert).
"""

from __future__ import annotations

import os
import sys
import tempfile

import numpy as np
import pytest
import torch


from olmo.config import PaddingDirection  # noqa: E402
from tests._paths import load_train_lift  # noqa: E402
from olmo.data.state_vector_collator import StateVectorDataCollator  # noqa: E402
from olmo.teacher_model import TeacherModelManager  # noqa: E402
from olmo.vsv import (  # noqa: E402
    apply_cached_teacher_signal,
    load_topk_codebook,
    quantise_topk_logits,
    rescale_head_mass,
    topk_coverage_per_sequence,
)



def _codebook_file(levels):
    d = tempfile.mkdtemp()
    p = os.path.join(d, f"cb{len(levels)}.npy")
    np.save(p, np.asarray(levels, np.float32))
    return p


# ---------------------------------------------------------------- pure functions
def test_quantise_snaps_logratio_to_codebook_and_keeps_top1_exact():
    cb = torch.tensor([0.0, 1.0, 2.0])
    vals = torch.tensor([[10.0, 9.4, 8.2, 7.9]])  # r = 0, 0.6, 1.8, 2.1 -> levels 0, 1, 2, 2
    out = quantise_topk_logits(vals, cb)
    assert torch.allclose(out, torch.tensor([[10.0, 9.0, 8.0, 8.0]]))
    assert out.dtype == vals.dtype
    # a bf16 input keeps its dtype and its top-1
    vb = vals.to(torch.bfloat16)
    ob = quantise_topk_logits(vb, cb)
    assert ob.dtype == torch.bfloat16 and ob[..., 0].item() == vb[..., 0].item()


def test_off_path_is_bit_exact_and_returns_the_same_tensor():
    vals = torch.randn(2, 3, 8)
    out = apply_cached_teacher_signal(vals, None, codebook=None)
    assert out is vals


def test_quantisation_preserves_the_kept_head_mass_when_lse_is_known():
    torch.manual_seed(1)
    vals, _ = torch.sort(torch.randn(4, 7, 64) * 3.0, dim=-1, descending=True)
    lse = torch.logsumexp(vals, dim=-1) + 0.05  # a head holding ~95% of the mass
    cb = torch.tensor([0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0])
    out = apply_cached_teacher_signal(vals, lse, codebook=cb)
    m_true = torch.exp(vals - lse[..., None]).sum(-1)
    m_out = torch.exp(out - lse[..., None]).sum(-1)
    assert torch.allclose(m_out, m_true, rtol=1e-4), (m_out - m_true).abs().max()
    assert torch.allclose(out[..., 0], vals[..., 0]), "the anchor stays exact"
    # non-anchor entries still sit on the codebook up to ONE common shift per position
    q = quantise_topk_logits(vals, cb)
    d = (out - q)[..., 1:]
    first = d[..., :1].expand_as(d)
    assert torch.allclose(d, first, atol=1e-4)
    # without the logsumexp there is nothing to rescale to, and the plain codebook values come back
    out = apply_cached_teacher_signal(vals, None, codebook=cb)
    assert torch.allclose(out, quantise_topk_logits(vals, cb))
    # direct: a head the codebook inflates past 1.0 is brought back to the true mass
    v = torch.tensor([[[0.0, -0.3, -0.3, -0.3]]])
    lse1 = torch.logsumexp(v, -1) + 0.02
    q1 = rescale_head_mass(v, v + torch.tensor([0.0, 0.25, 0.25, 0.25]), lse1)
    assert torch.allclose(
        torch.exp(q1 - lse1[..., None]).sum(-1), torch.exp(v - lse1[..., None]).sum(-1), rtol=1e-5
    )


def test_load_codebook_validates():
    good = _codebook_file([0.0, 0.5, 1.0, 2.0])
    cb = load_topk_codebook(good, 4)
    assert cb.dtype == torch.float32 and cb.numel() == 4
    with pytest.raises(ValueError):
        load_topk_codebook(good, 16)  # wrong level count
    with pytest.raises(ValueError):
        load_topk_codebook(_codebook_file([0.1, 0.5, 1.0]), 3)  # level 0 must be 0
    with pytest.raises(ValueError):
        load_topk_codebook(_codebook_file([0.0, 1.0, 0.5]), 3)  # not ascending


# ---------------------------------------------------------------- collator
V = 128


class _FakeTeacherModel:
    def __call__(self, input_ids, **kw):
        torch.manual_seed(0)
        table = torch.randn(V, V) * 3.0

        class Out:
            pass

        out = Out()
        out.logits = table[input_ids]
        return out


def _make_manager() -> TeacherModelManager:
    TeacherModelManager.reset()
    mgr = TeacherModelManager.__new__(TeacherModelManager)
    mgr._teacher_model = _FakeTeacherModel()
    mgr._is_olmo_native = True
    mgr._device = "cpu"
    return mgr


def _collator(**kw):
    c = StateVectorDataCollator(
        pad_direction=PaddingDirection.right, pad_token_id=1, vsv_top_k=8, **kw
    )
    c._teacher_manager = _make_manager()
    c._teacher_initialized = True
    return c


def test_collator_off_path_unchanged():
    items = [torch.randint(0, V, (11,)) for _ in range(3)]
    ref = _collator()(items)
    assert not _collator().cached_signal_active
    full = _collator()._teacher_manager._teacher_model(ref["input_ids"]).logits.float()
    ref_vals, _ = torch.topk(full, 8, dim=-1)
    assert torch.allclose(ref["vsv_logits"], ref_vals)


def test_collator_applies_quantisation_and_recomputes_coverage():
    cbp = _codebook_file([0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0])
    items = [torch.randint(0, V, (11,)) for _ in range(3)]
    base = _collator(vsv_return_logsumexp=True)(items)
    c = _collator(vsv_return_logsumexp=True, vsv_quant_levels=8, vsv_quant_codebook=cbp)
    assert c.cached_signal_active
    b = c(items)
    vals, lse = b["vsv_logits"], b["vsv_logsumexp"]
    assert vals.shape == base["vsv_logits"].shape and torch.equal(b["vsv_indices"], base["vsv_indices"])
    # top-1 exact; every non-anchor entry sits on the codebook up to ONE per-position shift
    # (the head-mass rescale)
    assert torch.allclose(vals[..., 0], base["vsv_logits"][..., 0])
    cb = torch.as_tensor(np.load(cbp))
    q = quantise_topk_logits(base["vsv_logits"], cb)
    d = (vals - q)[..., 1:]
    ref = d.mean(dim=-1, keepdim=True).expand_as(d)
    assert torch.allclose(d, ref, atol=1e-4)
    # and the head mass equals the raw head's mass (the cache stores P exactly)
    p_base = torch.exp(base["vsv_logits"] - lse[..., None])
    p_out = torch.exp(vals - lse[..., None])
    assert torch.allclose(p_out.sum(-1), p_base.sum(-1), rtol=1e-4)
    # coverage diagnostic is recomputed on the transformed values
    exp_cov = topk_coverage_per_sequence(vals, lse, 8)
    assert torch.allclose(b["vsv_topk_coverage"], exp_cov)


def test_collator_validates_at_construction():
    with pytest.raises(ValueError):
        _collator(vsv_quant_levels=16)  # no codebook
    with pytest.raises(ValueError):
        _collator(vsv_quant_levels=16, vsv_quant_codebook=_codebook_file([0.0, 1.0]))  # wrong size


# ---------------------------------------------------------------- wiring
def test_build_state_config_threads_the_two_fields():
    mod = load_train_lift()
    cfg = mod.build_state_config(
        {"model_type": "state_vector", "vsv_quant_levels": 16, "vsv_quant_codebook": "/tmp/cb.npy"}
    )
    assert cfg.vsv_quant_levels == 16
    assert cfg.vsv_quant_codebook == "/tmp/cb.npy"
    d = mod.build_state_config({"model_type": "state_vector"})
    assert d.vsv_quant_levels == 0 and d.vsv_quant_codebook == ""


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
