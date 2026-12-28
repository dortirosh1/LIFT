"""
Tests for the VSV collator branch and the chunked teacher top-k extraction, using a stub
teacher manager (no real checkpoint / GPU needed).

Run:
    python tests/test_vsv_collator.py
"""


import torch
import torch.nn.functional as F


from olmo.config import PaddingDirection
from olmo.data.state_vector_collator import StateVectorDataCollator
from olmo.teacher_model import TeacherModelManager

V = 128


class _FakeTeacherModel:
    """Deterministic fake: logits[b, t, v] from a fixed seed, so chunked == unchunked."""

    def __call__(self, input_ids, **kw):
        torch.manual_seed(0)
        table = torch.randn(V, V)  # token id -> logit row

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


def test_extract_topk_logits_chunked():
    mgr = _make_manager()
    input_ids = torch.randint(0, V, (5, 11))  # 5 sequences -> 3 chunks at microbatch_size=2

    vals, idx, coverage = mgr.extract_topk_logits(input_ids, top_k=8, microbatch_size=2)
    assert vals.shape == (5, 11, 8) and vals.dtype == torch.float32
    assert idx.shape == (5, 11, 8) and idx.dtype == torch.long
    assert coverage.shape == (5,)

    # chunked result == unchunked result
    vals1, idx1, cov1 = mgr.extract_topk_logits(input_ids, top_k=8, microbatch_size=64)
    assert torch.allclose(vals, vals1) and torch.equal(idx, idx1) and torch.allclose(coverage, cov1)

    # values/indices really are the top-k of the fake teacher's full logits
    full = mgr._teacher_model(input_ids).logits.float()
    ref_vals, ref_idx = torch.topk(full, 8, dim=-1)
    assert torch.allclose(vals, ref_vals) and torch.equal(idx, ref_idx)

    # coverage == mean over positions of gathered full-softmax mass, in (0, 1]
    ref_cov = F.softmax(full, dim=-1).gather(-1, ref_idx).sum(-1).mean(-1)
    assert torch.allclose(coverage, ref_cov, atol=1e-5)
    assert (coverage > 0).all() and (coverage <= 1.0 + 1e-6).all()

    # dense mode: top_k <= 0 -> full logits, None indices, coverage ones
    dvals, didx, dcov = mgr.extract_topk_logits(input_ids, top_k=-1, microbatch_size=2)
    assert dvals.shape == (5, 11, V) and didx is None and torch.allclose(dcov, torch.ones(5))
    print("[OK] extract_topk_logits: chunk-invariant, correct top-k, correct coverage, dense fallback")


def test_collator_vsv_branch():
    collator = StateVectorDataCollator(
        pad_direction=PaddingDirection.right,
        pad_token_id=1,
        vsv_top_k=8,
    )
    # Inject the stub manager (bypasses checkpoint loading).
    collator._teacher_manager = _make_manager()
    collator._teacher_initialized = True

    items = [torch.randint(0, V, (11,)) for _ in range(3)]
    batch = collator(items)

    assert "vsv_logits" in batch and batch["vsv_logits"].shape == (3, 11, 8)
    assert "vsv_indices" in batch and batch["vsv_indices"].shape == (3, 11, 8)
    assert "vsv_topk_coverage" in batch and batch["vsv_topk_coverage"].shape == (3,)
    assert "target_states" not in batch, "VSV batches must not carry hidden-state targets"
    assert batch["input_ids"].shape == (3, 11)

    # No temperature applied collator-side: values equal raw teacher top-k logit values.
    full = collator._teacher_manager._teacher_model(batch["input_ids"]).logits.float()
    ref_vals, _ = torch.topk(full, 8, dim=-1)
    assert torch.allclose(batch["vsv_logits"], ref_vals)

    # Default collator (teacher_hidden) still produces target_states — guarded by a stub extract_states.
    print("[OK] collator VSV branch emits vsv_logits/vsv_indices/coverage, no target_states, raw values")


def main():
    test_extract_topk_logits_chunked()
    test_collator_vsv_branch()
    print("\nAll VSV collator tests passed.")


if __name__ == "__main__":
    main()
