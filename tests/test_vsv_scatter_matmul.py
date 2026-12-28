"""Tests for the scatter+matmul soft-token embedder (opt-in).

WHAT IS BEING CLAIMED. `VSVEmbedder.forward` computes a probability-weighted sum of k rows of the
(vocab, d_model) matrix. By default it gathers those k rows into a (..., k, d_model) intermediate --
26 GiB at training shapes -- and reduces it away. Scattering the same k probabilities into a
dense (N, V) row and multiplying by the matrix is the SAME function: the matmul's reduction over V
is the weighted sum, with the non-selected columns contributing zero.

Two things could still break that, and both are asserted here rather than argued:

  * **duplicate indices.** `Tensor.scatter_` keeps ONE value per (row, column); the gather form
    would ADD both. `torch.topk` cannot return duplicates, so this is a PRECONDITION of the
    rewrite rather than a property of it -- `test_duplicate_indices_are_the_precondition`
    documents the one input where the two forms legitimately disagree, so that a future change
    feeding non-topk indices in cannot silently mis-reduce.
  * **accumulation order.** The gather form reduces over k; the matmul reduces over V in fp32
    accumulators. Agreement is to reassociation only, so the identity is asserted in fp32/fp64,
    where rounding is ~1e-7 and a real error would show. In bf16 the question is not "how close"
    but "which is closer to the truth" -- see the note on the bars below.

The gradient into the embedding table is checked alongside the forward: production spends the
larger half of its time in that backward, so it is the half most likely to differ.

The default is OFF and `test_default_is_off_and_bit_exact` asserts the untouched path is
BIT-exact, not merely close -- a silent numerics change would exceed the differences being
measured.
"""


import torch
import torch.nn.functional as F


from olmo.config import ModelConfig
from olmo.state_vector_model import StateVectorConfig
from olmo.vsv import VSVEmbedder, probs_from_topk_logits, topk_logits

# Small enough to run on CPU in fp32/fp64, large enough that k << V (the regime the rewrite is for).
V, D, K = 512, 64, 8

# THE ACCEPTANCE BAR, and why it is not "rel. L2 <= 1e-3 in bf16".
#
# That bar is unattainable by construction. bf16 has an 8-bit mantissa, so
# `torch.finfo(torch.bfloat16).eps` is 7.8e-3; measured here at PRODUCTION shapes
# (V=100352, k=256, d=1024) the two forms differ by 2.56e-3 forward and 7.8e-4 gradient, i.e.
# **0.33 and 0.10 bf16-eps**. No two reduction orders over different axes can agree more tightly
# than one rounding step in the format they reduce in, so a 1e-3 bf16 bar tests the storage format,
# not the rewrite. Applied literally it would reject the change on the strength of arithmetic that
# is not in dispute.
#
# The two bars below discriminate instead:
#   FP32_REL_L2_MAX  -- the ALGEBRAIC identity, where rounding is ~1e-7 and a real error would show.
#                       This is where "is it the same function?" is actually answered.
#   bf16             -- not an absolute threshold but a COMPARISON: the scatter form must be no
#                       further from an fp32 reference than the default gather form.
#                       Measured, it is strictly CLOSER on both (fwd 2.84e-3 vs 3.28e-3, grad
#                       2.30e-3 vs 2.35e-3).
# A bf16 sanity ceiling of one full eps is kept so a genuine blunder still trips the test.
FP32_REL_L2_MAX = 1e-6
BF16_REL_L2_SANITY = torch.finfo(torch.bfloat16).eps  # 7.8e-3; one rounding step, not a precision claim


def _cfg() -> ModelConfig:
    return ModelConfig(d_model=D, n_heads=4, n_layers=2, vocab_size=V, embedding_size=V, init_device="cpu")


def _reference_gather(probs: torch.Tensor, indices: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
    """The default gather implementation, frozen."""
    p = probs.to(matrix.dtype)
    rows = F.embedding(indices, matrix)
    return (p.unsqueeze(-1) * rows).sum(dim=-2)


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a - b).float().norm() / b.float().norm().clamp_min(1e-20)).item()


def _real_topk(shape, k=K, temperature=1.0, seed=0):
    """Top-k probabilities + indices the way the model produces them, so indices are duplicate-free."""
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(*shape, V, generator=g)
    vals, idx = topk_logits(logits, k)
    return probs_from_topk_logits(vals, temperature), idx


# --------------------------------------------------------------------------------------------
def test_config_flag_defaults_off_and_is_wired():
    """The flag exists on StateVectorConfig, defaults to the current behaviour, and reaches the
    embedder through build_state_config."""
    assert StateVectorConfig().vsv_embed_scatter_matmul is False

    from tests._paths import load_train_lift


    build_state_config = load_train_lift().build_state_config

    default = build_state_config({"state_source": "teacher_probs"})
    assert default.vsv_embed_scatter_matmul is False, "default must stay OFF"

    turned_on = build_state_config(
        {"state_source": "teacher_probs", "vsv_embed_scatter_matmul": True}
    )
    assert turned_on.vsv_embed_scatter_matmul is True, "--state_config.vsv_embed_scatter_matmul did not reach"

    emb = VSVEmbedder(_cfg(), mode="wte", scatter_matmul=True)
    assert emb.scatter_matmul is True
    assert VSVEmbedder(_cfg(), mode="wte").scatter_matmul is False, "constructor default must be OFF"
    print("[OK] vsv_embed_scatter_matmul: defaults off, wired through build_state_config")


def test_default_is_off_and_bit_exact():
    """With the flag off the output is BIT-identical to the frozen gather implementation."""
    torch.manual_seed(0)
    probs, idx = _real_topk((3, 5))
    matrix = torch.randn(V, D)

    emb = VSVEmbedder(_cfg(), mode="wte")
    got = emb(probs, idx, matrix=matrix)
    want = _reference_gather(probs, idx, matrix)

    assert torch.equal(got, want), f"default path drifted: max|d| = {(got - want).abs().max():.3e}"
    print("[OK] flag off: bit-exact against the frozen gather implementation")


def test_forward_matches_gather_in_fp32_and_fp64():
    """Algebraic identity: in fp64 the two forms agree to floating-point noise, which is what
    distinguishes 'same function' from 'close enough at low precision'."""
    torch.manual_seed(0)
    probs, idx = _real_topk((2, 7))
    gather = VSVEmbedder(_cfg(), mode="wte")
    scatter = VSVEmbedder(_cfg(), mode="wte", scatter_matmul=True)

    for dtype, tol in ((torch.float64, 1e-12), (torch.float32, FP32_REL_L2_MAX)):
        matrix = torch.randn(V, D, dtype=dtype)
        want = gather(probs.to(dtype), idx, matrix=matrix)
        got = scatter(probs.to(dtype), idx, matrix=matrix)
        rel = _rel_l2(got, want)
        assert rel < tol, f"{dtype}: rel L2 {rel:.3e} >= {tol:.0e}"
        print(f"[OK] forward {str(dtype):<16s} rel L2 = {rel:.3e}")


def test_bf16_is_no_less_faithful_than_the_gather_form():
    """bf16, on the soft token AND the gradient into the embedding table.

    The claim under test is NOT "the two agree to 1e-3" -- see the note on the bars above; it is
    the one that bears on adoption: **against an fp32 reference the scatter form is at least as
    accurate as the default gather form**. Both are compared to the same fp32
    recomputation, so "which is closer to the truth" is answerable rather than just "do they
    agree".
    """
    torch.manual_seed(0)
    probs, idx = _real_topk((2, 9))
    base = torch.randn(V, D)
    upstream = torch.randn(2, 9, D, dtype=torch.bfloat16)

    def run(scatter: bool, dtype):
        emb = VSVEmbedder(_cfg(), mode="wte", scatter_matmul=scatter)
        matrix = base.to(dtype).detach().requires_grad_(True)
        out = emb(probs.to(dtype), idx, matrix=matrix)
        assert out.dtype == dtype, f"expected {dtype} out, got {out.dtype}"
        out.backward(upstream.to(dtype))
        return out.detach().float(), matrix.grad.detach().float()

    gather_bf16, gather_grad_bf16 = run(False, torch.bfloat16)
    scatter_bf16, scatter_grad_bf16 = run(True, torch.bfloat16)
    ref, ref_grad = run(False, torch.float32)  # the fp32 reference both are judged against

    assert ref_grad.abs().max() > 0, "reference gradient is all zeros -- the comparison is vacuous"

    fwd_disagree = _rel_l2(scatter_bf16, gather_bf16)
    grad_disagree = _rel_l2(scatter_grad_bf16, gather_grad_bf16)
    assert fwd_disagree <= BF16_REL_L2_SANITY, f"bf16 forward rel L2 {fwd_disagree:.3e} exceeds one bf16 eps"
    assert grad_disagree <= BF16_REL_L2_SANITY, f"bf16 grad rel L2 {grad_disagree:.3e} exceeds one bf16 eps"

    fwd_gather_err, fwd_scatter_err = _rel_l2(gather_bf16, ref), _rel_l2(scatter_bf16, ref)
    grad_gather_err, grad_scatter_err = _rel_l2(gather_grad_bf16, ref_grad), _rel_l2(scatter_grad_bf16, ref_grad)
    assert fwd_scatter_err <= fwd_gather_err, (
        f"scatter forward is LESS faithful than the gather form: {fwd_scatter_err:.3e} > {fwd_gather_err:.3e}"
    )
    assert grad_scatter_err <= grad_gather_err, (
        f"scatter gradient is LESS faithful than the gather form: {grad_scatter_err:.3e} > {grad_gather_err:.3e}"
    )
    print(
        f"[OK] bf16 vs fp32 reference -- forward: scatter {fwd_scatter_err:.3e} <= gather {fwd_gather_err:.3e}; "
        f"grad: scatter {grad_scatter_err:.3e} <= gather {grad_gather_err:.3e}"
    )
    print(
        f"     (the two bf16 forms differ by {fwd_disagree:.3e} fwd / {grad_disagree:.3e} grad = "
        f"{fwd_disagree / BF16_REL_L2_SANITY:.2f} / {grad_disagree / BF16_REL_L2_SANITY:.2f} bf16-eps)"
    )


def test_gradient_reaches_only_the_selected_rows():
    """The scatter form multiplies by the WHOLE table; the gradient must still be zero on every
    row outside the top-k support, or it would be silently training unselected embeddings."""
    torch.manual_seed(0)
    probs, idx = _real_topk((2, 4))
    matrix = torch.randn(V, D, requires_grad=True)
    emb = VSVEmbedder(_cfg(), mode="wte", scatter_matmul=True)
    emb(probs, idx, matrix=matrix).sum().backward()

    touched = torch.zeros(V, dtype=torch.bool)
    touched[idx.reshape(-1).unique()] = True
    assert matrix.grad[~touched].abs().max() == 0, "gradient leaked to rows outside the top-k support"
    assert matrix.grad[touched].abs().max() > 0, "selected rows got no gradient"
    print(f"[OK] gradient confined to the {int(touched.sum())} selected rows of {V}")


def test_wte_mode_and_the_dense_fallback():
    """`wte` takes a passed-in matrix, and indices=None must still take the plain
    `probs @ matrix` path in both variants."""
    torch.manual_seed(0)
    probs, idx = _real_topk((2, 3))
    matrix = torch.randn(V, D)

    want = VSVEmbedder(_cfg(), mode="wte")(probs, idx, matrix=matrix)
    got = VSVEmbedder(_cfg(), mode="wte", scatter_matmul=True)(probs, idx, matrix=matrix)
    assert _rel_l2(got, want) < 1e-6, f"rel L2 {_rel_l2(got, want):.3e}"

    dense = torch.softmax(torch.randn(2, 3, V), dim=-1)
    d_ref = VSVEmbedder(_cfg(), mode="wte")(dense, None, matrix=matrix)
    d_new = VSVEmbedder(_cfg(), mode="wte", scatter_matmul=True)(dense, None, matrix=matrix)
    assert torch.equal(d_ref, d_new), "dense (indices=None) path must be untouched by the flag"
    print("[OK] wte mode agrees; dense fallback bit-identical")


def test_leading_dims_are_agnostic():
    """Shape-agnostic over leading dims, per the module docstring -- a future (B, T, n_states, k)
    channel axis must not need a second implementation."""
    torch.manual_seed(0)
    matrix = torch.randn(V, D)
    gather = VSVEmbedder(_cfg(), mode="wte")
    scatter = VSVEmbedder(_cfg(), mode="wte", scatter_matmul=True)

    for shape in ((11,), (2, 3), (2, 3, 4)):
        probs, idx = _real_topk(shape)
        want = gather(probs, idx, matrix=matrix)
        got = scatter(probs, idx, matrix=matrix)
        assert got.shape == (*shape, D), f"{shape}: got shape {tuple(got.shape)}"
        assert _rel_l2(got, want) < 1e-6, f"{shape}: rel L2 {_rel_l2(got, want):.3e}"
    print("[OK] leading dims (N,) / (B,T) / (B,T,S) all agree and keep their shape")


def test_duplicate_indices_are_the_precondition():
    """Documents the ONE input where the two forms legitimately differ. `torch.topk` never returns
    duplicates, so this cannot arise from the production path -- it is asserted so that anyone who
    later feeds hand-built indices in finds this test rather than a silent mis-reduction."""
    probs = torch.tensor([[0.25, 0.75]])
    idx = torch.tensor([[3, 3]])  # deliberate duplicate
    matrix = torch.randn(V, D)

    gathered = VSVEmbedder(_cfg(), mode="wte")(probs, idx, matrix=matrix)
    scattered = VSVEmbedder(_cfg(), mode="wte", scatter_matmul=True)(probs, idx, matrix=matrix)

    # gather ADDS both (0.25+0.75 = 1.0 * row 3); scatter_ keeps the LAST (0.75 * row 3).
    assert torch.allclose(gathered, matrix[3].unsqueeze(0), atol=1e-6)
    assert torch.allclose(scattered, 0.75 * matrix[3].unsqueeze(0), atol=1e-6)
    assert not torch.allclose(gathered, scattered)

    # ...and the production path cannot produce that input.
    _, real_idx = _real_topk((4, 8))
    srt, _ = real_idx.sort(dim=-1)
    assert int((srt[..., 1:] == srt[..., :-1]).sum()) == 0, "topk returned duplicate indices"
    print("[OK] duplicates diverge by design; topk_logits never produces them")


def test_model_level_forward_agrees():
    """End of the wire, not the middle of it.

    Every test above exercises `VSVEmbedder` directly. That proves the kernel is right and proves
    nothing about whether `StateVectorOLMo` actually passes the flag down -- a constructor that
    dropped it would leave all of them green while training silently ran the gather path. So this
    builds two real models from the same seed, one per setting, and drives a full
    `vsv_state_from_logits` -> fused -> forward pass over real top-k, asserting the logits agree.
    """
    from olmo.state_vector_model import StateVectorOLMo

    mcfg = ModelConfig(
        d_model=D,
        n_heads=4,
        n_layers=2,
        vocab_size=V,
        embedding_size=V,
        max_sequence_length=16,
        init_device="cpu",
        weight_tying=True,
    )

    def build(scatter: bool):
        torch.manual_seed(7)  # same init for both, so any difference is the embedder's
        scfg = StateVectorConfig(
            state_source="teacher_probs",
            vsv_embedding_mode="wte",
            vsv_top_k=K,
            vsv_temperature=1.0,
            vsv_kd_lambda=0.0,
            vsv_embed_scatter_matmul=scatter,
        )
        model = StateVectorOLMo(mcfg, scfg, init_params=True)
        # .eval() is load-bearing, not hygiene. ModelConfig defaults every dropout to 0.1, so in
        # train mode the two models draw INDEPENDENT dropout masks and the logits differ by ~0.76
        # rel L2 -- a difference that has nothing to do with the embedder and would read as a
        # catastrophic bug. (The production configs set all three to 0.0; the dataclass default
        # does not.)
        return model.eval()

    gather_model, scatter_model = build(False), build(True)
    assert gather_model.vsv_embedder.scatter_matmul is False
    assert scatter_model.vsv_embedder.scatter_matmul is True, "StateVectorOLMo dropped the flag"

    torch.manual_seed(3)
    ids = torch.randint(0, V, (2, 8))
    teacher_logits = torch.randn(2, 8, V)
    vals, idx = topk_logits(teacher_logits, K)

    with torch.no_grad():
        a = gather_model(input_ids=ids, vsv_logits=vals, vsv_indices=idx).logits
        b = scatter_model(input_ids=ids, vsv_logits=vals, vsv_indices=idx).logits
    rel = _rel_l2(b, a)
    assert rel < 1e-5, f"model-level logits diverge: rel L2 {rel:.3e}"
    print(f"[OK] StateVectorOLMo forward agrees end to end (logits rel L2 = {rel:.3e})")


def main():
    torch.manual_seed(0)
    test_config_flag_defaults_off_and_is_wired()
    test_default_is_off_and_bit_exact()
    test_forward_matches_gather_in_fp32_and_fp64()
    test_bf16_is_no_less_faithful_than_the_gather_form()
    test_gradient_reaches_only_the_selected_rows()
    test_wte_mode_and_the_dense_fallback()
    test_leading_dims_are_agnostic()
    test_duplicate_indices_are_the_precondition()
    test_model_level_forward_agrees()
    print("\nAll scatter+matmul embedder tests passed.")


if __name__ == "__main__":
    main()
