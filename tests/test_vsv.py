"""
Tests for the VSV (Vocabulary State Vector) building blocks in olmo/vsv.py and the
StateVectorConfig VSV fields.
"""


import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode


from olmo.state_vector_model import StateVectorConfig
from olmo.config import ModelConfig


def _make_model_config(d_model: int = 64, vocab: int = 128, weight_tying: bool = False) -> ModelConfig:
    return ModelConfig(
        d_model=d_model,
        n_heads=4,
        n_layers=2,
        mlp_hidden_size=d_model * 2,
        vocab_size=vocab,
        embedding_size=vocab,
        max_sequence_length=32,
        eos_token_id=0,
        pad_token_id=1,
        rope=True,
        weight_tying=weight_tying,
        init_device="cpu",
    )


def test_config_vsv_fields_defaults():
    cfg = StateVectorConfig()
    assert cfg.state_source == "teacher_probs"
    assert cfg.vsv_embedding_mode == "wte"
    assert cfg.vsv_temperature == 1.0
    assert cfg.vsv_top_k == 256
    assert cfg.vsv_kd_lambda == 0.0
    vsv = StateVectorConfig(state_source="teacher_probs", vsv_top_k=64, vsv_temperature=2.0)
    assert vsv.state_source == "teacher_probs" and vsv.vsv_top_k == 64
    print("[OK] StateVectorConfig VSV fields present with correct defaults")


def test_topk_prep():
    from olmo.vsv import probs_from_topk_logits, topk_logits

    torch.manual_seed(0)
    logits = torch.randn(2, 5, 128) * 3.0

    vals, idx = topk_logits(logits, 8)
    assert vals.shape == (2, 5, 8) and idx.shape == (2, 5, 8) and idx.dtype == torch.long

    # top_k <= 0 or >= V -> dense passthrough
    dense_vals, dense_idx = topk_logits(logits, -1)
    assert dense_idx is None and dense_vals is logits
    dense_vals, dense_idx = topk_logits(logits, 128)
    assert dense_idx is None

    # probs sum to 1 and softmax-over-top-k == full softmax renormalized over the same support
    probs = probs_from_topk_logits(vals, temperature=1.0)
    assert torch.allclose(probs.sum(-1), torch.ones(2, 5), atol=1e-5)
    full = F.softmax(logits.float(), dim=-1)
    gathered = full.gather(-1, idx)
    renorm = gathered / gathered.sum(-1, keepdim=True)
    assert torch.allclose(probs, renorm, atol=1e-5), "softmax over top-k must equal renormalized full softmax"

    # temperature changes probs but NOT the selected support (selection is temperature-invariant)
    vals_t, idx_t = topk_logits(logits, 8)
    assert torch.equal(idx, idx_t)
    probs_hot = probs_from_topk_logits(vals, temperature=4.0)
    assert not torch.allclose(probs, probs_hot)
    assert probs_hot.max() < probs.max() + 1e-6, "higher temperature must flatten the distribution"
    print("[OK] topk_logits/probs_from_topk_logits: shapes, renormalization, temperature invariance")


def test_vsv_embedder_modes():
    from olmo.vsv import VSVEmbedder, probs_from_topk_logits, topk_logits

    torch.manual_seed(1)
    cfg = _make_model_config()
    logits = torch.randn(2, 5, cfg.embedding_size)
    vals, idx = topk_logits(logits, 8)
    probs = probs_from_topk_logits(vals, temperature=1.0)
    matrix = torch.randn(cfg.embedding_size, cfg.d_model)

    # Sparse gather-weighted-sum == dense scatter reference, for a shared matrix
    emb = VSVEmbedder(cfg, mode="wte")
    out = emb(probs, idx, matrix=matrix)
    assert out.shape == (2, 5, cfg.d_model)
    dense_probs = torch.zeros(2, 5, cfg.embedding_size).scatter_(-1, idx, probs)
    ref = dense_probs @ matrix
    assert torch.allclose(out, ref, atol=1e-5), "sparse embedder must equal dense reference"

    # Dense path (indices=None)
    out_dense = emb(dense_probs, None, matrix=matrix)
    assert torch.allclose(out_dense, ref, atol=1e-5)

    # wte has no own params and requires the matrix argument
    assert len(list(emb.parameters())) == 0
    try:
        emb(probs, idx)
        raise RuntimeError("should have failed without matrix")
    except AssertionError:
        pass

    # shape-agnostic over leading dims (future multi-VSV channel axis)
    probs4 = probs.unsqueeze(2).expand(2, 5, 3, 8)
    idx4 = idx.unsqueeze(2).expand(2, 5, 3, 8)
    out4 = emb(probs4, idx4, matrix=matrix)
    assert out4.shape == (2, 5, 3, cfg.d_model)
    assert torch.allclose(out4[:, :, 0], out, atol=1e-5)

    # any mode but "wte" rejected
    for bad in ("bogus", "separate", "unembed_t"):
        try:
            VSVEmbedder(cfg, mode=bad)
            raise RuntimeError(f"should have failed on mode {bad!r}")
        except ValueError:
            pass
    print("[OK] VSVEmbedder: sparse==dense reference, wte only, leading-dim agnostic")


class _RecordLargestFp32(TorchDispatchMode):
    """Records the numel of the largest float32 tensor any aten op produces inside the block."""

    def __init__(self):
        self.max_numel = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        stack = [out]
        while stack:
            item = stack.pop()
            if isinstance(item, torch.Tensor):
                if item.dtype == torch.float32:
                    self.max_numel = max(self.max_numel, item.numel())
            elif isinstance(item, (tuple, list)):
                stack.extend(item)
        return out


# ---------------------------------------------------------------------------------------------
# The aggregated-tail KL. Battery T1-T4, plus the guards.
# ---------------------------------------------------------------------------------------------


def _dense_kl_reference(student, teacher, labels, temperature):
    """T^2 * KL(teacher || student) over the FULL vocabulary, in float64.

    The reference every bound in T1/T2 is taken against. Written here rather than imported so
    that a change to the shipped code cannot move the thing it is being measured against.
    """
    s = student[..., :-1, :].double()
    t = teacher[..., :-1, :].double()
    slp = F.log_softmax(s / temperature, dim=-1)
    tlp = F.log_softmax(t / temperature, dim=-1)
    kl = (tlp.exp() * (tlp - slp)).sum(-1)
    mask = (labels != -100).double()
    return (temperature**2) * (kl * mask).sum()


def _aggtail_reference(student, teacher_vals, idx, teacher_lse, labels, temperature):
    """A DIFFERENTIABLE pure-torch aggregated-tail KL, for gradcheck in T4.

    Straight from the mathematical definition, with no guards and no custom backward: autograd
    supplies the gradient the shipped closed form must reproduce.
    """
    s = torch.gather(student[..., :-1, :], -1, idx[..., :-1, :])
    t = teacher_vals[..., :-1, :]
    A_t = teacher_lse[..., :-1]
    a_t = torch.logsumexp(t / temperature, dim=-1)
    A_s = torch.logsumexp(student[..., :-1, :] / temperature, dim=-1)
    a_s = torch.logsumexp(s / temperature, dim=-1)
    d_t, d_s = A_t - a_t, A_s - a_s
    P = torch.exp(-d_t)
    log_pt = t / temperature - A_t.unsqueeze(-1)
    head = (log_pt.exp() * ((t - s) / temperature)).sum(-1) - P * (A_t - A_s)
    tail = (1 - P) * (torch.log(-torch.expm1(-d_t)) - torch.log(-torch.expm1(-d_s)))
    mask = (labels != -100).to(head.dtype)
    return (temperature**2) * ((head + tail) * mask).sum()


def _plain_truncated_reference(student, teacher_vals, idx, teacher_lse, labels, temperature):
    """The REJECTED objective: a plain non-renormalized truncation, with NO aggregated tail.

    DELIBERATELY DUPLICATED HERE AND IMPORTED FROM NOWHERE. If this called into olmo.vsv, a
    later "cleanup" that made the two agree would silently disarm T2 and T3 -- which are the
    only tests that tell the two objectives apart, because T1 passes on both.
    """
    s = torch.gather(student[..., :-1, :].double(), -1, idx[..., :-1, :])
    t = teacher_vals[..., :-1, :].double()
    A_t = teacher_lse[..., :-1].double()
    A_s = torch.logsumexp(student[..., :-1, :].double() / temperature, dim=-1)
    log_pt = t / temperature - A_t.unsqueeze(-1)
    log_ps = s / temperature - A_s.unsqueeze(-1)
    per_pos = (log_pt.exp() * (log_pt - log_ps)).sum(-1)
    mask = (labels != -100).double()
    return (temperature**2) * (per_pos * mask).sum()


def _aggtail_case(B=2, T=6, V=64, seed=0, dtype=torch.float64, temperature=2.0):
    """A reproducible (student, teacher, labels) triple with one masked position."""
    torch.manual_seed(seed)
    student = torch.randn(B, T, V, dtype=dtype)
    teacher = torch.randn(B, T, V, dtype=dtype) * 1.7
    labels = torch.randint(0, V, (B, T - 1))
    labels[0, 0] = -100  # exercise the ignore-index mask on both sides
    return student, teacher, labels, temperature


def _support(teacher, k, temperature):
    """(vals, idx, full-vocab teacher LSE at `temperature`) for a top-k support."""
    vals, idx = torch.topk(teacher, k, dim=-1)
    lse = torch.logsumexp(teacher / temperature, dim=-1)
    return vals, idx, lse


def test_aggtail_equals_dense_kl_at_k_equals_v():
    """T1 -- catches the k=V NaN trap, a missing (1-P) weight, and a dropped T^2.

    T1 DOES NOT DISCRIMINATE the aggregated form from the plain truncated one: at k=V the
    support is everything, the tail is empty and both equal the dense KL. T2/T3 are the tests
    that tell them apart.
    """
    from olmo.vsv import kd_loss_topk_aggtail

    student, teacher, labels, temp = _aggtail_case()
    vals, idx, lse = _support(teacher, teacher.shape[-1], temp)
    dense = _dense_kl_reference(student, teacher, labels, temp)

    got = kd_loss_topk_aggtail(student, vals, idx, lse, labels, temperature=temp, reduction="sum")
    assert torch.isfinite(got), f"k=V produced {got} -- the 0*inf tail guard is missing"
    assert torch.allclose(got.double(), dense, atol=1e-9), f"k=V agg {got.item()} != dense {dense.item()}"

    # The dense entry point (indices=None) must agree with the explicit identity support.
    got_none = kd_loss_topk_aggtail(student, teacher, None, lse, labels, temperature=temp, reduction="sum")
    assert torch.allclose(got_none.double(), dense, atol=1e-9), f"indices=None {got_none.item()} != {dense.item()}"
    print(f"[OK] T1 aggtail: equals dense KL at k=V ({got.item():.12f}) and on the indices=None path")


def test_aggtail_nan_guard_survives_both_paths():
    """T1's other half: at k=V the VALUE is finite AND so is the GRADIENT.

    Two guards are needed and a value-only assertion catches neither reliably: `torch.where`
    evaluates both branches, so a where() alone still yields NaN *gradients* from the untaken
    -inf branch. This asserts the gradient explicitly.
    """
    from olmo.vsv import kd_loss_topk_aggtail

    student, teacher, labels, temp = _aggtail_case()
    for k in (teacher.shape[-1], teacher.shape[-1] // 2):
        vals, idx, lse = _support(teacher, k, temp)
        x = student.clone().requires_grad_(True)
        loss = kd_loss_topk_aggtail(x, vals, idx, lse, labels, temperature=temp, reduction="sum")
        assert torch.isfinite(loss), f"k={k}: non-finite loss {loss}"
        loss.backward()
        assert x.grad is not None and torch.isfinite(x.grad).all(), f"k={k}: non-finite gradient"
        assert x.grad.abs().sum() > 0, f"k={k}: no gradient reached the student"
    print("[OK] T1 aggtail: value and gradient both finite at k=V (both NaN guards present)")


def test_aggtail_never_exceeds_dense_kl():
    """T2 -- catches a FLIPPED TAIL SIGN.

    The aggregated-tail KL is a KL on a COARSENING of the outcome space, so by the
    data-processing inequality it is a lower bound on the dense KL at every k.
    """
    from olmo.vsv import kd_loss_topk_aggtail

    student, teacher, labels, temp = _aggtail_case()
    V = teacher.shape[-1]
    dense = _dense_kl_reference(student, teacher, labels, temp)
    for k in (1, 2, 4, 8, 16, 32, V):
        vals, idx, lse = _support(teacher, k, temp)
        got = kd_loss_topk_aggtail(student, vals, idx, lse, labels, temperature=temp, reduction="sum").double()
        assert got <= dense + 1e-9, f"k={k}: agg {got.item()} EXCEEDS dense {dense.item()} -- tail sign?"
        assert got >= -1e-9, f"k={k}: agg {got.item()} is negative -- a KL cannot be"
    print(f"[OK] T2 aggtail: <= dense KL ({dense.item():.6f}) at every k, and non-negative")


def test_aggtail_is_monotone_nondecreasing_in_k():
    """T3 -- catches a wrong log1mexp branch, or swapped d_t/d_s.

    Raising k refines the partition (tokens move out of the aggregate bucket into their own
    cells), and refining a partition can only increase the KL.
    """
    from olmo.vsv import kd_loss_topk_aggtail

    student, teacher, labels, temp = _aggtail_case()
    V = teacher.shape[-1]
    ks = [1, 2, 4, 8, 16, 32, V]
    vals_by_k = []
    for k in ks:
        v, i, lse = _support(teacher, k, temp)
        vals_by_k.append(
            kd_loss_topk_aggtail(student, v, i, lse, labels, temperature=temp, reduction="sum").double().item()
        )
    for (k0, v0), (k1, v1) in zip(zip(ks, vals_by_k), zip(ks[1:], vals_by_k[1:])):
        assert v1 >= v0 - 1e-9, f"not monotone: k={k0} -> {v0:.9f} but k={k1} -> {v1:.9f}"
    print(f"[OK] T3 aggtail: monotone non-decreasing in k ({vals_by_k[0]:.4f} -> {vals_by_k[-1]:.4f})")


def test_aggtail_gradient_sums_to_zero_and_matches_autograd():
    """T4 -- catches a wrong `c` in the closed-form backward.

    Two independent checks: the per-position gradient must sum to zero (a shift of all logits
    leaves a softmax KL unchanged), and it must equal what autograd derives from the
    differentiable reference. Includes a -100 position, since the mask has to be applied
    identically in forward and backward.
    """
    from olmo.vsv import kd_loss_topk_aggtail

    student, teacher, labels, temp = _aggtail_case()
    V = teacher.shape[-1]
    for k in (4, 16, V):
        vals, idx, lse = _support(teacher, k, temp)

        a = student.clone().requires_grad_(True)
        kd_loss_topk_aggtail(a, vals, idx, lse, labels, temperature=temp, reduction="sum").backward()

        assert a.grad is not None
        per_pos = a.grad[..., :-1, :].sum(-1).abs().max().item()
        assert per_pos < 1e-10, f"k={k}: per-position gradients sum to {per_pos}, not zero"
        assert a.grad[..., -1, :].abs().max() == 0, f"k={k}: the unscored last position got a gradient"
        assert a.grad[0, 0].abs().max() == 0, f"k={k}: a -100 position got a gradient"

        # THE AUTOGRAD ORACLE IS ONLY VALID AWAY FROM k=V. `_aggtail_reference` is deliberately
        # unguarded -- it is what the shipped code must reproduce, not a second copy of its
        # guards -- so at k=V it evaluates 0 * (-inf - -inf) and returns NaN, which is precisely
        # the trap the shipped version exists to survive. Finiteness at k=V is asserted by
        # test_aggtail_nan_guard_survives_both_paths; the closed form is checked against autograd
        # everywhere the oracle is defined.
        if k < V:
            b = student.clone().requires_grad_(True)
            _aggtail_reference(b, vals, idx, lse, labels, temperature=temp).backward()
            assert b.grad is not None
            diff = (a.grad - b.grad).abs().max().item()
            assert diff < 1e-10, f"k={k}: closed-form gradient differs from autograd by {diff}"
        else:
            assert torch.isfinite(a.grad).all(), "k=V: the guarded closed form must stay finite"
    print("[OK] T4 aggtail: gradients sum to zero, mask respected, match autograd to 1e-10, finite at k=V")


def _saturated_student_case(boost, V=512, k=16, temp=2.0, seed=0):
    """A student that has pushed almost all of its mass onto the teacher's top-k.

    `boost` drives d_s = A_s - a_s toward zero, i.e. Q -> 1: the STUDENT's tail empties while the
    teacher's stays live. That is the corner the tail guard has to survive.
    """
    torch.manual_seed(seed)
    B, T = 1, 3
    teacher = torch.randn(B, T, V, dtype=torch.float64) * 1.7
    vals, idx = torch.topk(teacher, k, dim=-1)
    lse = torch.logsumexp(teacher / temp, dim=-1)
    labels = torch.randint(0, V, (B, T - 1))
    student = torch.randn(B, T, V, dtype=torch.float64)
    student.scatter_add_(-1, idx, torch.full_like(vals, float(boost)))
    return student, vals, idx, lse, labels, temp


def test_off_support_gradient_stays_head_only_when_the_student_tail_empties():
    """THE TAIL GUARD MUST BE SYMMETRIC -- it is the student's tail that blows the coefficient up.

    The off-support gradient is `T * q_u * c` with `c = P - Q(1-P)/(1-Q)`. As the STUDENT's tail
    empties, `1 - Q` underflows to zero, the clamp substitutes 1e-12, and `c` explodes by ~12
    orders of magnitude with a sign flip. Guarding only on the TEACHER's `d_t` never fires here.

    It is finite and never NaN, so nothing else catches it -- and the real damage is not the
    magnitude, it is that the forward has SATURATED (log1mexp clamps `d_s`) while the backward is
    still using the unclamped analytic `c`. The returned gradient is then not the gradient of the
    returned value, which is the one risk a custom autograd.Function exists to take on.

    Once `d_s` is clamped, `log1mexp(d_s)` is constant in the student's logits, so the tail term
    contributes NO gradient and the off-support coefficient is exactly the head's `P`. That is what
    this asserts.
    """
    from olmo.vsv import kd_loss_topk_aggtail

    student, vals, idx, lse, labels, temp = _saturated_student_case(boost=80.0)
    x = student.clone().requires_grad_(True)
    kd_loss_topk_aggtail(x, vals, idx, lse, labels, temperature=temp, reduction="sum").backward()

    # Rebuild P and q independently of the implementation.
    s_scored = student[..., :-1, :]
    A_s = torch.logsumexp(s_scored / temp, dim=-1)
    q = torch.exp(s_scored / temp - A_s.unsqueeze(-1))
    A_t, a_t = lse[..., :-1], torch.logsumexp(vals[..., :-1, :] / temp, dim=-1)
    P = torch.exp(-(A_t - a_t).clamp_min(0.0))
    mask = (labels != -100).to(q.dtype)

    head_only = temp * q * (P * mask).unsqueeze(-1)
    off = torch.ones_like(q, dtype=torch.bool).scatter_(-1, idx[..., :-1, :], False)
    got, want = x.grad[..., :-1, :][off], head_only[off]

    assert torch.isfinite(got).all(), "off-support gradient is not finite"
    scale = want.abs().max().clamp_min(1e-300)
    rel = (got - want).abs().max() / scale
    assert rel < 1e-6, (
        f"off-support gradient is not the head-only value once the student tail is clamped: "
        f"max|got|={got.abs().max().item():.3e} vs want {scale.item():.3e} (rel {rel.item():.3e})"
    )
    print("[OK] tail guard is symmetric: off-support gradient is head-only when the student tail empties")


def test_backward_matches_finite_differences_of_its_own_forward():
    """A custom Function must return the gradient OF THE VALUE IT RETURNED.

    T1-T4 cannot see a divergence here: T1/T2/T3 are value-only, and T4 compares against a
    separate analytic reference rather than against the shipped forward. Finite differences of the
    Function's own forward is the only oracle that pins the two together, and it is what detects an
    asymmetric guard (the forward saturating while the backward keeps moving).
    """
    from olmo.vsv import kd_loss_topk_aggtail

    for boost in (0.0, 30.0, 80.0):
        student, vals, idx, lse, labels, temp = _saturated_student_case(boost=boost)
        x = student.clone().requires_grad_(True)
        kd_loss_topk_aggtail(x, vals, idx, lse, labels, temperature=temp, reduction="sum").backward()

        off = torch.ones(student.shape[-1], dtype=torch.bool).scatter_(-1, idx[0, 0], False)
        probe = off.nonzero().flatten()[:3].tolist()
        # eps=1e-3, NOT something smaller. In the saturated regime `d = A - a` is a difference of
        # two nearly-equal fp64 numbers, so the LOSS VALUE loses precision and a central difference
        # gets WORSE as eps shrinks: measured rel err 1.1e-04 at eps=1e-3 rising to 8.4e-01 at
        # eps=1e-7. A smaller eps here reports a gradient bug that does not exist.
        eps = 1e-3
        for u in probe:
            hi, lo = student.clone(), student.clone()
            hi[0, 0, u] += eps
            lo[0, 0, u] -= eps
            f = lambda z: kd_loss_topk_aggtail(  # noqa: E731
                z, vals, idx, lse, labels, temperature=temp, reduction="sum"
            ).item()
            fd = (f(hi) - f(lo)) / (2 * eps)
            got = x.grad[0, 0, u].item()
            # Absolute tolerance: in the saturated regime the true derivative underflows and BOTH
            # sides are ~0, which is the agreement being asserted.
            assert abs(got - fd) < 1e-6 + 2e-3 * abs(fd), (
                f"boost={boost} u={u}: analytic {got:.6e} but the forward moves as {fd:.6e}"
            )
    print("[OK] backward agrees with finite differences of the shipped forward, saturated or not")


def test_bf16_backward_tracks_the_fp64_gradient_in_direction():
    """THE ONLY TEST OF THE BACKWARD IN A PRODUCTION DTYPE. T1-T4 all run in float64.

    The dense `q` is deliberately built in the student's dtype -- the returned gradient must match
    the input's dtype anyway, and it is the one dense allocation on the path. Cosine, not max
    relative error, is the metric that governs training: the max relative error sits exactly where
    the true gradient crosses zero (q_u == p_u), where a large relative error on a ~0 quantity says
    nothing. The bf16 STORAGE floor alone is ~1.6e-03 rel-L2 / 0.99999865 cosine, so the bar is set
    to catch a real regression without firing on rounding.
    """
    from olmo.vsv import kd_loss_topk_aggtail

    torch.manual_seed(5)
    B, T, V, k, temp = 2, 6, 1024, 64, 2.0
    teacher = torch.randn(B, T, V, dtype=torch.float64) * 1.7
    vals, idx = torch.topk(teacher, k, dim=-1)
    lse = torch.logsumexp(teacher / temp, dim=-1)
    labels = torch.randint(0, V, (B, T - 1))
    labels[0, 0] = -100
    student = torch.randn(B, T, V, dtype=torch.float64)

    ref = student.clone().requires_grad_(True)
    kd_loss_topk_aggtail(ref, vals, idx, lse, labels, temperature=temp, reduction="sum").backward()

    low = student.to(torch.bfloat16).clone().requires_grad_(True)
    kd_loss_topk_aggtail(
        low, vals.to(torch.bfloat16), idx, lse.float(), labels, temperature=temp, reduction="sum"
    ).backward()
    assert low.grad is not None and low.grad.dtype == torch.bfloat16, "gradient must come back in the input dtype"

    a, b = low.grad.double().flatten(), ref.grad.flatten()
    cos = torch.nn.functional.cosine_similarity(a, b, dim=0).item()
    rel_l2 = ((a - b).norm() / b.norm()).item()
    assert torch.isfinite(a).all(), "bf16 backward produced a non-finite gradient"
    assert cos > 0.9999, f"bf16 gradient direction drifted: cosine {cos:.8f}, rel-L2 {rel_l2:.3e}"
    print(f"[OK] bf16 backward: cosine {cos:.8f} vs fp64, rel-L2 {rel_l2:.3e}")


def test_aggtail_reports_the_min_tail_gap_for_diagnosis():
    """`min(d_s)` is the early-warning for the one regime this objective cannot compute in.

    `d_s = A_s - a_s` is the log of the student's OFF-support mass. As it goes to zero the student
    has pushed everything onto the teacher's top-k, and `d = A - a` loses its significant digits to
    cancellation -- the forward stops being able to move (measured: flat by `1 - Q ~ 1e-9`) while
    the analytic coefficient keeps going. The guard at `_TAIL_EPS` bounds the catastrophic end, but
    no threshold recovers precision that is already gone, so the answer is to WATCH the quantity
    rather than to clamp harder. Logged as train/KDMinTailGap.

    Asserted here: it is the true masked minimum, and it SHRINKS as the student saturates.
    """
    from olmo.vsv import kd_loss_topk_aggtail

    seen = []
    for boost in (0.0, 10.0, 30.0):
        student, vals, idx, lse, labels, temp = _saturated_student_case(boost=boost)
        stats = {}
        kd_loss_topk_aggtail(student, vals, idx, lse, labels, temperature=temp, reduction="sum", stats=stats)
        assert "min_d_s" in stats, "the loss did not report min_d_s"

        s_scored = student[..., :-1, :]
        A_s = torch.logsumexp(s_scored / temp, dim=-1)
        a_s = torch.logsumexp(torch.gather(s_scored, -1, idx[..., :-1, :]) / temp, dim=-1)
        d_s = (A_s - a_s).clamp_min(0.0)
        want = d_s[labels != -100].min()  # masked: an ignored position must not raise a false alarm
        got = stats["min_d_s"]
        assert torch.is_tensor(got), "min_d_s must stay a tensor -- .item() here is a per-microbatch sync"
        assert torch.allclose(got.double(), want.double(), atol=1e-12), f"{got.item()} != {want.item()}"
        seen.append(got.item())

    assert seen[0] > seen[1] > seen[2], f"min_d_s must fall as the student saturates, got {seen}"
    assert seen[-1] < 1e-3, "the saturated case should be well into the warning range"
    print(
        f"[OK] aggtail reports min_d_s (train/KDMinTailGap): {seen[0]:.3e} -> {seen[-1]:.3e} as the student saturates"
    )


def test_aggtail_reports_teacher_coverage_and_it_rises_with_k():
    """`P` IS the teacher's coverage AT THE KD SUPPORT, and it is the only honest wiring test for
    `vsv_kd_top_k`.

    train/VSVTopkCoverage cannot serve that role: the collator pins it to the INPUT support on
    purpose (`coverage_top_k=self.vsv_top_k`) so the metric means the same thing whatever the KD
    support, which means it reads IDENTICALLY at k=256 and k=2048 by design. `P` is computed
    inside the loss, so it is reported from there.

    Two properties: it equals the masked mean of `exp(-(A_t - a_t))`, and it RISES STRICTLY with
    the KD support -- the same data-processing argument as T3, since a wider support can only
    capture more of the teacher's mass.
    """
    from olmo.vsv import kd_loss_topk_aggtail

    torch.manual_seed(11)
    B, T, V, temp = 2, 6, 512, 2.0
    teacher = torch.randn(B, T, V, dtype=torch.float64) * 1.7
    student = torch.randn(B, T, V, dtype=torch.float64)
    labels = torch.randint(0, V, (B, T - 1))
    labels[0, 0] = -100  # an ignored position must not move a number people compare against 0.940
    lse = torch.logsumexp(teacher / temp, dim=-1)

    seen = []
    for k in (8, 32, 128, V):
        vals, idx = torch.topk(teacher, k, dim=-1)
        stats = {}
        kd_loss_topk_aggtail(student, vals, idx, lse, labels, temperature=temp, reduction="sum", stats=stats)
        assert "teacher_coverage" in stats, "the loss did not report the teacher coverage"
        got = stats["teacher_coverage"]
        assert torch.is_tensor(got), "must stay a tensor -- .item() here is a per-micro-batch sync"

        a_t = torch.logsumexp(vals[..., :-1, :] / temp, dim=-1)
        P = torch.exp(-(lse[..., :-1] - a_t).clamp_min(0.0))
        valid = labels != -100
        want = P[valid].mean()
        assert torch.allclose(got.double(), want.double(), atol=1e-12), f"{got.item()} != {want.item()}"
        assert "teacher_coverage_n" in stats and int(stats["teacher_coverage_n"]) == int(valid.sum())
        seen.append(got.item())

    assert all(b > a for a, b in zip(seen, seen[1:])), f"coverage must rise strictly with k, got {seen}"
    assert abs(seen[-1] - 1.0) < 1e-12, f"at k=V the support is everything, so P must be 1.0, got {seen[-1]}"
    print(
        f"[OK] aggtail reports teacher coverage (train/KDTeacherCoverage): {seen[0]:.4f} -> {seen[-1]:.4f} as k rises"
    )


def test_teacher_coverage_is_immune_to_garbage_at_masked_positions():
    """A non-finite `P` at an IGNORED position must not reach train/KDTeacherCoverage.

    WHY THIS IS PINNED. The masked sum is on a per-micro-batch path, so there is standing pressure
    to write it as the cheaper `(P * valid).sum()`, which needs no data-dependent output size and
    therefore no host sync. **That form is unsafe here**: `0 * NaN` is `NaN`, so a single bad
    position poisons the whole batch's metric.

    And `P` is not provably finite at masked positions. `P = exp(-(A_t - a_t).clamp_min(0))`, and
    `A_t - a_t` is `inf - inf = NaN` whenever the teacher's full-vocab LSE and its top-k LSE are
    both infinite -- which is what a padded position looks like if the teacher ever emits `-inf`
    logits there. Rather than argue about whether that is reachable, use a form that does not care:
    `torch.where` SELECTS, so a NaN in the branch it does not take is discarded, not multiplied.
    That is the same idiom `min_d_s` uses two lines above it.
    """
    from olmo.vsv import kd_loss_topk_aggtail

    torch.manual_seed(12)
    B, T, V, temp, k = 2, 6, 128, 2.0, 16
    teacher = torch.randn(B, T, V, dtype=torch.float64) * 1.7
    student = torch.randn(B, T, V, dtype=torch.float64)
    labels = torch.randint(0, V, (B, T - 1))
    labels[0, 0] = -100
    lse = torch.logsumexp(teacher / temp, dim=-1)

    vals, idx = torch.topk(teacher, k, dim=-1)
    clean_stats = {}
    kd_loss_topk_aggtail(student, vals, idx, lse, labels, temperature=temp, reduction="sum", stats=clean_stats)

    # Poison EXACTLY the position the labels ignore. Everything else is untouched, so the metric
    # must be bit-identical to the clean run.
    poisoned = lse.clone()
    poisoned[0, 0] = float("nan")
    bad_stats = {}
    kd_loss_topk_aggtail(
        student, vals, idx, poisoned, labels, temperature=temp, reduction="sum", stats=bad_stats
    )

    got = bad_stats["teacher_coverage"]
    assert torch.isfinite(got), f"a NaN at an IGNORED position reached the coverage metric: {got}"
    assert torch.equal(got, clean_stats["teacher_coverage"]), (
        "poisoning an ignored position changed the coverage metric: "
        f"{got.item()} vs {clean_stats['teacher_coverage'].item()}"
    )
    assert torch.isfinite(bad_stats["teacher_coverage_sum"]), "the masked SUM is contaminated"
    print("[OK] teacher coverage ignores a NaN planted at a masked position")


def test_aggtail_stats_are_opt_in():
    """No `stats` dict, no work: arms that do not log it must not pay for it."""
    from olmo.vsv import kd_loss_topk_aggtail

    student, vals, idx, lse, labels, temp = _saturated_student_case(boost=0.0)
    a = kd_loss_topk_aggtail(student, vals, idx, lse, labels, temperature=temp, reduction="sum")
    b = kd_loss_topk_aggtail(student, vals, idx, lse, labels, temperature=temp, reduction="sum", stats={})
    assert torch.equal(a, b), "collecting stats changed the loss"
    print("[OK] aggtail stats are opt-in and do not perturb the loss")


def test_t2_t3_reject_the_plain_truncated_form():
    """THE BATTERY HAS TEETH, and this is the test that proves it rather than asserting it.

    T1 passes on the plain truncated form too -- both equal the dense KL at k=V. So T2 and T3
    are the only discriminating tests, and this pins that they actually fire: the plain form
    must EXCEED the dense KL somewhere (violating T2) and must go DOWN with k somewhere
    (violating T3). If a future change made the shipped code plain-truncated, T2/T3 would fail;
    this test fails if T2/T3 could no longer tell the difference.
    """
    student, teacher, labels, temp = _aggtail_case()
    V = teacher.shape[-1]
    dense = _dense_kl_reference(student, teacher, labels, temp).item()
    ks = [1, 2, 4, 8, 16, 32, V]

    plain = []
    for k in ks:
        vals, idx, lse = _support(teacher, k, temp)
        plain.append(_plain_truncated_reference(student, vals, idx, lse, labels, temp).item())

    t2_violation = max(p - dense for p in plain)
    t3_violation = min(b - a for a, b in zip(plain, plain[1:]))
    assert t2_violation > 0, f"T2 no longer discriminates: plain form never exceeded dense (max {t2_violation})"
    assert t3_violation < 0, f"T3 no longer discriminates: plain form never decreased in k (min {t3_violation})"
    print(
        f"[OK] battery has teeth: the plain truncated form violates T2 by +{t2_violation:.3f} "
        f"and T3 by {t3_violation:.3f}"
    )


def test_log1mexp_two_branch_beats_naive_at_high_coverage():
    """log(1-P) needs a two-branch log1mexp, not log1p(-exp(-d)).

    At high coverage d -> 0 and `exp(-d)` rounds to 1.0 in fp32, so the naive form returns
    -inf (or loses every significant digit) exactly where the objective operates.
    """
    from olmo.vsv import log1mexp

    # THE OPERATING REGIME IS SMALL d. P = exp(-d) is the teacher's top-k coverage, measured at
    # 0.940 for this teacher, so production sits at d = -log(0.940) = 0.062 -- on the expm1 branch,
    # and heading toward 0 as coverage improves. That is exactly where the naive form dies.
    d64 = torch.tensor([1e-7, 1e-4, 1e-2, 0.062, 0.5, 0.6931471805599453], dtype=torch.float64)
    exact = torch.log(-torch.expm1(-d64))

    got = log1mexp(d64.float()).double()
    naive = torch.log1p(-torch.exp(-d64.float())).double()
    rel_two = ((got - exact).abs() / exact.abs()).max().item()
    rel_naive = ((naive - exact).abs() / exact.abs()).max().item()
    assert rel_two < 1e-6, f"two-branch log1mexp is inaccurate: rel err {rel_two}"
    assert rel_two < rel_naive / 100, f"two-branch ({rel_two:.2e}) not clearly better than naive ({rel_naive:.2e})"

    # At LARGE d the two forms agree and both lose the value: log(1 - exp(-30)) ~ -9.4e-14 is
    # below fp32's resolution around 1.0 either way. That is not a branch-quality failure and must
    # not be asserted as one -- d=30 means 1e-13 of the mass off-support, ~11 orders of magnitude
    # outside any coverage this teacher produces.
    big = torch.tensor([30.0], dtype=torch.float64)
    assert torch.equal(log1mexp(big.float()), torch.log1p(-torch.exp(-big.float()))), (
        "the two branches must agree in the large-d limit"
    )

    # And the branch point itself is continuous.
    ln2 = torch.tensor([0.6931471805599453 - 1e-6, 0.6931471805599453 + 1e-6], dtype=torch.float64)
    both = log1mexp(ln2)
    assert (both[1] - both[0]).abs() < 1e-5, "log1mexp is discontinuous at the ln2 branch point"
    print(f"[OK] log1mexp: two-branch rel err {rel_two:.2e} vs naive {rel_naive:.2e}, continuous at ln2")


def test_logsumexp_from_max_refuses_grad_enabled_callers():
    """THE COMPILE INVARIANT, enforced rather than remembered.

    `logsumexp_from_max` is `@torch.compile`d. Grad mode is part of dynamo's global-state guard,
    so a grad-enabled caller creates a SECOND compiled variant -- one that can first-compile on
    a micro-batch > 0, after a backward has populated `.grad`, and fail inside FSDP. Every legitimate caller is inside `@torch.no_grad()` or inside an
    `autograd.Function.forward` (which runs with grad disabled), so the assert costs nothing and
    converts a future violation into a crash at the first call instead of an NCCL-watchdog hang.
    """
    from olmo.vsv import logsumexp_from_max

    x = torch.randn(3, 5)
    m = x.amax(-1, keepdim=True)
    with torch.no_grad():
        ok = logsumexp_from_max(x, m, 1.0)
    assert torch.allclose(ok, torch.logsumexp(x, dim=-1), atol=1e-6)

    raised = False
    try:
        with torch.enable_grad():
            logsumexp_from_max(x, m, 1.0)
    except AssertionError:
        raised = True
    assert raised, "logsumexp_from_max accepted a grad-enabled caller -- the 508 invariant is unenforced"
    print("[OK] logsumexp_from_max: refuses grad-enabled callers (compile invariant enforced)")


def main():
    test_config_vsv_fields_defaults()
    test_topk_prep()
    test_vsv_embedder_modes()
    test_aggtail_equals_dense_kl_at_k_equals_v()
    test_aggtail_nan_guard_survives_both_paths()
    test_aggtail_never_exceeds_dense_kl()
    test_aggtail_is_monotone_nondecreasing_in_k()
    test_aggtail_gradient_sums_to_zero_and_matches_autograd()
    test_off_support_gradient_stays_head_only_when_the_student_tail_empties()
    test_backward_matches_finite_differences_of_its_own_forward()
    test_bf16_backward_tracks_the_fp64_gradient_in_direction()
    test_aggtail_reports_the_min_tail_gap_for_diagnosis()
    test_aggtail_reports_teacher_coverage_and_it_rises_with_k()
    test_aggtail_stats_are_opt_in()
    test_t2_t3_reject_the_plain_truncated_form()
    test_log1mexp_two_branch_beats_naive_at_high_coverage()
    test_logsumexp_from_max_refuses_grad_enabled_callers()
    print("\nAll VSV tests passed.")


if __name__ == "__main__":
    main()


def test_tail_saturated_frac_stays_informative_where_min_tail_gap_floors():
    """`KDMinTailGap` is an EXTREME and floors on one bad position; this is the LEVEL.

    `train/KDMinTailGap` is a MINIMUM over ~532k positions, so it hits its floor the instant a
    SINGLE one collapses. A run that starts from an already-sharp student can read exactly 0.0 from
    the first logged step, so the minimum is blind in the regime it is meant to detect.

    That floor is not a numerical failure: `log1mexp` clamps `d` at `_TAIL_EPS`, so `log1mexp(0)`
    is -27.63 rather than -inf, and the custom backward saturates where the forward does. The LOSS
    stays healthy; only the READOUT stops working.

    A fraction stays informative across the whole range. The decisive property is the first block
    below: one saturated position among many floors the MIN at 0.0 while the FRACTION reads 1/N.
    """
    from olmo.vsv import _TAIL_EPS, kd_loss_topk_aggtail

    torch.manual_seed(21)
    B, T, V, k, temp = 1, 9, 64, 8, 1.0
    teacher = torch.randn(B, T, V, dtype=torch.float64) * 1.5
    vals, idx = torch.topk(teacher, k, dim=-1)
    lse = torch.logsumexp(teacher / temp, dim=-1)
    labels = torch.randint(0, V, (B, T - 1))

    # A DIFFUSE student: mass everywhere, so no position is saturated.
    diffuse = torch.randn(B, T, V, dtype=torch.float64) * 0.1
    s = {}
    kd_loss_topk_aggtail(diffuse, vals, idx, lse, labels, temperature=temp, reduction="sum", stats=s)
    assert "tail_saturated_sum" in s, "the loss did not report the saturated fraction"
    frac_diffuse = (s["tail_saturated_sum"] / s["tail_saturated_n"]).item()
    assert frac_diffuse == 0.0, f"a diffuse student saturates nothing, got {frac_diffuse}"
    assert s["min_d_s"].item() > _TAIL_EPS, "sanity: the min must be off the floor here"

    # ONE saturated position among eight healthy ones: the case the metric exists for.
    mixed = diffuse.clone()
    mixed[0, 0, :] = -1e4
    mixed[0, 0, idx[0, 0]] = 10.0  # all mass on the teacher's support -> d_s collapses to 0
    s2 = {}
    kd_loss_topk_aggtail(mixed, vals, idx, lse, labels, temperature=temp, reduction="sum", stats=s2)
    n = int(s2["tail_saturated_n"])
    frac = (s2["tail_saturated_sum"] / s2["tail_saturated_n"]).item()
    assert s2["min_d_s"].item() <= _TAIL_EPS, "setup: that position should have collapsed"
    assert abs(frac - 1.0 / n) < 1e-9, f"one of {n} saturated must read {1.0 / n:.4f}, got {frac}"
    assert 0.0 < frac < 1.0, "the whole point: informative where the MIN has already floored"

    # FULLY saturated -> 1.0, so the metric spans the range rather than only leaving zero.
    sharp = torch.full((B, T, V), -1e4, dtype=torch.float64)
    sharp.scatter_(-1, idx, 10.0)
    s3 = {}
    kd_loss_topk_aggtail(sharp, vals, idx, lse, labels, temperature=temp, reduction="sum", stats=s3)
    assert abs((s3["tail_saturated_sum"] / s3["tail_saturated_n"]).item() - 1.0) < 1e-9

    # MASKED positions must not count in either the numerator or the denominator.
    labels_masked = labels.clone()
    labels_masked[0, 0] = -100  # ignore exactly the saturated position
    s4 = {}
    kd_loss_topk_aggtail(mixed, vals, idx, lse, labels_masked, temperature=temp, reduction="sum", stats=s4)
    assert int(s4["tail_saturated_n"]) == n - 1, "the denominator must drop the ignored position"
    assert (s4["tail_saturated_sum"] / s4["tail_saturated_n"]).item() == 0.0, (
        "the only saturated position was ignored, so the fraction must be 0"
    )

    # A NaN at an ignored position must not contaminate it. `<=` on NaN is False, so this is
    # NaN-safe by construction rather than by a guard -- pinned so the comparison is not
    # "simplified" into arithmetic later.
    poisoned = lse.clone()
    poisoned[0, 0] = float("nan")
    s5 = {}
    kd_loss_topk_aggtail(mixed, vals, idx, poisoned, labels_masked, temperature=temp, reduction="sum", stats=s5)
    got = (s5["tail_saturated_sum"] / s5["tail_saturated_n"]).item()
    assert got == got, f"a NaN at an ignored position reached the fraction: {got}"
    print(f"[OK] KDTailSaturatedFrac: 0.0 diffuse, {1.0 / n:.4f} with one of {n} saturated, 1.0 sharp")
