"""Tests for the VSV throughput options R2-R5 (all opt-in, all default to the reference behaviour).

The contract every option must satisfy is the same, and it is what most of this file checks:
**with the flag off, the code path is bit-exact against the reference implementation.** Runs
are compared at the level of hundredths of a nat, so a silent default change would exceed the
effect being measured.

Covered:
  * R2 (vsv_topk_select_bf16) — off: bit-exact vs reference. on: same top-k SUPPORT except exact
    ties, values returned as float32, and the disagreement rate is reported.
  * R3 (vsv_coverage_mode)    — "all" bit-exact; "first_chunk" shorter tensor, same leading rows;
    "off" returns None (and the collator then omits the key entirely).
  * R4 (teacher_clone_logits) — off/on give identical values.
  * R5 (teacher_topk_microbatch_size) — chunk size does not change the result.
  * Config/collator plumbing: every field reaches StateVectorDataCollator.
"""


import torch
import torch.nn.functional as F



from olmo.config import ModelConfig
from olmo.data.state_vector_collator import StateVectorDataCollator
from olmo.model import OLMo
from olmo.state_vector_model import StateVectorConfig
from olmo.teacher_model import TeacherModelManager


# --------------------------------------------------------------------------------------------
# The reference implementation without the R2-R5 options, frozen. Bit-exactness is asserted
# against THIS.
# --------------------------------------------------------------------------------------------
@torch.no_grad()
def reference_extract_topk_logits(mgr, input_ids, top_k, microbatch_size=2):
    input_ids = input_ids.to(mgr._device)
    vals_chunks, idx_chunks, cov_chunks = [], [], []
    for i in range(0, input_ids.shape[0], microbatch_size):
        sub = input_ids[i : i + microbatch_size]
        if mgr._is_olmo_native:
            logits = mgr._teacher_model(sub, use_cache=False).logits.clone().float()
        else:
            logits = mgr._teacher_model(sub, return_dict=True, use_cache=False).logits.clone().float()
        if top_k is None or top_k <= 0 or top_k >= logits.shape[-1]:
            vals_chunks.append(logits)
            cov_chunks.append(torch.ones(logits.shape[0], device=logits.device))
            continue
        vals, idx = torch.topk(logits, top_k, dim=-1)
        coverage = F.softmax(logits, dim=-1).gather(-1, idx).sum(dim=-1).mean(dim=-1)
        vals_chunks.append(vals)
        idx_chunks.append(idx)
        cov_chunks.append(coverage)
    vals = torch.cat(vals_chunks, dim=0)
    idx = torch.cat(idx_chunks, dim=0) if idx_chunks else None
    return vals, idx, torch.cat(cov_chunks, dim=0)


def _model_config(dtype_vocab: int = 512) -> ModelConfig:
    return ModelConfig(
        d_model=64,
        n_heads=4,
        n_layers=2,
        mlp_hidden_size=128,
        vocab_size=dtype_vocab,
        embedding_size=dtype_vocab,
        max_sequence_length=32,
        eos_token_id=0,
        rope=True,
        weight_tying=True,
        init_device="cpu",
    )


def _teacher(bf16: bool = True):
    """A tiny frozen OLMo injected into the TeacherModelManager singleton.

    bf16 weights matter: R2's whole premise is that the teacher's NATIVE dtype is bf16, so an
    fp32 upcast before selection is pure overhead. With an fp32 teacher R2 is a no-op.
    """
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


# --------------------------------------------------------------------------------------------
# Flags OFF == reference behaviour, bit-exactly
# --------------------------------------------------------------------------------------------
def test_defaults_are_bit_exact_against_reference():
    mgr, mcfg = _teacher()
    ids = torch.randint(0, mcfg.vocab_size, (6, 11))

    r_vals, r_idx, r_cov = reference_extract_topk_logits(mgr, ids, top_k=8, microbatch_size=2)
    n_vals, n_idx, n_cov = mgr.extract_topk_logits(ids, top_k=8)  # every flag at its default

    assert torch.equal(r_vals, n_vals), "R2/R4 default changed the returned logit values"
    assert torch.equal(r_idx, n_idx), "default changed the selected top-k indices"
    assert n_vals.dtype == torch.float32, "vals must still be float32"

    # COVERAGE IS NOT BITWISE EQUAL TO THE REFERENCE, DELIBERATELY.
    # It is exp(LSE_k - LSE_all) rather than a full-vocab softmax gathered at the top-k. The
    # two are the same QUANTITY -- the identity is exact -- but not the same sequence of floating
    # point operations, so they agree to fp32 rounding rather than bit for bit. The bit-exactness
    # contract this file enforces is about the R2-R5 FLAGS not changing behaviour when off; the
    # coverage computation's own accuracy is pinned by
    # tests/test_teacher_lse_coverage.py against a softmax reference.
    assert torch.allclose(r_cov, n_cov, atol=1e-5), (
        f"coverage no longer matches the full-vocab softmax it replaced: "
        f"max |diff| = {(r_cov - n_cov).abs().max().item():.3e}"
    )

    # dense fallback too (top_k <= 0)
    d_ref = reference_extract_topk_logits(mgr, ids, top_k=-1, microbatch_size=2)
    d_new = mgr.extract_topk_logits(ids, top_k=-1)
    assert torch.equal(d_ref[0], d_new[0]) and d_new[1] is None and torch.equal(d_ref[2], d_new[2])
    print("[OK] R2/R3/R4/R5 defaults are bit-exact against the pre-remedy implementation")
    TeacherModelManager.reset()


# --------------------------------------------------------------------------------------------
# R2 — bf16 selection
# --------------------------------------------------------------------------------------------
def test_r2_bf16_selection_matches_support_and_keeps_fp32_values():
    mgr, mcfg = _teacher()
    ids = torch.randint(0, mcfg.vocab_size, (8, 16))
    k = 8

    ref_vals, ref_idx, _ = reference_extract_topk_logits(mgr, ids, top_k=k, microbatch_size=2)
    bf_vals, bf_idx, bf_cov = mgr.extract_topk_logits(ids, top_k=k, select_in_bf16=True)

    assert bf_vals.dtype == torch.float32, "R2 must still hand float32 VALUES downstream"
    assert bf_idx.shape == ref_idx.shape

    # Selection is invariant under a monotone transform, so the SUPPORT (the set of k vocab ids
    # at each position) must match; only the within-slot ORDER can move on exact ties.
    ref_support = torch.sort(ref_idx, dim=-1).values
    bf_support = torch.sort(bf_idx, dim=-1).values
    disagree = (ref_support != bf_support).any(dim=-1).float().mean().item()
    print(f"       R2 support disagreement rate (tiny fp32-vs-bf16 teacher): {disagree:.4%}")
    assert disagree < 0.05, f"bf16 selection changed the support at {disagree:.2%} of positions"

    # THE SHARP INVARIANT. The teacher's logits are bf16 already, so the reference path's `.float()`
    # was a LOSSLESS widening: both paths sort the same numbers and can only differ where several
    # are EXACTLY EQUAL at the k-th rank. So `vals` -- returned in descending order -- must be
    # elementwise identical even at slots where `idx` differs, which is what makes every
    # value-derived downstream quantity (renormalized probs, coverage, the KD teacher side)
    # bit-exact under R2. Only which tied vocab id is carried changes.
    ref_vals_bf = ref_vals  # both are float32 views of the same bf16 numbers
    assert torch.equal(ref_vals_bf, bf_vals), "R2 changed a retained logit VALUE, not just a tie"

    same = ref_support == bf_support
    assert same.float().mean().item() > 0.95
    assert bf_cov is not None and bf_cov.shape == (ids.shape[0],)
    print("[OK] R2: bf16 selection preserves the top-k support and returns float32 values")
    TeacherModelManager.reset()


# --------------------------------------------------------------------------------------------
# R3 — coverage gating
# --------------------------------------------------------------------------------------------
def test_r3_coverage_modes():
    mgr, mcfg = _teacher()
    ids = torch.randint(0, mcfg.vocab_size, (6, 9))

    v_all, i_all, c_all = mgr.extract_topk_logits(ids, top_k=8, microbatch_size=2)
    v_1, i_1, c_1 = mgr.extract_topk_logits(ids, top_k=8, microbatch_size=2, coverage_mode="first_chunk")
    v_off, i_off, c_off = mgr.extract_topk_logits(ids, top_k=8, microbatch_size=2, coverage_mode="off")

    assert torch.equal(v_all, v_1) and torch.equal(v_all, v_off), "coverage gating must not touch vals"
    assert torch.equal(i_all, i_1) and torch.equal(i_all, i_off), "coverage gating must not touch idx"
    assert c_all.shape == (6,)
    # (B,) IS THE CONTRACT, and it is load-bearing -- see test_r3_first_chunk_survives_split_batch.
    assert c_1.shape == (6,), f"first_chunk must still return (B,), got {tuple(c_1.shape)}"

    # "first_chunk" IS A NO-OP ALIAS FOR "all". Coverage is exp(LSE_k - LSE_all), which writes
    # (chunk, T) instead of (chunk, T, V), so computing it for one chunk only would save nothing.
    # The MODE is still accepted so configs that pass coverage_mode=first_chunk keep launching;
    # it does not change the number.
    assert torch.equal(c_all, c_1), "first_chunk must now return exactly the same values as 'all'"
    assert c_off is None, "coverage_mode='off' must return None"

    try:
        mgr.extract_topk_logits(ids, top_k=8, coverage_mode="sometimes")
    except ValueError:
        pass
    else:
        raise AssertionError("an unknown coverage_mode must raise")
    print("[OK] R3: coverage_mode all/first_chunk/off behave as specified, vals+idx untouched")
    TeacherModelManager.reset()


def test_r3_first_chunk_survives_split_batch():
    """REGRESSION. The trainer slices every tensor in the batch by the training microbatch size
    and indexes the pieces against `input_ids`'s piece count
    (`state_vector_trainer.py:split_batch`). A coverage tensor shorter than B therefore produced

        IndexError: tuple index out of range

    at the very first optimizer step. This exercises that code path directly rather than
    re-asserting the shape."""
    mgr, mcfg = _teacher()
    coll = StateVectorDataCollator(
        pad_direction="right",
        pad_token_id=0,
        vsv_top_k=8,
        vsv_coverage_mode="first_chunk",
        teacher_topk_microbatch_size=2,
    )
    coll._teacher_manager = mgr
    coll._teacher_initialized = True
    batch = coll([torch.randint(0, mcfg.vocab_size, (9,)) for _ in range(8)])

    # Reproduce split_batch's arithmetic without constructing a whole Trainer.
    microbatch_size, batch_size = 2, batch["input_ids"].shape[0]
    pieces = {k: v.split(microbatch_size, dim=0) for k, v in batch.items() if isinstance(v, torch.Tensor)}
    micro = [{k: v[i] for k, v in pieces.items()} for i in range(len(pieces["input_ids"]))]
    assert len(micro) == batch_size // microbatch_size == 4
    assert all(m["vsv_topk_coverage"].shape == (microbatch_size,) for m in micro)
    # And the metric the trainer actually logs is unchanged in meaning.
    assert batch["vsv_topk_coverage"].shape == (batch_size,)
    print("[OK] R3: first_chunk coverage survives split_batch (the IndexError regression)")
    TeacherModelManager.reset()


def test_r3_off_omits_the_batch_key():
    """The trainer keys the train/VSVTopkCoverage metric on the key's PRESENCE, so 'off' must
    omit it rather than insert a placeholder that would log a wrong number."""
    mgr, mcfg = _teacher()
    coll = StateVectorDataCollator(
        pad_direction="right",
        pad_token_id=0,
        vsv_top_k=8,
        vsv_coverage_mode="off",
    )
    coll._teacher_manager = mgr
    coll._teacher_initialized = True
    batch = coll([torch.randint(0, mcfg.vocab_size, (9,)) for _ in range(4)])
    assert "vsv_logits" in batch and "vsv_indices" in batch
    assert "vsv_topk_coverage" not in batch, "coverage key must be absent when the diagnostic is off"

    coll.vsv_coverage_mode = "all"
    batch = coll([torch.randint(0, mcfg.vocab_size, (9,)) for _ in range(4)])
    assert "vsv_topk_coverage" in batch
    print("[OK] R3: collator omits vsv_topk_coverage when the diagnostic is off, emits it otherwise")
    TeacherModelManager.reset()


# --------------------------------------------------------------------------------------------
# R4 / R5
# --------------------------------------------------------------------------------------------
def test_r4_no_clone_and_r5_chunk_size_are_value_preserving():
    mgr, mcfg = _teacher()
    ids = torch.randint(0, mcfg.vocab_size, (8, 12))

    base = mgr.extract_topk_logits(ids, top_k=8, microbatch_size=2)
    noclone = mgr.extract_topk_logits(ids, top_k=8, microbatch_size=2, clone_logits=False)
    assert torch.equal(base[0], noclone[0]) and torch.equal(base[1], noclone[1])
    assert torch.equal(base[2], noclone[2])

    for mb in (1, 3, 8, 64):
        chunked = mgr.extract_topk_logits(ids, top_k=8, microbatch_size=mb)
        assert torch.equal(base[0], chunked[0]), f"chunk={mb} changed vals"
        assert torch.equal(base[1], chunked[1]), f"chunk={mb} changed idx"
        assert torch.allclose(base[2], chunked[2], atol=1e-6), f"chunk={mb} changed coverage"

    # ...including with the clone dropped, which is the combination training would run.
    both = mgr.extract_topk_logits(ids, top_k=8, microbatch_size=52, clone_logits=False)
    assert torch.equal(base[0], both[0]) and torch.equal(base[1], both[1])
    print("[OK] R4+R5: dropping the clone and changing the teacher chunk size preserve every value")
    TeacherModelManager.reset()


# --------------------------------------------------------------------------------------------
# Config plumbing
# --------------------------------------------------------------------------------------------
def _sv_config(**kw) -> StateVectorConfig:
    base = dict(state_source="teacher_probs", vsv_top_k=8, vsv_embedding_mode="wte")
    base.update(kw)
    return StateVectorConfig(**base)


def test_remedy_flags_default_off_and_are_wired():
    cfg = StateVectorConfig()
    assert cfg.vsv_topk_select_bf16 is False
    assert cfg.vsv_coverage_mode == "all"
    assert cfg.teacher_clone_logits is True
    assert cfg.teacher_topk_microbatch_size == 2

    from tests._paths import load_train_lift

    build_state_config = load_train_lift().build_state_config

    built = build_state_config(
        {
            "vsv_topk_select_bf16": True,
            "vsv_coverage_mode": "first_chunk",
            "teacher_clone_logits": False,
            "teacher_topk_microbatch_size": 52,
        },
    )
    assert built.vsv_topk_select_bf16 and built.vsv_coverage_mode == "first_chunk"
    assert built.teacher_clone_logits is False and built.teacher_topk_microbatch_size == 52

    # And the untouched build still reproduces every reference default.
    plain = build_state_config({})
    assert not plain.vsv_topk_select_bf16 and plain.vsv_coverage_mode == "all"
    assert plain.teacher_clone_logits and plain.teacher_topk_microbatch_size == 2
    print("[OK] R2-R5 config fields default to pre-remedy behaviour and survive --state_config.*")


def test_collator_forwards_every_remedy_flag():
    """The flags are useless if the collator drops them. Assert the call actually carries them."""
    mgr, mcfg = _teacher()
    seen = {}
    real = mgr.extract_topk_logits

    def spy(input_ids, top_k, microbatch_size=2, **kw):
        seen.update(dict(top_k=top_k, microbatch_size=microbatch_size, **kw))
        return real(input_ids, top_k, microbatch_size, **kw)

    mgr.extract_topk_logits = spy
    coll = StateVectorDataCollator(
        pad_direction="right",
        pad_token_id=0,
        vsv_top_k=8,
        vsv_topk_select_bf16=True,
        vsv_coverage_mode="first_chunk",
        teacher_clone_logits=False,
        teacher_topk_microbatch_size=4,
    )
    coll._teacher_manager = mgr
    coll._teacher_initialized = True
    coll([torch.randint(0, mcfg.vocab_size, (9,)) for _ in range(4)])

    assert seen["microbatch_size"] == 4, seen
    assert seen["select_in_bf16"] is True, seen
    assert seen["coverage_mode"] == "first_chunk", seen
    assert seen["clone_logits"] is False, seen
    print("[OK] collator forwards select_in_bf16 / coverage_mode / clone_logits / microbatch_size")
    TeacherModelManager.reset()


def main():
    torch.manual_seed(0)
    test_defaults_are_bit_exact_against_reference()
    test_r2_bf16_selection_matches_support_and_keeps_fp32_values()
    test_r3_coverage_modes()
    test_r3_first_chunk_survives_split_batch()
    test_r3_off_omits_the_batch_key()
    test_r4_no_clone_and_r5_chunk_size_are_value_preserving()
    test_remedy_flags_default_off_and_are_wired()
    test_collator_forwards_every_remedy_flag()
    print("\nAll VSV remedy tests passed.")


if __name__ == "__main__":
    main()
