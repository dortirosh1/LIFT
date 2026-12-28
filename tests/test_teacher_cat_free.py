"""`extract_topk_logits` must not build its outputs with `torch.cat`.

WHY: A MEASURED TORCH BUG, NOT A STYLE PREFERENCE.

At `vsv_kd_top_k=2048` the teacher's index tensor can be legal in all ten per-chunk pieces and
garbage in the concatenation. This reproduces in pure torch with no OLMo in the path, on a
torch 2.9 NGC build, at the training shape:

    ten chunks of 52 x 1024 x k, int64
    k= 256   1.09 GB   torch.cat CLEAN     preallocate+copy_ CLEAN
    k= 512   2.18 GB   torch.cat CLEAN     preallocate+copy_ CLEAN
    k=1024   4.36 GB   torch.cat CLEAN     preallocate+copy_ CLEAN
    k=2048   8.72 GB   torch.cat CORRUPT   preallocate+copy_ CLEAN

Both variants held the chunks alive, so peak memory was identical and the copy MECHANISM was the only
variable. `torch.cat` is the fault; `copy_` into preallocated slices is not.

THE CORRUPTION PASSES A RANGE CHECK. A failing row spans exactly the expected value range and
fails only elementwise. It is a permutation within the correct value set.
Anyone tempted to "just assert the indices are in range" instead: that assertion passes.

WHAT IS PINNED HERE
  1. `_cat_chunks` reproduces `torch.cat(..., dim=0)` exactly, for every dtype and rank the teacher
     path emits, including a ragged final chunk.
  2. It NEVER returns an alias of an input, not even for a single chunk. `torch.cat` copies, and
     one caller (dense + `select_in_bf16` + an fp32 teacher) appends `logits.float()`, which is a
     NO-OP returning the teacher's own reusable buffer when the logits are already fp32. Under
     `clone_logits=False` that buffer is overwritten by the next forward. Aliasing it would be a
     silent data-corruption bug of exactly the kind this file is about.
  3. It releases each chunk as it copies, and the call site therefore frees `vals_chunks` before
     it allocates the `idx` destination. At k=2048 that is 4.36 GB not held across an 8.72 GB
     allocation. Asserted by weakref at the real call site, not by reading the code.
  4. `extract_topk_logits` returns bit-identical results to the `torch.cat` implementation it
     replaces, at several k, both selection dtypes, the dense path and a ragged microbatch.
"""

import sys
import weakref

import pytest
import torch


from olmo.config import ModelConfig
from olmo.model import OLMo
from olmo.teacher_model import TeacherModelManager, _cat_chunks


def _model_config(vocab: int = 512) -> ModelConfig:
    return ModelConfig(
        d_model=64,
        n_heads=4,
        n_layers=2,
        mlp_hidden_size=128,
        vocab_size=vocab,
        embedding_size=vocab,
        max_sequence_length=32,
        eos_token_id=0,
        rope=True,
        weight_tying=True,
        init_device="cpu",
    )


def _teacher(bf16: bool = True):
    """A tiny frozen OLMo injected into the TeacherModelManager singleton."""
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


# ---------------------------------------------------------------------------------------------
# 1. It is torch.cat, exactly
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.int64, torch.float16])
@pytest.mark.parametrize(
    "rows,tail",
    [
        ([4, 4, 4], (7, 5)),  # 3-D, like vals/idx  (chunk_b, T, k)
        ([4, 4, 3], (7, 5)),  # ragged final chunk -- the real batch is 520 = 10 x 52, but a
        #                        microbatch that does not divide the batch is legal and reachable
        ([5, 2], (11,)),  # 2-D, like lse  (chunk_b, T)
        ([5, 2, 1], ()),  # 1-D, like coverage  (chunk_b,)
        ([6], (3,)),  # SINGLE chunk -- the aliasing trap
    ],
)
def test_cat_chunks_matches_torch_cat(dtype, rows, tail):
    if dtype == torch.int64:
        chunks = [torch.randint(0, 1000, (r, *tail), dtype=dtype) for r in rows]
    else:
        chunks = [torch.randn(r, *tail).to(dtype) for r in rows]
    ref = torch.cat([c.clone() for c in chunks], dim=0)
    got = _cat_chunks([c.clone() for c in chunks])
    assert got is not None
    assert got.dtype == ref.dtype and got.shape == ref.shape
    # `torch.equal` and not `allclose`: this is a copy, so it must be bit-identical. An
    # `allclose` here would hide precisely the kind of fault the file exists to prevent.
    assert torch.equal(got, ref), f"{dtype} rows={rows}: not bit-identical to torch.cat"


def test_cat_chunks_returns_none_on_empty():
    """The `idx_chunks` list is empty on the dense path, where the caller must get None."""
    assert _cat_chunks([]) is None


# ---------------------------------------------------------------------------------------------
# 2. Never an alias -- including the single-chunk shortcut nobody should add
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("n", [1, 2, 5])
def test_cat_chunks_never_aliases_an_input(n):
    """A tempting `if len(chunks) == 1: return chunks[0]` would pass every equality test above
    and silently alias the teacher's reusable output buffer under `clone_logits=False`."""
    chunks = [torch.arange(6 * (i + 1), dtype=torch.float32).reshape(-1, 3) for i in range(n)]
    keep = [c for c in chunks]  # the caller's own references, as the teacher path has
    out = _cat_chunks(chunks)
    assert out is not None
    for c in keep:
        assert out.data_ptr() != c.data_ptr(), "output aliases an input chunk"
    # Mutating an input after the fact must not change the output.
    before = out.clone()
    for c in keep:
        c.fill_(-999.0)
    assert torch.equal(out, before), "output tracks an input chunk's storage"


# ---------------------------------------------------------------------------------------------
# 3. It releases each chunk as it copies
# ---------------------------------------------------------------------------------------------
def test_cat_chunks_empties_the_list_it_is_given():
    # The list is the ONLY strong reference to these tensors, which is exactly the call site's
    # situation: `vals_chunks` and `idx_chunks` are locals nothing else holds.
    chunks = [torch.zeros(3, 4) for _ in range(5)]
    refs = [weakref.ref(c) for c in chunks]
    assert all(r() is not None for r in refs), "setup: chunks should be alive before the call"
    out = _cat_chunks(chunks)
    assert out is not None
    assert chunks == [], "the input list must be emptied so the caller cannot pin the chunks"
    assert all(r() is None for r in refs), "chunks must be freed as they are copied"


def test_call_site_frees_vals_chunks_before_allocating_idx(monkeypatch):
    """THE ORDERING PROPERTY, at the real call site rather than by inspection.

    `extract_topk_logits` concatenates `vals` and then `idx`. If the vals chunks are still alive
    when the idx destination is allocated, the peak carries both -- 4.36 GB across an 8.72 GB
    allocation at k=2048. This asserts they are gone by then.
    """
    import olmo.teacher_model as tm

    seen: dict = {"calls": 0, "vals_refs": [], "vals_alive_at_idx_time": None}
    real = tm._cat_chunks

    def spy(chunks):
        seen["calls"] += 1
        if seen["calls"] == 1:  # vals
            seen["vals_refs"] = [weakref.ref(c) for c in chunks]
        elif seen["calls"] == 2:  # idx -- check BEFORE this one allocates
            seen["vals_alive_at_idx_time"] = sum(r() is not None for r in seen["vals_refs"])
        return real(chunks)

    monkeypatch.setattr(tm, "_cat_chunks", spy)
    mgr, mcfg = _teacher()
    ids = torch.randint(0, mcfg.vocab_size, (6, 11))
    mgr.extract_topk_logits(ids, top_k=4, microbatch_size=2, coverage_mode="off")

    assert seen["calls"] >= 2, "expected at least the vals and idx concatenations"
    assert seen["vals_refs"], "no vals chunks were captured"
    assert seen["vals_alive_at_idx_time"] == 0, (
        f"{seen['vals_alive_at_idx_time']} vals chunks were still alive when the idx "
        f"destination was allocated"
    )


# ---------------------------------------------------------------------------------------------
# 4. The teacher's outputs are unchanged by the replacement
# ---------------------------------------------------------------------------------------------
def _cat_reference(chunks):
    """The implementation being replaced, for a bit-for-bit comparison."""
    return torch.cat(chunks, dim=0) if chunks else None


@pytest.mark.parametrize("top_k", [1, 4, 32, 512])  # 512 == vocab -> the DENSE path
@pytest.mark.parametrize("select_in_bf16", [False, True])
@pytest.mark.parametrize("microbatch_size", [2, 4])  # 4 does not divide 6 -> ragged final chunk
def test_extract_topk_logits_is_bit_identical_to_the_cat_implementation(
    top_k, select_in_bf16, microbatch_size, monkeypatch
):
    import olmo.teacher_model as tm

    ids = torch.randint(0, 512, (6, 11), generator=torch.Generator().manual_seed(0))

    # ONE teacher for both runs. `_teacher()` builds a freshly RANDOM-initialised OLMo, so calling
    # it twice compares two different models and every assertion below fails for the wrong reason.
    mgr, _ = _teacher()

    def run():
        return mgr.extract_topk_logits(
            ids,
            top_k=top_k,
            microbatch_size=microbatch_size,
            select_in_bf16=select_in_bf16,
            return_lse=True,
            kd_lse_temperature=2.0,
        )

    got = run()
    monkeypatch.setattr(tm, "_cat_chunks", _cat_reference)
    ref = run()

    assert len(got) == len(ref)
    for i, (g, r) in enumerate(zip(got, ref)):
        if g is None or r is None:
            assert g is None and r is None, f"return {i}: None-ness differs"
            continue
        assert g.dtype == r.dtype and g.shape == r.shape, f"return {i}: shape/dtype differs"
        assert torch.equal(g, r), f"return {i}: values differ from the torch.cat implementation"


# ---------------------------------------------------------------------------------------------
# 5. The other teacher-side concatenation, and a guard against reintroducing torch.cat
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("method", ["extract_logits"])
def test_other_teacher_concatenations_are_bit_identical(method, monkeypatch):
    """`extract_topk_logits` is not the only exposed cat in this file.

        extract_logits  -> (B, T, V) dense. Crosses 2^30 elements at B*T > 10,700 for V=100,352,
                           i.e. eleven 1024-token sequences.

    It cannot raise the way `idx` does -- nothing bounds-checks a logit -- so its failure mode is
    silently wrong targets rather than a crash.
    """
    import olmo.teacher_model as tm

    mgr, mcfg = _teacher()
    ids = torch.randint(0, mcfg.vocab_size, (6, 11), generator=torch.Generator().manual_seed(0))

    def run():
        # microbatch_size=4 does not divide 6, so the final chunk is ragged.
        return getattr(mgr, method)(ids, microbatch_size=4)

    got = run()
    monkeypatch.setattr(tm, "_cat_chunks", _cat_reference)
    ref = run()
    assert got.shape == ref.shape and got.dtype == ref.dtype
    assert torch.equal(got, ref), f"{method}: values differ from the torch.cat implementation"


def test_no_live_torch_cat_remains_in_teacher_model():
    """A reintroduced `torch.cat` here is a silent-corruption bug at production scale, and it
    would look like an ordinary simplification in review. Fail the build instead.

    PARSED WITH `ast`, NOT GREPPED. The docstrings and comments in this module explain at length
    why the ban exists, so they mention `torch.cat` constantly and must keep being allowed to. A
    text scan that skips docstrings by counting `\"\"\"` delimiters gets a ONE-LINE docstring
    wrong -- the count is even, so the line is never marked as a docstring and the mention inside
    it is reported as an offence. The AST cannot be fooled this way: string literals are not Attribute nodes.
    """
    import ast
    import inspect

    import olmo.teacher_model as tm

    src = inspect.getsource(tm)
    offenders = [
        f"  line {n.lineno}: torch.{n.attr}"
        for n in ast.walk(ast.parse(src))
        if isinstance(n, ast.Attribute)
        and n.attr == "cat"
        and isinstance(n.value, ast.Name)
        and n.value.id == "torch"
    ]
    assert not offenders, "torch.cat is banned in teacher_model.py -- use _cat_chunks:\n" + "\n".join(
        offenders
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
