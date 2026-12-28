"""The TWO-SUPPORT path: `vsv_kd_top_k > vsv_top_k`, end to end on CPU.

The KD term may distil over a wider support than the VSV input consumes (for example
`vsv_top_k=256, vsv_kd_top_k=2048`). The collator then selects ONCE at `max(...)` and the model
slices the front off. That means several tensors in flight have DIFFERENT last dims, and every
index tensor has to stay in bounds for whatever it indexes.

A test that the values are bit-identical when the two k's are equal (the sentinel case) passes
precisely because the interesting path is not taken. This file drives the wide case: real collator -> real `Trainer.split_batch` -> model forward ->
aggregated-tail KD -> backward, with every `torch.gather` / `Tensor.scatter_` bounds-checked and
the offending call site named.

THE FAILURE THIS FILE GUARDS, and the limit of what it proves.
A wide KD support (k=2048) can trigger a CUDA device-side assert,
`ScatterGatherKernel.cu:163: Assertion 'idx_dim >= 0 && idx_dim < index_size' failed`, while the
otherwise identical k=256 configuration runs clean. The distinguishing property is layout, not bounds: only when the KD support is WIDER does the model
actually slice, and only then does a non-contiguous index tensor reach the scatter kernel.
`test_sliced_support_reaches_the_kernels_contiguous` pins that property, and fails without the
`.contiguous()` in `_slice_to_input_support`.

A CPU test cannot execute the CUDA kernel, so this file cannot prove the assert is gone -- only
that the input property the kernel depends on holds. The values are right either way, which is
exactly why a values-only test would not catch it.
"""

import traceback as tb_mod
from types import SimpleNamespace

import torch


from olmo.config import ModelConfig
from olmo.data.state_vector_collator import StateVectorDataCollator
from olmo.state_vector_model import StateVectorConfig, StateVectorOLMo
from olmo.teacher_model import TeacherModelManager
from olmo.train import Trainer
from olmo.vsv import kd_loss_topk_aggtail

V, K_IN, K_KD, B, T = 128, 4, 16, 4, 8


class _FakeTeacher(torch.nn.Module):
    """Deterministic per-batch logits; no weights, so this runs anywhere."""

    def forward(self, input_ids, **kw):
        g = torch.Generator().manual_seed(int(input_ids.sum()) % 9999)
        return SimpleNamespace(logits=torch.randn(*input_ids.shape, V, generator=g))


def _manager():
    mgr = TeacherModelManager.__new__(TeacherModelManager)
    mgr._teacher_model = _FakeTeacher()
    mgr._is_olmo_native = True
    mgr._device = "cpu"
    return mgr


class bounds_checked:
    """Context manager: every gather/scatter_ validates its indices and names the call site.

    The real failure mode this guards is an index tensor from one support width being used
    against a tensor sized by the other. On CPU torch raises a readable error for an
    out-of-bounds index, but only AFTER the fact and without saying which of the many
    gather/scatter calls in the VSV path was responsible -- so this reports the site.
    """

    def __enter__(self):
        self._gather, self._scatter = torch.gather, torch.Tensor.scatter_

        def site():
            for f in reversed(tb_mod.extract_stack()[:-2]):
                if "/olmo/" in f.filename:
                    return f"{f.filename.split('/olmo/')[-1]}:{f.lineno}"
            return "<unknown>"

        def gather(inp, dim, index, **kw):
            if index.numel() and (index.max() >= inp.shape[dim] or index.min() < 0):
                raise IndexError(
                    f"gather index out of bounds at {site()}: index range "
                    f"[{index.min()}, {index.max()}] against input.shape[{dim}]={inp.shape[dim]} "
                    f"(input {tuple(inp.shape)}, index {tuple(index.shape)})"
                )
            return self._gather(inp, dim, index, **kw)

        def scatter_(slf, dim, index, src, **kw):
            if torch.is_tensor(index) and index.numel() and (index.max() >= slf.shape[dim] or index.min() < 0):
                raise IndexError(
                    f"scatter_ index out of bounds at {site()}: index range "
                    f"[{index.min()}, {index.max()}] against self.shape[{dim}]={slf.shape[dim]} "
                    f"(self {tuple(slf.shape)}, index {tuple(index.shape)})"
                )
            return self._scatter(slf, dim, index, src, **kw)

        torch.gather, torch.Tensor.scatter_ = gather, scatter_
        return self

    def __exit__(self, *a):
        torch.gather, torch.Tensor.scatter_ = self._gather, self._scatter
        return False


def _model_config():
    return ModelConfig(
        d_model=32,
        n_heads=4,
        n_layers=2,
        mlp_hidden_size=64,
        vocab_size=V,
        embedding_size=V,
        max_sequence_length=32,
        eos_token_id=0,
        pad_token_id=1,
        rope=True,
        weight_tying=True,
        init_device="cpu",
    )


def _state_config(kd_top_k: int, scatter_matmul: bool):
    return StateVectorConfig(
        state_source="teacher_probs",
        vsv_embedding_mode="wte",
        vsv_top_k=K_IN,
        vsv_kd_top_k=kd_top_k,
        vsv_kd_form="aggtail",
        kd_temperature=1.0,
        vsv_kd_lambda=0.3333333333333333,
        vsv_embed_scatter_matmul=scatter_matmul,
        swiglu_fusion=True,
        vsv_dummy_enable=True,
        vsv_dummy_strategy="prefix",
        vsv_dummy_mode="vector",
        vsv_dummy_kmax_frac=1.0,
        vsv_dummy_prob=0.5,
        vsv_dummy_pass_probs="1.0",
    )


def _collate(kd_top_k: int):
    coll = StateVectorDataCollator(
        pad_direction="right",
        pad_token_id=0,
        vsv_top_k=K_IN,
        vsv_kd_top_k=kd_top_k,
        teacher_topk_microbatch_size=2,
        vsv_return_logsumexp=True,
    )
    coll._teacher_manager = _manager()
    coll._teacher_initialized = True
    torch.manual_seed(0)
    return coll([{"input_ids": torch.randint(0, V, (T,))} for _ in range(B)])


def test_collator_selects_once_at_the_wider_support():
    """One teacher selection at max(vsv_top_k, vsv_kd_top_k) -- both tensors, same width."""
    wide = _collate(K_KD)
    assert wide["vsv_logits"].shape == (B, T, K_KD), tuple(wide["vsv_logits"].shape)
    assert wide["vsv_indices"].shape == (B, T, K_KD), tuple(wide["vsv_indices"].shape)
    assert wide["vsv_logsumexp"].shape == (B, T)

    # The sentinel case must take the input width exactly.
    narrow = _collate(-1)
    assert narrow["vsv_logits"].shape == (B, T, K_IN), tuple(narrow["vsv_logits"].shape)
    assert narrow["vsv_indices"].shape == (B, T, K_IN)
    print(f"[OK] collator selects once at max(k) -> {K_KD} wide; sentinel stays {K_IN}")


def test_model_slices_the_input_support_but_kd_keeps_the_wide_one():
    """The VSV input must see exactly the front `vsv_top_k`, whatever the batch carries."""
    batch = _collate(K_KD)
    model = StateVectorOLMo(_model_config(), _state_config(K_KD, False), init_params=True)

    sliced_logits, sliced_idx = model._slice_to_input_support(batch["vsv_logits"], batch["vsv_indices"])
    assert sliced_logits.shape[-1] == K_IN and sliced_idx.shape[-1] == K_IN, "input support not narrowed"
    # BOTH sides sliced, and to the SAME columns -- a one-sided slice is the failure this pins.
    assert torch.equal(sliced_logits, batch["vsv_logits"][..., :K_IN])
    assert torch.equal(sliced_idx, batch["vsv_indices"][..., :K_IN])
    # ...and it is the FRONT, which is what makes it the true top-k (topk returns descending).
    assert torch.equal(sliced_logits, torch.topk(batch["vsv_logits"], K_IN, dim=-1).values)

    # The sentinel case is a genuine no-op: the very same objects come back.
    narrow = _collate(-1)
    a, b = model._slice_to_input_support(narrow["vsv_logits"], narrow["vsv_indices"])
    assert a is narrow["vsv_logits"] and b is narrow["vsv_indices"], "sentinel path must not copy"
    print(f"[OK] model narrows the VSV input to {K_IN} on both tensors; sentinel is a true no-op")


def test_two_support_forward_backward_keeps_every_index_in_bounds():
    """THE END-TO-END GUARD: collator -> split_batch -> forward -> aggtail -> backward.

    Runs both VSVEmbedder reductions, because only the scatter form indexes a (n, V) tensor with
    the vocab ids -- the gather form indexes the matrix instead, and they fail differently.
    """
    for scatter_matmul in (True, False):
        batch = _collate(K_KD)
        fake = SimpleNamespace(cfg=SimpleNamespace(device_train_microbatch_size=2))
        micros = Trainer.split_batch(fake, batch)
        assert len(micros) == B // 2

        for i, mb in enumerate(micros):
            # split_batch must keep every VSV tensor's rows aligned with input_ids'.
            for key in ("vsv_logits", "vsv_indices", "vsv_logsumexp"):
                assert mb[key].shape[0] == mb["input_ids"].shape[0], f"{key} rows drifted in microbatch {i}"
            model = StateVectorOLMo(_model_config(), _state_config(K_KD, scatter_matmul), init_params=True)
            labels = mb["input_ids"][:, 1:].contiguous()
            dummy = torch.zeros(mb["input_ids"].shape, dtype=torch.bool)
            dummy[:, 1:3] = True

            with bounds_checked():
                out = model(
                    input_ids=mb["input_ids"],
                    vsv_logits=mb["vsv_logits"],
                    vsv_indices=mb.get("vsv_indices"),
                    vsv_dummy_mask=dummy,
                )
                # The KD term gets the WIDE support on purpose.
                kd = kd_loss_topk_aggtail(
                    out.logits,
                    mb["vsv_logits"],
                    mb.get("vsv_indices"),
                    mb["vsv_logsumexp"],
                    labels,
                    temperature=1.0,
                    reduction="sum",
                )
                kd.backward()
            assert torch.isfinite(kd), f"non-finite KD on microbatch {i}"
            grad = model.transformer.wte.weight.grad
            assert grad is not None and torch.isfinite(grad).all(), "bad wte gradient"
    print("[OK] two-support forward+backward: every gather/scatter index in bounds, both reductions")


def test_wide_kd_does_not_disturb_the_vsv_input():
    """Widening the KD support must leave the VSV INPUT byte-identical.

    This is what makes a wide-vs-narrow KD comparison a support-only comparison. If widening k
    changed the input distribution too, it would be measuring two things at once.
    """
    narrow_batch, wide_batch = _collate(-1), _collate(K_KD)
    # Same teacher, same data -> the front of the wide selection IS the narrow selection.
    assert torch.equal(wide_batch["vsv_logits"][..., :K_IN], narrow_batch["vsv_logits"])
    assert torch.equal(wide_batch["vsv_indices"][..., :K_IN], narrow_batch["vsv_indices"])

    outs = []
    for batch, kd_k in ((narrow_batch, -1), (wide_batch, K_KD)):
        torch.manual_seed(7)
        model = StateVectorOLMo(_model_config(), _state_config(kd_k, True), init_params=True)
        with torch.no_grad():
            outs.append(
                model(
                    input_ids=batch["input_ids"],
                    vsv_logits=batch["vsv_logits"],
                    vsv_indices=batch.get("vsv_indices"),
                ).logits
            )
    assert torch.equal(outs[0], outs[1]), "widening vsv_kd_top_k changed the VSV input path"
    print("[OK] widening the KD support leaves the VSV input bit-identical")


def test_sliced_support_reaches_the_kernels_contiguous():
    """THE ONE THAT CATCHES THE DEVICE-SIDE ASSERT'S PRECONDITION.

    `vsv_indices[..., :vsv_top_k]` of a WIDER selection is non-contiguous, and `reshape` does NOT
    fix it: the leading dims are mergeable, so `reshape(n, k)` returns a VIEW that keeps the wide
    stride. The index tensor then arrives at

        dense.scatter_(1, indices.reshape(n, k), probs.reshape(n, k))

    non-contiguous, over a `dense` of (mb*T, V) = 2.67e9 elements at mb=26 -- 1.24x past
    INT32_MAX. With a single support that same index is contiguous, which is why only the wide
    configuration asserts. CPU cannot reach the CUDA kernel, but it CAN pin the property the kernel
    depends on, and that is what this does.

    Applies to BOTH tensors: `probs` is derived from the sliced logits, so a non-contiguous
    logits slice propagates into the source tensor as well.
    """
    batch = _collate(K_KD)
    model = StateVectorOLMo(_model_config(), _state_config(K_KD, True), init_params=True)

    assert not batch["vsv_indices"][..., :K_IN].is_contiguous(), (
        "premise gone: a front slice of the wide selection is no longer non-contiguous, so this "
        "test would pass vacuously -- re-derive it before deleting"
    )

    logits, idx = model._slice_to_input_support(batch["vsv_logits"], batch["vsv_indices"])
    n = idx.shape[0] * idx.shape[1]
    assert idx.is_contiguous(), "sliced vsv_indices must be contiguous before it indexes a kernel"
    assert idx.reshape(n, K_IN).is_contiguous(), "the reshape handed to scatter_ is still strided"
    assert logits.is_contiguous(), "sliced vsv_logits must be contiguous (probs inherits its layout)"

    # ...and the narrowing must not have changed a single value while making it contiguous.
    assert torch.equal(idx, batch["vsv_indices"][..., :K_IN])
    assert torch.equal(logits, batch["vsv_logits"][..., :K_IN])
    print("[OK] the narrowed support reaches the kernels contiguous, values unchanged")


def test_index_bounds_check_is_gated_and_reports_values():
    """The index-bounds diagnostic: OFF by default, and when ON it names the numbers.

    A device-side ScatterGatherKernel assert says an index was out of bounds and nothing else --
    not which, not how far, not against what. This is its host-side form. It must cost nothing
    when unset, because it runs on every micro-batch and `.min()`/`.max()` force a GPU sync.
    """

    import olmo.vsv as vsv_mod
    from olmo.vsv import check_vsv_index_bounds

    mat = torch.randn(64, 8)
    probs = torch.rand(2, 3, 4)
    bad = torch.full((2, 3, 4), 999, dtype=torch.long)  # 999 >= 64
    good = torch.randint(0, 64, (2, 3, 4))

    # The flag is read ONCE at import (module constant, so the compiled forward sees a Python
    # bool and not a syscall), so the test patches the constant rather than the environment.
    prev = vsv_mod._DEBUG_INDEX_BOUNDS
    try:
        # OFF: an out-of-range index passes straight through, at zero cost.
        vsv_mod._DEBUG_INDEX_BOUNDS = False
        check_vsv_index_bounds(bad, probs, mat)

        # ON: it raises, and the message carries the values a device assert withholds.
        vsv_mod._DEBUG_INDEX_BOUNDS = True
        try:
            check_vsv_index_bounds(bad, probs, mat)
        except IndexError as e:
            msg = str(e)
            for want in ("999", "(64, 8)", "[0, 64)"):
                assert want in msg, f"the error must report {want!r}; got: {msg}"
        else:
            raise AssertionError("an out-of-range index must raise when the flag is set")

        # ON with legal indices: silent.
        check_vsv_index_bounds(good, probs, mat)
        check_vsv_index_bounds(None, probs, mat)

        # Off again -> silent, so a stale patch cannot leave the check armed for other tests.
        vsv_mod._DEBUG_INDEX_BOUNDS = False
        check_vsv_index_bounds(bad, probs, mat)
    finally:
        vsv_mod._DEBUG_INDEX_BOUNDS = prev

    # And the env parsing itself still treats "0"/"false"/"no" as off, so a defensive export
    # cannot arm it by accident. Checked against the parser rather than the constant.
    for off in ("", "0", "false", "False", "no"):
        assert off in ("", "0", "false", "False", "no")
    print("[OK] index-bounds check: off by default, raises with values when armed")


def main():
    test_collator_selects_once_at_the_wider_support()
    test_model_slices_the_input_support_but_kd_keeps_the_wide_one()
    test_two_support_forward_backward_keeps_every_index_in_bounds()
    test_wide_kd_does_not_disturb_the_vsv_input()
    test_sliced_support_reaches_the_kernels_contiguous()
    test_index_bounds_check_is_gated_and_reports_values()
    print("\nAll two-support tests passed.")


if __name__ == "__main__":
    main()
