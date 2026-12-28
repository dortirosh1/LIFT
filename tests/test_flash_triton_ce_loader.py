"""`olmo.train._load_flash_triton_cross_entropy`: the fused CE must load on ROCm, and ONLY on ROCm.

A ROCm environment may carry flash-attn's CUDA wheel, so `import flash_attn` raises
`ImportError: libcudart.so.12` there and would take `fused_loss: true` down with it, even though
`flash_attn/ops/triton/cross_entropy.py` is pure triton and runs on AMD GPUs. The loader falls
back to importing that one file by path.

The load-bearing case is the NEGATIVE one. On CUDA a failed `import flash_attn` means the install
is genuinely broken (for example an ABI mismatch after a torch upgrade). Silently loading the triton file anyway would turn that
loud failure into a run that trains with a kernel whose package could not even import. So the
fallback is gated on `torch.version.hip`, and `test_non_rocm_never_takes_the_rocm_fallback` is what
stops that gate from being removed by someone "simplifying" the function.

CPU-only on purpose: it never calls the kernel, only resolves it, so it runs on a login node under
either interpreter.

"""

import importlib.util
import sys

import pytest
import torch


import olmo.train as olmo_train

needs_flash_attn = pytest.mark.skipif(importlib.util.find_spec("flash_attn") is None, reason="needs flash-attn")


class _BlockFlashAttn:
    """Meta-path finder that makes any `flash_attn*` import raise, simulating the ROCm env."""

    def find_spec(self, fullname, path=None, target=None):
        if fullname == "flash_attn" or fullname.startswith("flash_attn."):
            raise ImportError("blocked by test (simulating the ROCm CUDA-wheel failure)")
        return None


def _with_flash_attn_blocked(fn):
    finder = _BlockFlashAttn()
    cached = {k: v for k, v in sys.modules.items() if k == "flash_attn" or k.startswith("flash_attn.")}
    for k in cached:
        del sys.modules[k]
    sys.meta_path.insert(0, finder)
    try:
        return fn()
    finally:
        sys.meta_path.remove(finder)
        sys.modules.update(cached)


@needs_flash_attn
def test_loader_resolves_a_kernel_in_this_env():
    """Whichever interpreter runs this, the fused loss must be available."""
    kernel, version = olmo_train._load_flash_triton_cross_entropy()
    assert callable(kernel), "no flash-attn triton cross-entropy kernel could be resolved"
    assert version, "a kernel was resolved but its flash-attn version string is empty"
    assert olmo_train.fused_loss_fn is not None, (
        "the module-level fused_loss_fn is None, so Trainer.__post_init__ would raise NameError "
        "for any config with fused_loss: true"
    )


@needs_flash_attn
def test_rocm_fallback_finds_the_shipped_kernel():
    """With the package import blocked and torch claiming ROCm, the by-path load must succeed.

    Runs on NVIDIA too -- the file is present in both envs -- so the ROCm rescue path is exercised
    by anyone running the suite, not only on AMD hardware.
    """
    real_hip = torch.version.hip
    torch.version.hip = "6.4.0"  # type: ignore[attr-defined]
    try:
        kernel, version = _with_flash_attn_blocked(olmo_train._load_flash_triton_cross_entropy)
    finally:
        torch.version.hip = real_hip  # type: ignore[attr-defined]

    assert callable(kernel), "the ROCm fallback failed to load flash_attn/ops/triton/cross_entropy.py"
    assert version and version[0].isdigit(), f"version not parsed out of flash_attn/__init__.py: {version!r}"


def test_non_rocm_never_takes_the_rocm_fallback():
    """On CUDA, a broken flash-attn must stay broken rather than be silently routed around."""
    real_hip = torch.version.hip
    torch.version.hip = None  # type: ignore[attr-defined]
    try:
        kernel, version = _with_flash_attn_blocked(olmo_train._load_flash_triton_cross_entropy)
    finally:
        torch.version.hip = real_hip  # type: ignore[attr-defined]

    assert kernel is None, "a non-ROCm torch must not use the by-path fallback"
    assert version == ""


@needs_flash_attn
def test_fused_loss_fn_signature_is_unchanged():
    """The trainer calls this positionally-then-by-keyword at four sites; pin the contract."""
    import inspect

    assert olmo_train.fused_loss_fn is not None
    params = list(inspect.signature(olmo_train.fused_loss_fn).parameters)
    assert params == [
        "logits",
        "labels",
        "ignore_index",
        "reduction",
        "compute_z_loss",
        "z_loss_multiplier",
    ], params


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
