"""
Manages the frozen teacher model for state extraction.

Supports both HuggingFace models and local OLMo checkpoints.
The teacher model provides target state vectors that the student model
learns to predict during training.
"""

from __future__ import annotations

import logging
from pathlib import Path
import torch
from typing import Optional, Tuple

from .vsv import load_topk_codebook, logsumexp_from_max, quantise_topk_logits

log = logging.getLogger(__name__)


__all__ = [
    "TeacherModelManager",
    "ensure_transformers_importable",
    "set_eval_topk_quantisation",
    "get_eval_topk_quantisation",
]

# ------------------------------------------------------------------ EVAL-TIME TOP-K QUANTISATION
# A model trained with `vsv_quant_levels`/`vsv_quant_codebook` is fed a teacher head that has been
# snapped to a codebook: the collator applies `olmo.vsv.apply_cached_teacher_signal` before the
# student sees anything. Offline evaluation reaches the teacher through `extract_topk_logits`, so
# without this hook it would feed the raw head instead, a train/eval mismatch on the model's own
# input channel (small for an 8-bit codebook, but not zero).
#
# The hook is a process-global so that evaluation programs which do not construct the model config
# themselves can still enable it. It is off by default and the off path is bit-exact: `_EVAL_QUANT`
# stays None and `extract_topk_logits` returns the unquantised result. Turn it on either explicitly
# (`set_eval_topk_quantisation(path, levels)`) or through the environment
# (`VSV_EVAL_QUANT_CODEBOOK` + `VSV_EVAL_QUANT_LEVELS`).
#
# Head-mass rescaling is deliberately not applied. `apply_cached_teacher_signal` restores the true
# head mass only when it is handed the teacher's full-vocab log-sum-exp, which the trainer requests
# only when the KD term is on (`vsv_kd_lambda > 0`). Eval mirrors a final training phase run with
# the KD term off, where the collator quantises without the rescale.
_EVAL_QUANT: Optional[torch.Tensor] = None
_EVAL_QUANT_SOURCE: Optional[str] = None
_EVAL_QUANT_ENV_READ = False


def set_eval_topk_quantisation(codebook_path: Optional[str], levels: int = 0) -> None:
    """Snap every subsequent `extract_topk_logits` result to this codebook. None/0 turns it off."""
    global _EVAL_QUANT, _EVAL_QUANT_SOURCE, _EVAL_QUANT_ENV_READ
    _EVAL_QUANT_ENV_READ = True  # an explicit call wins over the environment, in both directions
    if not codebook_path or levels <= 0:
        if _EVAL_QUANT is not None:
            log.info("eval top-k quantisation DISABLED (was %s)", _EVAL_QUANT_SOURCE)
        _EVAL_QUANT, _EVAL_QUANT_SOURCE = None, None
        return
    _EVAL_QUANT = load_topk_codebook(codebook_path, levels)
    _EVAL_QUANT_SOURCE = f"{codebook_path} ({levels} levels)"
    log.info("eval top-k quantisation ENABLED: %s", _EVAL_QUANT_SOURCE)
    print(f"[teacher] eval top-k quantisation ENABLED: {_EVAL_QUANT_SOURCE}", flush=True)


def get_eval_topk_quantisation() -> Optional[str]:
    """The codebook description in force, or None. Harnesses record this in their output."""
    _eval_quant_codebook()
    return _EVAL_QUANT_SOURCE


def _eval_quant_codebook() -> Optional[torch.Tensor]:
    """The codebook in force, reading the environment once if no explicit call has been made."""
    global _EVAL_QUANT_ENV_READ
    if not _EVAL_QUANT_ENV_READ:
        _EVAL_QUANT_ENV_READ = True
        import os

        path = os.environ.get("VSV_EVAL_QUANT_CODEBOOK", "")
        levels = int(os.environ.get("VSV_EVAL_QUANT_LEVELS", "0") or 0)
        if path or levels:
            if not path or levels <= 0:
                raise ValueError(
                    "VSV_EVAL_QUANT_CODEBOOK and VSV_EVAL_QUANT_LEVELS must be set together "
                    f"(got path={path!r}, levels={levels})"
                )
            set_eval_topk_quantisation(path, levels)
    return _EVAL_QUANT


# extract_topk_logits returns (vals, idx, coverage), plus the full-vocab LSE when return_lse=True.
TopkLogitsOut = Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]
TopkLogitsOutWithLse = Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor]
TopkLogitsOutWithKdLse = Tuple[
    torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor, torch.Tensor
]


_COVERAGE_EXACTNESS_LOGGED = False


def _debug_check_idx(idx, vocab, where: str) -> None:
    """Bounds-check a teacher index tensor at a named point. OFF unless VSV_DEBUG_INDEX_BOUNDS.

    Companion to olmo.vsv.check_vsv_index_bounds, which guards the CONSUMER. This guards the
    PRODUCER, so the two together say whether a bad index tensor was born wrong or went wrong.
    Gated for the same reason: `.min()`/`.max()` force a GPU sync on a per-micro-batch path.
    """
    from .vsv import _debug_index_bounds_enabled

    if idx is None or not _debug_index_bounds_enabled() or idx.numel() == 0:
        return
    lo, hi = int(idx.min()), int(idx.max())
    ok = lo >= 0 and (vocab is None or hi < vocab)
    msg = f"teacher idx {tuple(idx.shape)} {idx.dtype} range [{lo}, {hi}] vocab={vocab} at {where}"
    if not ok:
        raise IndexError(f"TEACHER INDEX ALREADY CORRUPT: {msg}")
    log.info("VSV_DEBUG_INDEX_BOUNDS(producer): %s", msg)


def _cat_chunks(chunks: list[torch.Tensor]) -> Optional[torch.Tensor]:
    """Concatenate along dim 0 by copying into a preallocated destination. NOT ``torch.cat``.

    **`torch.cat` can silently corrupt a very large result** on some GPU / torch builds. It has
    been reproduced in pure torch at this function's shape (ten chunks of 52 x 1024 x k, int64):
    clean up to k=1024 (4.36 GB), corrupt at k=2048 (8.72 GB), while the `copy_` form below stays
    clean at every size with the same peak memory. The fault is in `cat`'s indexing, not in memory
    pressure, so a smaller microbatch is not the fix. Downstream it surfaces as a device-side
    `ScatterGatherKernel.cu:163` assert in the embedder.

    A range check does not catch it: the corrupt result keeps the expected value range and differs
    only elementwise.

    Two properties this relies on, both checked in tests/test_teacher_cat_free.py:

    * **The result is never an alias of an input, even for a single chunk.** `torch.cat` copies,
      and the dense branch below appends ``logits.float()`` -- which is a NO-OP returning the
      teacher's own reusable output buffer when the logits are already fp32. Under
      ``clone_logits=False`` the next forward overwrites that buffer. So there is deliberately no
      ``if len(chunks) == 1: return chunks[0]`` shortcut; it would pass every equality test and
      still corrupt data.
    * **Each chunk is released as it is copied, and the list is emptied.** The caller must not use
      the list afterwards. This is what lets the `vals` chunks be freed before the much larger
      `idx` destination is allocated -- 4.36 GB not held across an 8.72 GB allocation at k=2048.

    Returns None for an empty list, which is the dense path's `idx_chunks`.
    """
    if not chunks:
        return None
    first = chunks[0]
    total = sum(int(c.shape[0]) for c in chunks)
    out = torch.empty((total, *first.shape[1:]), dtype=first.dtype, device=first.device)
    del first
    off = 0
    # `pop(0)` rather than iteration makes the release explicit. The list is short, so the O(n^2)
    # of popping from the front is irrelevant.
    while chunks:
        c = chunks.pop(0)
        n = int(c.shape[0])
        out[off : off + n].copy_(c)
        off += n
        del c
    assert off == total, f"copied {off} rows into a destination of {total}"
    return out


def _log_coverage_is_exact_once(coverage_mode: str) -> None:
    """Log once per process how train/VSVTopkCoverage is computed and what coverage_mode means."""
    global _COVERAGE_EXACTNESS_LOGGED
    if _COVERAGE_EXACTNESS_LOGGED or coverage_mode == "off":
        return
    _COVERAGE_EXACTNESS_LOGGED = True
    log.info(
        "train/VSVTopkCoverage is now EXACT at every chunk, via coverage = exp(LSE_k - LSE_all) "
        "instead of a full-vocab softmax. coverage_mode=%r is accepted but no longer changes the "
        "value ('first_chunk' is a no-op alias for 'all'); only 'off' still skips the diagnostic.",
        coverage_mode,
    )


def ensure_transformers_importable() -> bool:
    """Defuse transformers' torchao quantizer import when torchao is only half-installed.

    Returns True if it had to intervene. Call this before importing any transformers MODEL.

    The failure: ``from transformers import AutoModelForCausalLM`` dies with

        transformers/quantizers/quantizer_torchao.py:46
          from torchao.prototype.safetensors.safetensors_utils import is_metadata_torchao
        ModuleNotFoundError: No module named 'torchao.prototype.safetensors.safetensors_utils'
        -> ModuleNotFoundError: Could not import module 'Olmo2ForCausalLM'

    That import chain is unavoidable and has nothing to do with quantization: importing any
    model pulls ``modeling_utils`` -> ``quantizers`` -> ``quantizer_torchao``, so a broken
    torchao makes EVERY HuggingFace model unloadable.

    Why the version guard does not help. transformers 4.57.3 already guards that import:

        if is_torchao_available():
            import torchao
            if version.parse(importlib.metadata.version("torchao")) >= version.parse("0.14.0"):
                from torchao.prototype.safetensors...

    It trusts the *metadata* version. Some container images ship a torchao whose metadata says
    >= 0.14 while the ``prototype.safetensors`` subpackage is missing from the wheel, so the guard
    passes and the import still fails. A complete torchao install is unaffected.

    The fix is to make ``is_torchao_available()`` answer False, which is the honest answer for
    this install: ``is_torchao_available`` reads ``import_utils._torchao_available`` at call
    time, so clearing that flag before the quantizer module is imported skips the whole block.
    Nothing here quantizes anything, so the capability is not lost; it was never usable.

    Deliberately a no-op wherever torchao is whole, so it cannot mask a real environment.
    """
    import importlib.util

    try:
        # find_spec rather than import: it answers the same question (is the module resolvable)
        # without executing it, and it raises ModuleNotFoundError for the missing PARENT package,
        # which is exactly the broken install's shape.
        if importlib.util.find_spec("torchao.prototype.safetensors.safetensors_utils") is not None:
            return False  # torchao is intact; leave transformers to its own devices
    except Exception:
        pass

    try:
        # transformers/__init__ is a _LazyModule, so this does NOT drag in modeling_utils --
        # which matters, because once quantizer_torchao has been imported the flag is too late.
        from transformers.utils import import_utils
    except Exception:  # pragma: no cover - transformers missing entirely
        return False

    if getattr(import_utils, "_torchao_available", False):
        import_utils._torchao_available = False
        log.warning(
            "torchao is installed but lacks torchao.prototype.safetensors; disabling "
            "transformers' torchao quantizer so HuggingFace models can be imported."
        )
        return True
    return False


class TeacherModelManager:
    """
    Singleton manager for the frozen teacher model.
    Supports both HuggingFace models and local OLMo checkpoints.
    Uses output_hidden_states for efficient state extraction.
    """

    _instance: Optional["TeacherModelManager"] = None
    _teacher_model = None
    _device: str = "cuda:0"
    _is_olmo_native: bool = False  # True if using OLMo native checkpoint

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    @classmethod
    def get_instance(
        cls,
        model_name: str = "allenai/OLMo-2-0425-1B-early-training",
        revision: str = "stage1-step36000-tokens76B",
        device: str = "cuda:0",
        cache_dir: Optional[str] = None,
        compile_model: bool = True,
    ) -> "TeacherModelManager":
        """Get or create the teacher model instance."""
        instance = cls()
        if instance._teacher_model is None:
            instance._load_teacher(model_name, revision, device, cache_dir, compile_model)
            instance._loaded_spec = (model_name, revision)
        elif getattr(instance, "_loaded_spec", None) not in (None, (model_name, revision)):
            # This class is a PROCESS-WIDE SINGLETON and the load is guarded on `_teacher_model is
            # None`, so a second call with a DIFFERENT teacher silently returns the FIRST one. Any
            # script that scores several models whose teachers differ would then score every model
            # after the first against the wrong teacher, with no error and a perfectly healthy-looking run.
            # So it is warned about here at the source rather than left to each caller.
            # Not raising: a wrong teacher is worth a loud warning but not worth killing a running
            # job over. Call TeacherModelManager.reset() between models to load a different teacher.
            want = (model_name, revision)
            log.warning(
                "TeacherModelManager: returning the ALREADY-LOADED teacher %s, but this call asked "
                "for %s. The singleton ignores model_name after the first load, so this model is being "
                "scored against the WRONG teacher. Call TeacherModelManager.reset() between models.",
                instance._loaded_spec,
                want,
            )
        return instance

    @staticmethod
    def _is_local_olmo_checkpoint(model_name: str) -> bool:
        """A native OLMo checkpoint directory: model.pt and config.yaml."""
        path = Path(model_name)
        return path.is_dir() and (path / "model.pt").exists() and (path / "config.yaml").exists()

    @staticmethod
    def _is_local_hf_olmo2(model_name: str) -> bool:
        """A local Hugging Face OLMo 2 folder (config.json + safetensors), e.g. a teacher downloaded from
        dorti/LIFT-baselines. These teachers were trained with this code, so they are loaded back into the
        native OLMo model and run exactly the forward the paper used."""
        path = Path(model_name)
        return path.is_dir() and (path / "config.json").exists() and not (path / "model.pt").exists()

    def _load_teacher(
        self,
        model_name: str,
        revision: str,
        device: str,
        cache_dir: Optional[str] = None,
        compile_model: bool = True,
    ) -> None:
        """Load and freeze the teacher model from local OLMo checkpoint, local cache, or HuggingFace."""

        if self._is_local_olmo_checkpoint(model_name):
            model = self._load_olmo_native(model_name, device)
            self._is_olmo_native = True
        elif self._is_local_hf_olmo2(model_name):
            from .hf_import import load_olmo2_hf_as_native

            log.info(f"Loading teacher model from a local Hugging Face folder: {model_name}")
            model = load_olmo2_hf_as_native(model_name, device=device, dtype=torch.bfloat16)
            self._is_olmo_native = True
        else:
            model = self._load_huggingface(model_name, revision, device, cache_dir)
            self._is_olmo_native = False

        # Verify model dtype and log memory usage
        param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
        param_dtype = next(model.parameters()).dtype
        log.info(f"Teacher model dtype: {param_dtype}, size: {param_bytes / 1e9:.2f} GB")
        print(f"Teacher model dtype: {param_dtype}, size: {param_bytes / 1e9:.2f} GB")

        # Freeze model
        model.eval()
        for param in model.parameters():
            param.requires_grad = False

        # Optionally compile the model for faster inference
        if compile_model and hasattr(torch, "compile"):
            log.info("Compiling teacher model with torch.compile (mode='default')...")
            print("Compiling teacher model with torch.compile (mode='default')...")
            model = torch.compile(model, mode="default")
            log.info("Teacher model compiled successfully")
            print("Teacher model compiled successfully")

        self._teacher_model = model
        self._device = device

        log.info(f"Teacher model loaded on {device}")
        print(f"Teacher model loaded on {device}")

    def _load_olmo_native(self, checkpoint_path: str, device: str) -> torch.nn.Module:
        """Load teacher model from local OLMo native checkpoint."""
        from .model import OLMo

        log.info(f"Loading teacher model from local OLMo checkpoint: {checkpoint_path}")
        print(f"Loading teacher model from local OLMo checkpoint: {checkpoint_path}")

        # OLMo.from_checkpoint loads the model on the specified device
        model = OLMo.from_checkpoint(checkpoint_path, device=device)

        # Convert to bfloat16 for memory efficiency
        model = model.to(dtype=torch.bfloat16)

        return model

    def _load_huggingface(
        self,
        model_name: str,
        revision: str,
        device: str,
        cache_dir: Optional[str] = None,
    ) -> torch.nn.Module:
        """Load teacher model from HuggingFace or local HF cache."""
        # BEFORE the import, not after: importing any transformers model pulls in the torchao
        # quantizer, which is broken in some container images. See ensure_transformers_importable.
        ensure_transformers_importable()

        from transformers import AutoModelForCausalLM

        # A Hub model by name and revision (the OLMo 2 releases of AI2), run through transformers as in the
        # paper. Files come from the standard Hugging Face cache (HF_HOME, or `cache_dir`).
        log.info(f"Loading teacher model from Hugging Face: {model_name} @ {revision}")
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            revision=revision,
            torch_dtype=torch.bfloat16,
            cache_dir=cache_dir,
        )

        # Move to device
        model.to(device)
        return model

    @torch.no_grad()
    def extract_logits(self, input_ids: torch.Tensor, microbatch_size: int = 2) -> torch.Tensor:
        """
        Extract full-vocab output logits from the teacher (for logits knowledge distillation).

        Microbatched to bound teacher activation memory.

        Args:
            input_ids: Token IDs, shape (batch_size, seq_len)
            microbatch_size: Max sequences per teacher forward (default: 2)

        Returns:
            Teacher logits, shape (batch_size, seq_len, vocab_size)
        """
        assert self._teacher_model is not None, "Teacher model not loaded"
        input_ids = input_ids.to(self._device)
        batch_size = input_ids.shape[0]

        if batch_size <= microbatch_size:
            return self._extract_logits_single(input_ids)

        chunks = []
        for i in range(0, batch_size, microbatch_size):
            chunks.append(self._extract_logits_single(input_ids[i : i + microbatch_size]))
        # `_cat_chunks`, NOT `torch.cat` -- see that function. This is the DENSE full-vocab output,
        # (B, T, V), so it is the most exposed concatenation in the file by a wide margin: it
        # crosses 2^30 elements at B*T > 10,700 at V=100,352, i.e. eleven 1024-token sequences.
        out = _cat_chunks(chunks)
        assert out is not None, "no logit chunks produced -- input_ids was empty"
        return out

    def _extract_logits_single(self, input_ids: torch.Tensor, clone: bool = True) -> torch.Tensor:
        """Extract logits for a single (micro)batch without further splitting.

        ``clone=False`` (opt-in via ``StateVectorConfig.teacher_clone_logits=False``) returns the
        model's own output buffer instead of a full-vocab copy, saving a few ms per microbatch. It is only safe when the caller CONSUMES the tensor before the next
        teacher forward, because a compiled/cudagraph teacher may reuse the output buffer. The
        top-k path does exactly that (topk + coverage, then drop); the dense paths keep the clone.
        """
        if self._is_olmo_native:
            outputs = self._teacher_model(input_ids, use_cache=False)
        else:
            outputs = self._teacher_model(input_ids, return_dict=True, use_cache=False)
        return outputs.logits.clone() if clone else outputs.logits

    @torch.no_grad()
    def extract_topk_logits(
        self,
        input_ids: torch.Tensor,
        top_k: int,
        microbatch_size: int = 2,
        *,
        select_in_bf16: bool = False,
        coverage_mode: str = "all",
        clone_logits: bool = True,
        return_lse: bool = False,
        kd_lse_temperature: float = 1.0,
        coverage_top_k: int = -1,
    ) -> "TopkLogitsOut | TopkLogitsOutWithLse | TopkLogitsOutWithKdLse":
        """Extract the teacher's top-k output-logit values + vocab indices (for the VSV model).

        Top-k selection AND the coverage softmax happen inside the per-microbatch chunk loop so the
        full-batch dense logits tensor is never materialized (at mb=80, seq=1024, V=100352 it would
        be ~33 GB in fp32). Raw logit values are returned — no temperature/softmax is applied here;
        the student model owns that transform (olmo.vsv.probs_from_topk_logits).

        ``select_in_bf16``, ``coverage_mode`` and ``clone_logits`` are throughput options. Their
        defaults give the reference behaviour; the result is bit-exact unless they are opted in.

        Args:
            select_in_bf16: Run the top-k on the teacher's native (bf16) logits and upcast only
                the surviving (B, T, k) slice, instead of casting all 100,352 columns to fp32 first.
                Top-k is invariant under a monotone transform, so the selected SUPPORT is unchanged
                except for exact ties at the k-th rank; the retained VALUES are still returned as
                float32. Saves the full-vocab cast plus ~35% of the sort.
            coverage_mode: "all" (default) and "first_chunk" both return the exact per-chunk
                coverage (see "Coverage" below); "first_chunk" is an accepted alias kept for
                config compatibility. "off" skips the diagnostic entirely and returns None, and the
                collator then omits the key; it is the only setting that saves work. **The (B,) shape is load-bearing, not cosmetic**: the trainer's
                `split_batch` slices every tensor in the batch by the training microbatch size and
                indexes the pieces against `input_ids`'s, so a short coverage tensor raises
                `IndexError: tuple index out of range` at the first optimizer step.
            clone_logits: False drops the defensive full-vocab ``.clone()`` of the teacher's
                output buffer. Safe here because each chunk's logits are consumed (top-k +
                coverage + LSE) before the next teacher forward runs.
            kd_lse_temperature: emit a SECOND full-vocab log-sum-exp, at this temperature, as a
                FIFTH return value. Only when it differs from 1.0, and only with return_lse=True.
                The fourth element is always at temperature 1, because that is what `coverage` is
                defined against; an objective at T != 1 needs its own LSE and cannot reuse the T=1
                one (P = exp(-d) is strongly temperature-dependent). The extra reduction reuses
                the same `maxes` (the row max is untempered and `logsumexp_from_max` divides it by
                the temperature itself), so it costs one more sweep of the vocabulary and no
                second max.
            coverage_top_k: compute `coverage` over only the first N of the k selected values
                (<= 0 means all of them). Load-bearing when the KD support is WIDER than the VSV
                input support: selection happens once at max(input_k, kd_k), but
                train/VSVTopkCoverage must keep reporting the INPUT support's coverage or its
                meaning would change whenever the KD support is widened. Valid because topk
                returns descending, so the first N of the selection are the top-N.
            return_lse: emit the full-vocab log-sum-exp as a FOURTH return value. Opt-in; the
                default returns the 3-tuple that callers without KD unpack. The LSE is computed
                anyway whenever coverage is on, so this flag only controls whether the (B, T) fp32
                tensor is concatenated and returned; runs without KD pay nothing for it.

        Returns:
            vals:     (B, T, k) float32 raw logit values (top_k <= 0 -> dense (B, T, V) logits)
            idx:      (B, T, k) long vocab indices (None when dense)
            coverage: (B,) float32 — per-sequence mean over positions of the full-softmax
                      probability mass captured by the top-k (1.0 when dense). Diagnostic for a
                      too-small k; logged by the trainer as train/VSVTopkCoverage. Always (B,)
                      except when coverage_mode="off", which returns None.
            lse:      (B, T) float32, ONLY when return_lse=True — the full-vocab
                      ``logsumexp(logits)`` at temperature 1, per position. The collator emits it
                      as ``batch["vsv_logsumexp"]``; ~2.1 MB at B=520, T=1024.

        Coverage
        --------
        Coverage is not computed as a full-vocab softmax, ``F.softmax(logits, -1).gather(-1, idx)
        .sum(-1)``, which writes a whole (chunk, T, V) tensor in order to keep k of its columns. It
        uses the identity

            coverage = sum_{i in K} softmax(l)_i = exp(LSE_K - LSE_all)

        which writes only (chunk, T). This is EXACT, not an approximation: the global argmax is
        always inside the top-k, so both sums share the same shift and
        ``LSE_K - LSE_all`` lies in [-log V, 0].

        The LSE the identity needs is also what the KD term consumes, so one cheap reduction
        produces both the diagnostic and the KD input.
        """
        if coverage_mode not in ("all", "first_chunk", "off"):
            raise ValueError(f"coverage_mode must be 'all'|'first_chunk'|'off', got {coverage_mode!r}")
        assert self._teacher_model is not None, "Teacher model not loaded"
        input_ids = input_ids.to(self._device)
        vals_chunks, idx_chunks, cov_chunks, lse_chunks = [], [], [], []
        want_kd_lse = return_lse and kd_lse_temperature != 1.0
        kd_lse_chunks: list = []
        # The LSE is needed by coverage and (optionally) by the caller; skip it only when neither
        # wants it, which is the one case that still saves work.
        want_lse = return_lse or coverage_mode != "off"
        _log_coverage_is_exact_once(coverage_mode)
        for i in range(0, input_ids.shape[0], microbatch_size):
            raw = self._extract_logits_single(input_ids[i : i + microbatch_size], clone=clone_logits)
            # select_in_bf16 keeps `logits` in the teacher's native dtype; the fp32 upcast then
            # applies only to the (chunk_b, T, k) slice that survives selection.
            logits = raw if select_in_bf16 else raw.float()
            _dbg_vocab = logits.shape[-1]  # the TEACHER's vocab width, for the emit-time bounds check
            n = logits.shape[0]
            if top_k is None or top_k <= 0 or top_k >= logits.shape[-1]:
                # Dense: .float() here is also what makes the no-clone path safe (it copies).
                vals_chunks.append(logits.float() if select_in_bf16 else logits)
                if coverage_mode != "off":
                    # The top-k IS the whole vocabulary, so the captured mass is exactly 1.
                    cov_chunks.append(torch.ones(n, device=logits.device))
                if return_lse:
                    dense_max = logits.amax(-1, keepdim=True)
                    lse_chunks.append(logsumexp_from_max(logits, dense_max, 1.0))
                    if want_kd_lse:
                        kd_lse_chunks.append(logsumexp_from_max(logits, dense_max, kd_lse_temperature))
                continue
            vals, idx = torch.topk(logits, top_k, dim=-1)
            # Birth check (gated on VSV_DEBUG_INDEX_BOUNDS, no-op otherwise). Together with the
            # emit check below and the embedder-side check, it tells whether a bad index tensor was
            # born wrong inside topk or corrupted later (concatenation, handoff, split_batch).
            _debug_check_idx(idx, logits.shape[-1], f"topk chunk @ i={i}")
            if want_lse:
                # `logits` is the last live reference to the dense chunk -- the next iteration
                # rebinds it, and under clone_logits=False it is the teacher's own reusable output
                # buffer. So the full-vocab reduction MUST happen here, in this iteration.
                #
                # torch.topk returns values sorted descending and the global argmax is always
                # inside the top-k, so vals[..., 0:1] IS the row max: the vocabulary is swept once
                # for the selection and once for the sum, never a third time to find a maximum.
                maxes = vals[..., 0:1]
                lse_all = logsumexp_from_max(logits, maxes, 1.0)  # (chunk_b, T)
                if coverage_mode != "off":
                    # coverage = sum_{i in K} softmax(l)_i = exp(LSE_K - LSE_all), EXACT, and
                    # computed for every chunk because it costs only a (chunk_b, T) write rather
                    # than a full-vocab softmax. Both sums carry the same shift, so the difference
                    # lies in [-log V, 0] and the exp cannot overflow.
                    cov_vals = vals if coverage_top_k <= 0 else vals[..., :coverage_top_k]
                    lse_k = logsumexp_from_max(cov_vals, maxes, 1.0)
                    cov_chunks.append((lse_k - lse_all).exp().mean(dim=-1))  # (chunk_b,)
                if return_lse:
                    lse_chunks.append(lse_all)
                    if want_kd_lse:
                        kd_lse_chunks.append(logsumexp_from_max(logits, maxes, kd_lse_temperature))
            vals_chunks.append(vals.float() if select_in_bf16 else vals)
            idx_chunks.append(idx)
        # `_cat_chunks`, NOT `torch.cat` -- see that function: torch.cat can silently corrupt a
        # result this large. It also EMPTIES each list, so none of them may be read below.
        # ORDER MATTERS: `vals` first, so its chunks are freed before the larger `idx` destination
        # is allocated. tests/test_teacher_cat_free.py asserts that ordering by weakref.
        vals = _cat_chunks(vals_chunks)
        assert vals is not None, "no chunks produced -- input_ids was empty"
        idx = _cat_chunks(idx_chunks)
        # EMIT CHECK: the last point this function owns the tensor.
        _debug_check_idx(idx, locals().get("_dbg_vocab"), "after cat, at emit")
        coverage = _cat_chunks(cov_chunks)
        # Eval-time top-k quantisation (see the module header). Applied after the concatenation and
        # before anything is returned, so every evaluation caller sees the same quantised head the
        # model trained on. `coverage` is left as measured: it is a
        # diagnostic no offline harness reads, and recomputing it would need the LSE.
        _cb = _eval_quant_codebook()
        if _cb is not None:
            vals = quantise_topk_logits(vals, _cb)
        if return_lse:
            lse = _cat_chunks(lse_chunks)
            assert lse is not None, "return_lse=True but no LSE chunks were produced"
            kd_lse = None
            if want_kd_lse:
                kd_lse = _cat_chunks(kd_lse_chunks)
                assert kd_lse is not None, "kd_lse_temperature != 1 but no chunks were produced"
            if kd_lse is not None:
                return vals, idx, coverage, lse, kd_lse
            return vals, idx, coverage, lse
        return vals, idx, coverage

    @property
    def device(self) -> str:
        """Return the device the teacher model is on."""
        return self._device

    @classmethod
    def reset(cls) -> None:
        """Reset the singleton instance (useful for testing)."""
        if cls._instance is not None:
            cls._instance._teacher_model = None
            cls._instance = None
