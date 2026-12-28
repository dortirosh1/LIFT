"""Reproduce a container's broken-torchao failure, and prove the guard fixes it.

The failure: importing ANY HuggingFace model inside an affected container dies with

    transformers/quantizers/quantizer_torchao.py
      from torchao.prototype.safetensors.safetensors_utils import is_metadata_torchao
    ModuleNotFoundError: No module named 'torchao.prototype.safetensors.safetensors_utils'
    -> ModuleNotFoundError: Could not import module 'Olmo2ForCausalLM'

because NGC ships a torchao whose *metadata* version satisfies transformers' `>= 0.14.0` guard
while the `prototype.safetensors` subpackage is not in the wheel.

A complete torchao install cannot hit this on its own, so the environment is
simulated with a meta-path finder that hides exactly that subpackage, which is the only honest
way to test a fix for a container we cannot run locally. Each case runs in a FRESH subprocess:
once `transformers.quantizers` has been imported the outcome is already decided, so an in-process
test would silently pass whatever it did. The subprocesses inherit PYTHONPATH, so they import the
same `olmo` as the test process.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest


def _transformers_matches_the_guarded_layout() -> bool:
    """The guard targets transformers' import of torchao.prototype.safetensors.safetensors_utils
    (transformers 4.57). Later releases import a different module, which the guard does not see."""
    import importlib.util

    spec = importlib.util.find_spec("transformers.quantizers.quantizer_torchao")
    src = Path(spec.origin).read_text() if spec is not None and spec.origin else ""
    return "safetensors_utils" in src and "safetensors_support" not in src


def _torchao_available() -> bool:
    from transformers.utils import import_utils

    return bool(getattr(import_utils, "_torchao_available", False))


# A local copy of the OLMo-2-1B teacher, laid out as <LIFT_TEACHER_CACHE>/allenai--OLMo-2-0425-1B/<revision>/.
TEACHER_CACHE = Path(os.environ.get("LIFT_TEACHER_CACHE", "olmo_models")) / "allenai--OLMo-2-0425-1B"

# Hides torchao.prototype.safetensors and everything under it, raising the same
# ModuleNotFoundError the container raises. Installed before transformers is imported.
HIDE_TORCHAO_SUBPACKAGE = """
import importlib.abc, sys

class _HidePrototypeSafetensors(importlib.abc.MetaPathFinder):
    TARGET = "torchao.prototype.safetensors"

    def find_spec(self, fullname, path=None, target=None):
        if fullname == self.TARGET or fullname.startswith(self.TARGET + "."):
            raise ModuleNotFoundError(f"No module named '{fullname}'")
        return None

sys.meta_path.insert(0, _HidePrototypeSafetensors())
"""


def _run(body: str) -> subprocess.CompletedProcess:
    # dedent the BODY alone, then prepend: dedent over the concatenation finds a common prefix of
    # "" (the preamble is flush left) and leaves the body indented -> IndentationError.
    return subprocess.run(
        [sys.executable, "-c", HIDE_TORCHAO_SUBPACKAGE + textwrap.dedent(body)],
        capture_output=True,
        text=True,
        timeout=600,
    )


@pytest.mark.skipif(not _torchao_available(), reason="needs torchao")
def test_broken_torchao_really_breaks_transformers():
    """The simulation is faithful: without the guard, the container's exact error appears.

    If this ever stops failing the simulation has drifted from the thing it stands in for, and
    the fix test below stops meaning anything -- so this is the load-bearing half of the pair.
    """
    r = _run(
        """
        try:
            from transformers import Olmo2ForCausalLM
        except Exception as e:
            print("RAISED:", type(e).__name__, e)
        else:
            print("IMPORTED")
        """
    )
    assert "RAISED:" in r.stdout, f"expected the import to fail; got {r.stdout!r} {r.stderr[-2000:]!r}"
    assert "Olmo2ForCausalLM" in r.stdout


@pytest.mark.skipif(
    not _transformers_matches_the_guarded_layout(),
    reason="installed transformers no longer imports torchao.prototype.safetensors.safetensors_utils",
)
def test_guard_makes_the_import_succeed():
    r = _run(
        """
        from olmo.teacher_model import ensure_transformers_importable
        intervened = ensure_transformers_importable()
        from transformers import Olmo2ForCausalLM
        print("INTERVENED:", intervened)
        print("IMPORTED:", Olmo2ForCausalLM.__name__)
        """
    )
    assert "INTERVENED: True" in r.stdout, f"guard did not fire: {r.stdout!r} {r.stderr[-2000:]!r}"
    assert "IMPORTED: Olmo2ForCausalLM" in r.stdout


@pytest.mark.skipif(not _torchao_available(), reason="torchao is not usable by transformers in this env")
def test_guard_is_a_no_op_on_a_healthy_install():
    """It must not disable torchao where torchao works -- otherwise it hides real breakage."""
    r = subprocess.run(
        [
            sys.executable,
            "-c",
            textwrap.dedent(
                """
                from olmo.teacher_model import ensure_transformers_importable
                print("INTERVENED:", ensure_transformers_importable())
                from transformers.utils import import_utils
                print("TORCHAO_AVAILABLE:", import_utils._torchao_available)
                """
            ),
        ],
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert "INTERVENED: False" in r.stdout, f"{r.stdout!r} {r.stderr[-2000:]!r}"
    assert "TORCHAO_AVAILABLE: True" in r.stdout


@pytest.mark.parametrize("revision", ["stage1-step23100-tokens49B", "stage1-step1907359-tokens4001B"])
def test_teacher_loads_under_the_broken_environment(revision):
    if not (TEACHER_CACHE / revision / "config.json").is_file():
        pytest.skip(f"no local HF config at {TEACHER_CACHE / revision} (set LIFT_TEACHER_CACHE)")
    """End to end: the actual teacher, loaded through the training path, with
    torchao broken. Config-only (no weights) so it stays a unit test -- the failure being guarded
    against is an IMPORT failure, which happens long before any tensor is read."""
    r = _run(
        f"""
        from olmo.teacher_model import ensure_transformers_importable
        ensure_transformers_importable()
        from transformers import AutoConfig
        cfg = AutoConfig.from_pretrained(
            "{TEACHER_CACHE / revision}", local_files_only=True
        )
        print("ARCH:", cfg.architectures, "VOCAB:", cfg.vocab_size, "HIDDEN:", cfg.hidden_size)
        """
    )
    assert "ARCH: ['Olmo2ForCausalLM']" in r.stdout, f"{r.stdout!r} {r.stderr[-2000:]!r}"
    # The student's embedding_size. Equality is what lets the teacher's top-k INDICES address the
    # student's wte rows; VSV would silently train on nonsense if it ever drifted.
    assert "VOCAB: 100352" in r.stdout
