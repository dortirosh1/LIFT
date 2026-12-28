"""The `OLMO_FUSED_LOSS_Z_SUBTRACT` gate: default ON, legacy spelling still honoured.

The numerical contract of the fused kernel needs a GPU. This file checks what runs anywhere and
is most likely to regress silently: **which way the gate points when nobody sets it.** With the
gate OFF, `train/CrossEntropyLoss` reads about 0.0125 nats high for anyone who sets
`fused_loss: true`, so the default is load-bearing.

The legacy `OLMO_FUSED_LOSS_FIX` spelling is asserted too: setting it to 0 pins the STOCK kernel
for an A/B comparison, and dropping support would silently flip such runs to the new default.
"""

import importlib
import os
import warnings


import olmo.train

NEW = "OLMO_FUSED_LOSS_Z_SUBTRACT"
OLD = "OLMO_FUSED_LOSS_FIX"


def _reimport(**env):
    """Re-import olmo.train under a given environment. The gate is read at IMPORT time."""
    saved = {k: os.environ.get(k) for k in (NEW, OLD)}
    for k in (NEW, OLD):
        os.environ.pop(k, None)
    os.environ.update({k: v for k, v in env.items() if v is not None})
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            mod = importlib.reload(olmo.train)
        return mod, [str(w.message) for w in caught if issubclass(w.category, DeprecationWarning)]
    finally:
        for k, v in saved.items():
            os.environ.pop(k, None)
            if v is not None:
                os.environ[k] = v


def test_default_is_on():
    """Unset environment => z-subtraction ON."""
    mod, warns = _reimport()
    assert mod.FUSED_LOSS_Z_SUBTRACT is True, "the z-subtraction must be ON by default"
    assert not warns, f"a clean environment must not warn: {warns}"
    print("[OK] unset environment -> z-subtraction ON (the default)")


def test_new_name_wins_both_ways():
    for value, expected in (("0", False), ("1", True), ("false", False), ("yes", True)):
        mod, _ = _reimport(**{NEW: value})
        assert mod.FUSED_LOSS_Z_SUBTRACT is expected, f"{NEW}={value!r} -> {mod.FUSED_LOSS_Z_SUBTRACT}"
    print("[OK] OLMO_FUSED_LOSS_Z_SUBTRACT=0/1/false/yes all resolve correctly")


def test_legacy_name_still_honoured_and_warns():
    """OLMO_FUSED_LOSS_FIX=0 pins the stock kernel; that must keep working."""
    mod, warns = _reimport(**{OLD: "0"})
    assert mod.FUSED_LOSS_Z_SUBTRACT is False, "legacy OLMO_FUSED_LOSS_FIX=0 must still pin the stock kernel"
    assert any(OLD in w and NEW in w for w in warns), f"expected a deprecation warning naming both names: {warns}"

    mod, _ = _reimport(**{OLD: "1"})
    assert mod.FUSED_LOSS_Z_SUBTRACT is True
    print("[OK] legacy OLMO_FUSED_LOSS_FIX honoured, with a DeprecationWarning")


def test_new_name_takes_precedence_over_legacy():
    mod, _ = _reimport(**{NEW: "1", OLD: "0"})
    assert mod.FUSED_LOSS_Z_SUBTRACT is True, "the new name must win when both are set"
    print("[OK] the new name takes precedence when both are set")


def test_legacy_alias_attribute_still_exported():
    """Callers may `from olmo.train import FUSED_LOSS_FIX` to report the gate they ran under."""
    mod, _ = _reimport()
    assert hasattr(mod, "FUSED_LOSS_FIX"), "the FUSED_LOSS_FIX attribute alias was removed"
    assert mod.FUSED_LOSS_FIX == mod.FUSED_LOSS_Z_SUBTRACT
    print("[OK] olmo.train.FUSED_LOSS_FIX still importable, tracks the new flag")


def main():
    test_default_is_on()
    test_new_name_wins_both_ways()
    test_legacy_name_still_honoured_and_warns()
    test_new_name_takes_precedence_over_legacy()
    test_legacy_alias_attribute_still_exported()
    importlib.reload(olmo.train)  # leave the module in its ambient-environment state
    print("\nAll fused-loss z-subtraction gate tests passed.")


if __name__ == "__main__":
    main()
