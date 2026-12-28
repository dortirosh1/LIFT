"""`auxiliary_loss_multiplier` must actually reach the loss, at EVERY call site.

THE FAILURE THIS PINS. A call site that does not pass `z_loss_multiplier` silently uses the
function-signature default of **1e-4**, while the configs ask for **1e-5**: a 10x stronger
penalty than requested. With the unfused loss in bf16 the error is nearly inert (the z gradient is
~6e-5 of the total gradient norm, below bf16's resolution), but the fused triton kernel forms lse
and its gradient in fp32, so there the penalty bites, and with it the 10x error.

TWO KINDS OF CHECK, deliberately.

1. **Behavioural** — the multiplier resolves from config, including the null fallback, and a 10x
   change in it produces exactly a 10x change in the z term.
2. **Structural** — every `self.loss_fn(...)` call site in both trainers passes
   `z_loss_multiplier`. The failure is not a wrong VALUE but a MISSING ARGUMENT: a behavioural
   test on one site stays green while others are wrong, and a new site would reintroduce it
   silently. Parsed with `ast`, not grepped,
   so a reformat cannot fool it.
"""

import ast
from pathlib import Path
from types import SimpleNamespace

import torch


from olmo.train import Trainer, cross_entropy_loss

OLMO = Path(__file__).resolve().parent.parent / "olmo"


def _resolve(multiplier):
    """Exercise the property's logic without constructing a full Trainer dataclass."""
    return Trainer.z_loss_multiplier.fget(
        SimpleNamespace(cfg=SimpleNamespace(auxiliary_loss_multiplier=multiplier))
    )


def test_property_resolves_from_config():
    assert _resolve(1e-5) == 1e-5, "the configured value must win"
    assert _resolve(1e-4) == 1e-4
    assert _resolve(0.0) == 0.0, "an explicit 0 must be honoured, not treated as unset"
    assert _resolve(None) == 1e-4, "null must fall back to the historical default, not crash"
    print("[OK] z_loss_multiplier resolves from config; null -> 1e-4; explicit 0 honoured")


def test_multiplier_scales_the_z_term_linearly():
    """A 10x multiplier change must be exactly a 10x z change."""
    torch.manual_seed(0)
    logits = torch.randn(256, 1024) * 2.0
    labels = torch.randint(0, 1024, (256,))

    _, z_4 = cross_entropy_loss(logits, labels, reduction="sum", compute_z_loss=True, z_loss_multiplier=1e-4)
    _, z_5 = cross_entropy_loss(logits, labels, reduction="sum", compute_z_loss=True, z_loss_multiplier=1e-5)
    ce_a, _ = cross_entropy_loss(logits, labels, reduction="sum", compute_z_loss=True, z_loss_multiplier=1e-4)
    ce_b, _ = cross_entropy_loss(logits, labels, reduction="sum", compute_z_loss=True, z_loss_multiplier=1e-5)

    ratio = (z_4 / z_5).item()
    assert abs(ratio - 10.0) < 1e-3, f"expected a 10x z ratio, got {ratio}"
    assert torch.equal(ce_a, ce_b), "the multiplier must not touch the cross-entropy term"
    print(f"[OK] z term scales exactly with the multiplier (1e-4 / 1e-5 = {ratio:.4f}); CE untouched")


def _loss_fn_calls(path: Path):
    """Every `self.loss_fn(...)` call in a module, via the AST."""
    tree = ast.parse(path.read_text())
    out = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        if (
            isinstance(f, ast.Attribute)
            and f.attr == "loss_fn"
            and isinstance(f.value, ast.Name)
            and f.value.id == "self"
        ):
            out.append(node)
    return out


def test_every_call_site_passes_the_multiplier():
    """A MISSING ARGUMENT at any one site is the failure, so the guard has to be exhaustive."""
    total = 0
    for name in ("train.py", "state_vector_trainer.py"):
        path = OLMO / name
        calls = _loss_fn_calls(path)
        assert calls, f"{name}: found no self.loss_fn(...) calls -- has the call shape changed?"
        for call in calls:
            kwargs = {kw.arg for kw in call.keywords if kw.arg}
            assert "z_loss_multiplier" in kwargs, (
                f"{name}:{call.lineno} calls self.loss_fn without z_loss_multiplier -- it will "
                f"silently use the 1e-4 signature default instead of cfg.auxiliary_loss_multiplier"
            )
            total += 1
        print(f"[OK] {name}: all {len(calls)} self.loss_fn call site(s) pass z_loss_multiplier")
    assert total >= 3, f"expected at least the 3 known call sites, found {total}"


def main():
    test_property_resolves_from_config()
    test_multiplier_scales_the_z_term_linearly()
    test_every_call_site_passes_the_multiplier()
    print("\nAll z-loss multiplier wiring tests passed.")


if __name__ == "__main__":
    main()
