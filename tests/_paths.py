"""Shared paths for the tests: the repository root and the public launcher, imported as a module."""

import importlib.util
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
TRAIN_LIFT = REPO / "scripts" / "train_lift.py"


def load_train_lift(name: str = "_train_lift_under_test"):
    """Import scripts/train_lift.py as a module without running its __main__ block."""
    spec = importlib.util.spec_from_file_location(name, TRAIN_LIFT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod
