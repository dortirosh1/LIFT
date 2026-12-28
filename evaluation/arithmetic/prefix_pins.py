"""Pinned few-shot prefixes for the arithmetic benchmark, and the check that enforces them.

A stdlib-only leaf module, so the pin table can be imported without torch.

Why a pin: `ArithmeticDataset` draws from the GLOBAL `random` module and only calls `random.seed()` at
the END of `__init__`. The few-shot prefix is therefore a function of whatever ran before it -- in
`run.py`, of `build_samples()` over the length range -- and building it in a different order gives a
different prompt with no error and an unchanged parse rate, while accuracy can move by tens of points.
A pinned literal is the only check that catches that.

Two properties of the prefix:
  - It DEPENDS on `length_max`: after `build_samples` the RNG sits at the LAST bin's seed. That is why
    length_min/length_max are in the key.
  - It is INVARIANT to `samples_per_bin`: the end-of-__init__ reseed discards however much RNG the draw
    consumed. That is why samples_per_bin is NOT in the key.
"""

import logging
from typing import Callable, Dict, Optional, Tuple

log = logging.getLogger(__name__)

PINNED_N_SHOTS = 3

# (preset, seed, length_min, length_max) -> the prefix `build_few_shot` must produce when it is
# called AFTER `build_samples` over that range, at PINNED_N_SHOTS shots. The paper's configuration.
PINNED_FEW_SHOT: Dict[Tuple[str, int, int, int], str] = {
    ("long_simple", 42, 2, 10): "4 - 6 = -2\n0 + 5 + 7 - 1 - 3 = 8\n3 - 3 - 1 = -1\n",
}


class PrefixPinMismatch(RuntimeError):
    """The built prefix differs from the pinned literal for this configuration."""


def check_pinned_prefix(
    preset: str,
    seed: int,
    length_min: int,
    length_max: int,
    few_shot: str,
    n_shots: int = PINNED_N_SHOTS,
    warn: Optional[Callable[[str], None]] = None,
) -> bool:
    """Enforce the pin for `(preset, seed, length_min, length_max)`.

    True when a pin existed and matched; False (with a warning) for an unpinned configuration or a
    different shot count. Raises `PrefixPinMismatch` when a pinned configuration does not match.
    """
    warn = warn or log.warning
    key = (preset, seed, length_min, length_max)

    if n_shots != PINNED_N_SHOTS:
        warn(
            f"few-shot prefix NOT checked: pins are recorded at {PINNED_N_SHOTS} shots and this run "
            f"uses {n_shots}. The prompt differs from the paper's and its number is not comparable."
        )
        return False

    expected = PINNED_FEW_SHOT.get(key)
    if expected is None:
        warn(
            f"few-shot prefix NOT checked: no pin for {key}. The prefix depends on preset, seed and "
            f"length_max, so this run's prompt may differ from the paper's."
        )
        return False

    if few_shot != expected:
        raise PrefixPinMismatch(
            "few-shot prefix does not match the pinned literal for this configuration.\n"
            f"  configuration : preset={preset!r} seed={seed} lengths={length_min}-{length_max} "
            f"shots={n_shots}\n"
            f"  built         : {few_shot!r}\n"
            f"  pinned        : {expected!r}\n"
            "Usually the prefix was built in the wrong order relative to build_samples (see the module docstring)."
        )
    return True
